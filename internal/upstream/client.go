package upstream

import (
	"bytes"
	"context"
	"crypto/tls"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/whtsky/copilot2api/internal/copilot"
)

// TokenProvider abstracts the auth.Client methods needed by Client.
type TokenProvider interface {
	// GetToken returns a valid bearer token for the upstream API.
	GetToken(ctx context.Context) (string, error)
	// GetBaseURL returns the base URL for the upstream API (e.g. "https://...").
	GetBaseURL() string
}

// GitHubTokenProvider supplies the long-lived GitHub OAuth token used by
// Copilot's developer CLI model-catalog fallback.
type GitHubTokenProvider interface {
	GetGitHubToken(ctx context.Context) (string, error)
}

// Client makes requests to the upstream Copilot API.
type Client struct {
	TokenProvider      TokenProvider
	HTTPClient         *http.Client
	Debug              bool
	DefaultContextTier string
	nonStreamTimeout   time.Duration
	// LongContextChecker gates contextTier injection per model.
	// When non-nil, injection only happens if the checker returns true for the
	// model ID extracted from the request body. When nil, injection is
	// unconditional (force mode).
	LongContextChecker func(modelID string) bool
}

// NewTransport creates a shared http.Transport suitable for upstream requests.
// Respects HTTP_PROXY / HTTPS_PROXY / ALL_PROXY environment variables.
func NewTransport() *http.Transport {
	return &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           (&net.Dialer{Timeout: 30 * time.Second}).DialContext,
		TLSClientConfig:       &tls.Config{MinVersion: tls.VersionTLS12},
		MaxIdleConns:          100,
		MaxIdleConnsPerHost:   20,
		IdleConnTimeout:       120 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ResponseHeaderTimeout: defaultUpstreamTimeout,
	}
}

// NewClient creates a new upstream Client.
// If transport is non-nil it is used for the underlying http.Client;
// otherwise a new Transport is created.
func NewClient(tp TokenProvider, transport *http.Transport, debug bool) *Client {
	if transport == nil {
		transport = NewTransport()
	}
	return &Client{
		TokenProvider: tp,
		HTTPClient: &http.Client{
			// No client-level Timeout — it kills long-running streaming requests.
			// Non-streaming requests use per-request context timeouts instead.
			Transport: transport,
		},
		Debug:            debug,
		nonStreamTimeout: defaultUpstreamTimeout,
	}
}

// Request configures a single upstream request.
type Request struct {
	Method       string
	Endpoint     string
	Body         interface{}       // []byte, io.Reader, or JSON-marshalable struct; nil for no body
	QueryString  string            // raw query string to append (without leading '?')
	Stream       bool              // if true, returns *http.Response instead of reading body
	ModelAccess  bool              // use Copilot's metadata headers for model catalog requests
	ExtraHeaders map[string]string // additional headers to set after copilot headers
}

const (
	defaultUpstreamTimeout = 10 * time.Minute
	maxErrBody             = 1 << 20  // 1MB for error bodies
	maxRespBody            = 50 << 20 // 50MB for response bodies
)

// Do executes a request against the upstream Copilot API.
//
// For non-streaming (Stream=false): returns (*Response, nil) or (nil, error).
// For streaming (Stream=true): returns (*Response, nil) where Response.StreamResp
// is set, or (nil, error). The caller must close the HTTP response body.
func (c *Client) Do(ctx context.Context, r Request) (*http.Response, []byte, error) {
	token, err := c.TokenProvider.GetToken(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to get valid token: %w", err)
	}
	return c.do(ctx, r, token, "")
}

// DoModelAccessWithGitHubToken retries the model catalog request using the
// long-lived GitHub OAuth token and the developer CLI integration identity.
// Some Copilot accounts reject the normal conversation identity for /models.
func (c *Client) DoModelAccessWithGitHubToken(ctx context.Context, r Request) (*http.Response, []byte, error) {
	if r.Method != http.MethodGet || r.Endpoint != "/models" {
		return nil, nil, fmt.Errorf("GitHub OAuth model-access fallback only supports GET /models")
	}

	provider, ok := c.TokenProvider.(GitHubTokenProvider)
	if !ok {
		return nil, nil, fmt.Errorf("token provider does not expose a GitHub OAuth token")
	}

	token, err := provider.GetGitHubToken(ctx)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to get GitHub OAuth token: %w", err)
	}

	r.ModelAccess = true
	return c.do(ctx, r, token, "copilot-developer-cli")
}

func (c *Client) do(ctx context.Context, r Request, token string, integrationID string) (*http.Response, []byte, error) {
	// Resolve body to io.Reader
	var bodyReader io.Reader
	switch v := r.Body.(type) {
	case nil:
		// no body
	case []byte:
		bodyReader = bytes.NewReader(v)
	case io.Reader:
		bodyReader = v
	default:
		data, err := json.Marshal(v)
		if err != nil {
			return nil, nil, fmt.Errorf("failed to marshal request: %w", err)
		}
		bodyReader = bytes.NewReader(data)
	}

	// Build URL
	baseURL := c.TokenProvider.GetBaseURL()
	upstreamURL := baseURL + r.Endpoint
	if r.QueryString != "" {
		upstreamURL += "?" + r.QueryString
	}

	// Inject contextTier only for OpenAI-compatible upstream endpoints.
	// Copilot's native Anthropic /v1/messages schema rejects this
	// Copilot-specific field with "Extra inputs are not permitted".
	if (r.Method == "" || r.Method == "POST") && supportsContextTierEndpoint(r.Endpoint) {
		bodyReader = c.injectContextTier(bodyReader)
	}

	// Apply timeout for non-streaming requests
	reqCtx := ctx
	var cancel context.CancelFunc
	if !r.Stream {
		timeout := c.nonStreamTimeout
		if timeout == 0 {
			timeout = defaultUpstreamTimeout
		}
		reqCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	method := r.Method
	if method == "" {
		method = "POST"
	}

	req, err := http.NewRequestWithContext(reqCtx, method, upstreamURL, bodyReader)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to create request: %w", err)
	}

	if r.ModelAccess {
		copilot.AddModelAccessHeaders(req, token, integrationID)
	} else {
		copilot.AddHeaders(req, token)
	}

	if r.Stream {
		req.Header.Set("Accept", "text/event-stream")
	}

	for k, v := range r.ExtraHeaders {
		req.Header.Set(k, v)
	}

	// Debug log: outgoing request
	if c.Debug {
		if bodyReader != nil {
			if br, ok := bodyReader.(*bytes.Reader); ok {
				rawBytes := make([]byte, br.Len())
				br.Read(rawBytes)
				br.Seek(0, io.SeekStart)
				slog.Debug("upstream request", "method", method, "url", upstreamURL, "body", truncateStr(string(rawBytes), 2000))
			}
		} else {
			slog.Debug("upstream request", "method", method, "url", upstreamURL)
		}
	}

	resp, err := c.HTTPClient.Do(req)
	if err != nil {
		return nil, nil, fmt.Errorf("request failed: %w", err)
	}

	if resp.StatusCode >= 400 {
		defer resp.Body.Close()
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, int64(maxErrBody)+1))
		if len(errBody) > maxErrBody {
			return nil, nil, fmt.Errorf("upstream error response too large (exceeds %d bytes)", maxErrBody)
		}
		slog.Debug("upstream error response", "endpoint", r.Endpoint, "status", resp.StatusCode, "body", truncateStr(string(errBody), 2000))
		return nil, nil, &UpstreamError{
			StatusCode: resp.StatusCode,
			Body:       errBody,
		}
	}

	if r.Stream {
		return resp, nil, nil
	}
	defer resp.Body.Close()

	respData, err := io.ReadAll(io.LimitReader(resp.Body, int64(maxRespBody)+1))
	if err != nil {
		return nil, nil, fmt.Errorf("failed to read response: %w", err)
	}
	if len(respData) > maxRespBody {
		return nil, nil, fmt.Errorf("upstream response too large (exceeds %d bytes)", maxRespBody)
	}
	slog.Debug("upstream response", "endpoint", r.Endpoint, "status", resp.StatusCode, "body", truncateStr(string(respData), 2000))
	return nil, respData, nil
}

func truncateStr(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen] + "..."
}

// supportsContextTierEndpoint reports whether the endpoint accepts Copilot's
// contextTier request extension. The native Anthropic Messages endpoint does
// not: it validates the request against Anthropic's schema and rejects the
// extra top-level field. Keep this allowlist endpoint-based rather than
// model-based because a model can advertise more than one endpoint family.
func supportsContextTierEndpoint(endpoint string) bool {
	endpoint = strings.TrimPrefix(endpoint, "/v1")
	return endpoint == "/responses" || endpoint == "/chat/completions"
}

// injectContextTier reads the body, injects contextTier if absent, and returns
// a new reader. Returns the original reader unchanged if injection is disabled,
// the body is nil, or the body is not valid JSON. When LongContextChecker is
// set, injection only happens if the checker approves the model in the body.
func (c *Client) injectContextTier(body io.Reader) io.Reader {
	if c.DefaultContextTier == "" || body == nil {
		return body
	}

	data, err := io.ReadAll(body)
	if err != nil || len(data) == 0 {
		if len(data) > 0 {
			return bytes.NewReader(data)
		}
		return body
	}

	var raw map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		return bytes.NewReader(data)
	}

	if _, exists := raw["contextTier"]; exists {
		return bytes.NewReader(data)
	}

	if c.LongContextChecker != nil {
		var modelID string
		if m, ok := raw["model"]; ok {
			json.Unmarshal(m, &modelID)
		}
		if !c.LongContextChecker(modelID) {
			return bytes.NewReader(data)
		}
	}

	tierJSON, _ := json.Marshal(c.DefaultContextTier)
	raw["contextTier"] = tierJSON

	// Avoid expanding <, > and & in code-heavy requests after size checks.
	var modified bytes.Buffer
	enc := json.NewEncoder(&modified)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(raw); err != nil {
		return bytes.NewReader(data)
	}
	return bytes.NewReader(bytes.TrimSpace(modified.Bytes()))
}
