package upstream

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

type staticTokenProvider struct{}

func (staticTokenProvider) GetToken(context.Context) (string, error) { return "token", nil }
func (staticTokenProvider) GetBaseURL() string                       { return "https://example.com" }

type roundTripFunc func(*http.Request) (*http.Response, error)

func (f roundTripFunc) RoundTrip(req *http.Request) (*http.Response, error) {
	return f(req)
}

func TestDefaultUpstreamTimeout(t *testing.T) {
	if defaultUpstreamTimeout != 10*time.Minute {
		t.Fatalf("defaultUpstreamTimeout = %v, want 10m", defaultUpstreamTimeout)
	}

	client := NewClient(staticTokenProvider{}, nil, false)
	if client.nonStreamTimeout != defaultUpstreamTimeout {
		t.Errorf("non-stream timeout = %v, want %v", client.nonStreamTimeout, defaultUpstreamTimeout)
	}
	transport, ok := client.HTTPClient.Transport.(*http.Transport)
	if !ok {
		t.Fatalf("HTTP transport has type %T, want *http.Transport", client.HTTPClient.Transport)
	}
	if transport.ResponseHeaderTimeout != defaultUpstreamTimeout {
		t.Errorf("response header timeout = %v, want %v", transport.ResponseHeaderTimeout, defaultUpstreamTimeout)
	}
}

func TestNonStreamRequestTimeout(t *testing.T) {
	client := NewClient(staticTokenProvider{}, nil, false)
	client.nonStreamTimeout = 10 * time.Millisecond
	client.HTTPClient.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		<-req.Context().Done()
		return nil, req.Context().Err()
	})

	_, _, err := client.Do(context.Background(), Request{Endpoint: "/models"})
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("Do() error = %v, want context deadline exceeded", err)
	}
}

func TestStreamRequestHasNoNonStreamTimeout(t *testing.T) {
	client := NewClient(staticTokenProvider{}, nil, false)
	client.nonStreamTimeout = time.Nanosecond
	client.HTTPClient.Transport = roundTripFunc(func(req *http.Request) (*http.Response, error) {
		if deadline, ok := req.Context().Deadline(); ok {
			t.Fatalf("stream request has unexpected deadline %v", deadline)
		}
		return &http.Response{
			StatusCode: http.StatusOK,
			Body:       io.NopCloser(strings.NewReader("")),
			Header:     make(http.Header),
			Request:    req,
		}, nil
	})

	resp, _, err := client.Do(context.Background(), Request{Endpoint: "/chat/completions", Stream: true})
	if err != nil {
		t.Fatalf("Do() error = %v", err)
	}
	resp.Body.Close()
}

func TestInjectContextTier_AddsField(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`{"model":"gpt-4o","messages":[]}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	var tier string
	if err := json.Unmarshal(parsed["contextTier"], &tier); err != nil {
		t.Fatal("contextTier not found or not string:", err)
	}
	if tier != "long_context" {
		t.Errorf("got %q, want %q", tier, "long_context")
	}
}

func TestInjectContextTier_PreservesExisting(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`{"model":"gpt-4o","contextTier":"default"}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	var tier string
	if err := json.Unmarshal(parsed["contextTier"], &tier); err != nil {
		t.Fatal(err)
	}
	if tier != "default" {
		t.Errorf("got %q, want %q (should not override)", tier, "default")
	}
}

func TestInjectContextTier_DisabledWhenEmpty(t *testing.T) {
	c := &Client{DefaultContextTier: ""}
	body := []byte(`{"model":"gpt-4o"}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, exists := parsed["contextTier"]; exists {
		t.Error("contextTier should not be injected when DefaultContextTier is empty")
	}
}

func TestInjectContextTier_NilBody(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	result := c.injectContextTier(nil)
	if result != nil {
		t.Error("expected nil for nil input")
	}
}

func TestInjectContextTier_InvalidJSON(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`not json at all`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	if string(data) != "not json at all" {
		t.Errorf("invalid JSON should pass through unchanged, got %q", string(data))
	}
}

func TestInjectContextTier_PreservesOtherFields(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`{"model":"gpt-4o","messages":[{"role":"user","content":"hi"}],"max_tokens":100}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}

	if _, ok := parsed["model"]; !ok {
		t.Error("model field lost")
	}
	if _, ok := parsed["messages"]; !ok {
		t.Error("messages field lost")
	}
	if _, ok := parsed["max_tokens"]; !ok {
		t.Error("max_tokens field lost")
	}
	if _, ok := parsed["contextTier"]; !ok {
		t.Error("contextTier not added")
	}
}

func TestInjectContextTier_CheckerApproves(t *testing.T) {
	c := &Client{
		DefaultContextTier: "long_context",
		LongContextChecker: func(modelID string) bool {
			return modelID == "gpt-5.5"
		},
	}
	body := []byte(`{"model":"gpt-5.5","messages":[]}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, exists := parsed["contextTier"]; !exists {
		t.Error("contextTier should be injected for approved model")
	}
}

func TestInjectContextTier_CheckerRejects(t *testing.T) {
	c := &Client{
		DefaultContextTier: "long_context",
		LongContextChecker: func(modelID string) bool {
			return modelID == "gpt-5.5"
		},
	}
	body := []byte(`{"model":"gpt-5-mini","messages":[]}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, exists := parsed["contextTier"]; exists {
		t.Error("contextTier should NOT be injected for rejected model")
	}
}

func TestInjectContextTier_CheckerNoModelField(t *testing.T) {
	c := &Client{
		DefaultContextTier: "long_context",
		LongContextChecker: func(modelID string) bool {
			return modelID != ""
		},
	}
	body := []byte(`{"messages":[]}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, exists := parsed["contextTier"]; exists {
		t.Error("contextTier should NOT be injected when no model field and checker rejects empty")
	}
}

func TestInjectContextTier_NilCheckerForceMode(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`{"model":"any-model","messages":[]}`)

	result := c.injectContextTier(bytes.NewReader(body))
	data, _ := io.ReadAll(result)

	var parsed map[string]json.RawMessage
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatal(err)
	}
	if _, exists := parsed["contextTier"]; !exists {
		t.Error("contextTier should be injected unconditionally when checker is nil (force mode)")
	}
}

func TestSupportsContextTierEndpoint(t *testing.T) {
	tests := []struct {
		endpoint string
		want     bool
	}{
		{endpoint: "/responses", want: true},
		{endpoint: "/chat/completions", want: true},
		{endpoint: "/v1/responses", want: true},
		{endpoint: "/v1/chat/completions", want: true},
		{endpoint: "/v1/messages", want: false},
		{endpoint: "/messages", want: false},
		{endpoint: "/models", want: false},
	}

	for _, tt := range tests {
		t.Run(tt.endpoint, func(t *testing.T) {
			if got := supportsContextTierEndpoint(tt.endpoint); got != tt.want {
				t.Fatalf("supportsContextTierEndpoint(%q) = %v, want %v", tt.endpoint, got, tt.want)
			}
		})
	}
}

func TestContextTierPreservesSizeBudget(t *testing.T) {
	c := &Client{DefaultContextTier: "long_context"}
	body := []byte(`{"model":"gpt-4o","input":"` + string(bytes.Repeat([]byte("<>&"), 10000)) + `"}`)
	got, err := io.ReadAll(c.injectContextTier(bytes.NewReader(body)))
	if err != nil || !json.Valid(got) || !bytes.Contains(got, []byte(`"contextTier":"long_context"`)) || len(got) > len(body)+64 {
		t.Fatalf("unexpected tier injection: before=%d after=%d err=%v", len(body), len(got), err)
	}
}
