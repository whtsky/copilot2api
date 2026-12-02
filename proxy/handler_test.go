package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/whtsky/copilot2api/internal/copilot"
	"github.com/whtsky/copilot2api/internal/models"
	"github.com/whtsky/copilot2api/internal/upstream"
)

func TestAddCopilotHeaders(t *testing.T) {
	req, err := http.NewRequest("POST", "http://example.com", nil)
	if err != nil {
		t.Fatalf("Failed to create request: %v", err)
	}

	token := "test-token-123"
	copilot.AddHeaders(req, token)

	// Test required headers
	expectedHeaders := map[string]string{
		"Authorization":          "Bearer " + token,
		"User-Agent":             "GitHubCopilotChat/0.58.0",
		"Editor-Version":         "vscode/1.120.0",
		"Editor-Plugin-Version":  "copilot-chat/0.58.0",
		"Copilot-Integration-Id": "vscode-chat",
		"Openai-Intent":          "conversation-agent",
		"Content-Type":           "application/json",
		"X-Github-Api-Version":   "2026-06-01",
	}

	for header, expectedValue := range expectedHeaders {
		actualValue := req.Header.Get(header)
		if actualValue != expectedValue {
			t.Errorf("Header %s: expected %q, got %q", header, expectedValue, actualValue)
		}
	}

	// Test that X-Request-Id is present
	requestID := req.Header.Get("X-Request-Id")
	if requestID == "" {
		t.Error("X-Request-Id header should be present")
	}
}

func TestCollectForwardHeaders(t *testing.T) {
	srcReq, err := http.NewRequest("POST", "http://example.com", bytes.NewReader([]byte("test")))
	if err != nil {
		t.Fatalf("Failed to create source request: %v", err)
	}

	srcReq.Header.Set("Content-Type", "application/json")
	srcReq.Header.Set("Accept", "text/event-stream")
	srcReq.Header.Set("Cache-Control", "no-cache")
	srcReq.Header.Set("Accept-Encoding", "gzip, deflate")

	headers := collectForwardHeaders(srcReq)

	expectedHeaders := map[string]string{
		"Content-Type":  "application/json",
		"Accept":        "text/event-stream",
		"Cache-Control": "no-cache",
	}

	for header, expectedValue := range expectedHeaders {
		actualValue, ok := headers[header]
		if !ok {
			t.Errorf("Header %s: expected %q, but not present", header, expectedValue)
		} else if actualValue != expectedValue {
			t.Errorf("Header %s: expected %q, got %q", header, expectedValue, actualValue)
		}
	}

	// Accept-Encoding should NOT be forwarded
	if _, ok := headers["Accept-Encoding"]; ok {
		t.Error("Accept-Encoding should not be forwarded")
	}
}

func TestIsStreamingRequest_Handler(t *testing.T) {
	tests := []struct {
		name     string
		body     string
		expected bool
	}{
		{
			name:     "streaming request",
			body:     `{"stream": true}`,
			expected: true,
		},
		{
			name:     "non-streaming request",
			body:     `{"stream": false}`,
			expected: false,
		},
		{
			name:     "no stream field",
			body:     `{"messages": []}`,
			expected: false,
		},
		{
			name:     "invalid JSON",
			body:     `{"stream": tr`,
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := isStreamingRequest([]byte(tt.body))
			if result != tt.expected {
				t.Errorf("Expected %v, got %v", tt.expected, result)
			}
		})
	}
}

func TestHandler_ServeHTTP_Routing(t *testing.T) {
	// Fake upstream that records the request path and returns a simple response.
	fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/models":
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(map[string]interface{}{
				"data": []map[string]string{{"id": "gpt-4"}},
			})
		default:
			w.Header().Set("Content-Type", "application/json")
			json.NewEncoder(w).Encode(map[string]interface{}{"ok": true})
		}
	}))
	defer fakeUpstream.Close()

	tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
	uc := upstream.NewClient(tp, nil, false)
	handler := &Handler{
		upstream:    uc,
		modelsCache: models.NewCache(uc, 5*time.Minute),
	}
	req := httptest.NewRequest("GET", "/v1/models", nil)
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for /v1/models, got %d", rec.Code)
	}

	// /v1/chat/completions should route correctly (non-streaming)
	body := `{"model":"gpt-4","messages":[],"stream":false}`
	req = httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	handler.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 for /v1/chat/completions, got %d; body: %s", rec.Code, rec.Body.String())
	}
}

func TestHandler_DecisionEndpointsNativePassthrough(t *testing.T) {
	tests := []struct {
		name         string
		requestPath  string
		upstreamPath string
	}{
		{
			name:         "decisions",
			requestPath:  "/v1/decisions?preview=native%2Bwire",
			upstreamPath: "/v1/decisions",
		},
		{
			name:         "systemone",
			requestPath:  "/v1/systemone?preview=native%2Bwire",
			upstreamPath: "/v1/systemone",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			const requestBody = "{\n  \"model\": \"alias-looking-model\",\n  \"stream\": true,\n  \"native\": {\"value\": 1}\n}"
			const responseBody = "{\n  \"native_result\": [true, null, 3]\n}\n"
			upstreamCalls := 0

			fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				upstreamCalls++
				if r.Method != http.MethodPost {
					t.Errorf("upstream method = %q, want POST", r.Method)
				}
				if r.URL.Path != tt.upstreamPath {
					t.Errorf("upstream path = %q, want %q", r.URL.Path, tt.upstreamPath)
				}
				if r.URL.RawQuery != "preview=native%2Bwire" {
					t.Errorf("upstream raw query = %q, want %q", r.URL.RawQuery, "preview=native%2Bwire")
				}
				gotBody, err := io.ReadAll(r.Body)
				if err != nil {
					t.Fatalf("read upstream body: %v", err)
				}
				if string(gotBody) != requestBody {
					t.Errorf("upstream body = %q, want %q", gotBody, requestBody)
				}

				w.Header().Set("Content-Type", "application/json")
				_, _ = io.WriteString(w, responseBody)
			}))
			defer fakeUpstream.Close()

			tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
			upstreamClient := upstream.NewClient(tp, nil, false)
			upstreamClient.DefaultContextTier = "must-not-be-injected"
			handler := &Handler{upstream: upstreamClient}

			req := httptest.NewRequest(http.MethodPost, tt.requestPath, strings.NewReader(requestBody))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			handler.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body.String())
			}
			if rec.Body.String() != responseBody {
				t.Errorf("response body = %q, want %q", rec.Body.String(), responseBody)
			}
			if upstreamCalls != 1 {
				t.Errorf("upstream calls = %d, want 1", upstreamCalls)
			}

			upstreamCalls = 0
			req = httptest.NewRequest(http.MethodGet, tt.requestPath, nil)
			rec = httptest.NewRecorder()
			handler.ServeHTTP(rec, req)

			if rec.Code != http.StatusMethodNotAllowed {
				t.Errorf("GET status = %d, want 405; body: %s", rec.Code, rec.Body.String())
			}
			var errResp OpenAIErrorResponse
			if err := json.NewDecoder(rec.Body).Decode(&errResp); err != nil {
				t.Fatalf("decode method error: %v", err)
			}
			if errResp.Error.Type != OpenAIErrorTypeInvalidRequest || errResp.Error.Message != "Method not allowed" {
				t.Errorf("GET error = %+v, want normal OpenAI-compatible method error", errResp.Error)
			}
			if upstreamCalls != 0 {
				t.Errorf("GET upstream calls = %d, want 0", upstreamCalls)
			}
		})
	}
}

func TestHandler_DecisionEndpointAllowsLargeBody(t *testing.T) {
	const previousLimit = 10 << 20
	requestBody := []byte(`{"input":"` + strings.Repeat("x", previousLimit) + `"}`)
	if len(requestBody) <= previousLimit {
		t.Fatalf("test body length = %d, want greater than %d", len(requestBody), previousLimit)
	}

	upstreamCalls := 0
	fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamCalls++
		gotBody, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read upstream body: %v", err)
			http.Error(w, "failed to read body", http.StatusInternalServerError)
			return
		}
		if !bytes.Equal(gotBody, requestBody) {
			t.Errorf("upstream body length = %d, want %d", len(gotBody), len(requestBody))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer fakeUpstream.Close()

	tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
	handler := &Handler{upstream: upstream.NewClient(tp, nil, false)}
	req := httptest.NewRequest(http.MethodPost, "/v1/decisions", bytes.NewReader(requestBody))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	handler.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200; body: %s", rec.Code, rec.Body.String())
	}
	if upstreamCalls != 1 {
		t.Errorf("upstream calls = %d, want 1", upstreamCalls)
	}
}

func TestHandler_HandleModels(t *testing.T) {
	fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]interface{}{
			"object": "list",
			"data": []map[string]string{
				{"id": "gpt-4", "object": "model"},
				{"id": "gpt-3.5-turbo", "object": "model"},
			},
		})
	}))
	defer fakeUpstream.Close()

	tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
	uc := upstream.NewClient(tp, nil, false)
	handler := &Handler{
		upstream:    uc,
		modelsCache: models.NewCache(uc, 5*time.Minute),
	}

	req := httptest.NewRequest("GET", "/v1/models", nil)
	rec := httptest.NewRecorder()
	handler.handleModels(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}

	var result map[string]interface{}
	if err := json.NewDecoder(rec.Body).Decode(&result); err != nil {
		t.Fatalf("response is not valid JSON: %v", err)
	}

	data, ok := result["data"].([]interface{})
	if !ok {
		t.Fatal("expected 'data' to be a list")
	}
	if len(data) != 2 {
		t.Fatalf("expected 2 models, got %d", len(data))
	}
}

func TestHandler_HandlePassthrough(t *testing.T) {
	want := map[string]interface{}{
		"id":      "chatcmpl-abc",
		"object":  "chat.completion",
		"choices": []interface{}{},
	}

	fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(want)
	}))
	defer fakeUpstream.Close()

	tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
	uc := upstream.NewClient(tp, nil, false)
	handler := &Handler{
		upstream:    uc,
		modelsCache: models.NewCache(uc, 5*time.Minute),
	}

	body := `{"model":"gpt-4","messages":[],"stream":false}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()

	handler.handlePassthrough(rec, req, "/chat/completions")

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rec.Code, rec.Body.String())
	}

	var got map[string]interface{}
	if err := json.NewDecoder(rec.Body).Decode(&got); err != nil {
		t.Fatalf("response is not valid JSON: %v", err)
	}

	if got["id"] != "chatcmpl-abc" {
		t.Fatalf("expected id 'chatcmpl-abc', got %v", got["id"])
	}
	if got["object"] != "chat.completion" {
		t.Fatalf("expected object 'chat.completion', got %v", got["object"])
	}
}

func TestHandler_HandlePassthrough_AllowsBodyLargerThanFormerLimit(t *testing.T) {
	var receivedSize int
	fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("read upstream request body: %v", err)
		}
		receivedSize = len(body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer fakeUpstream.Close()

	payload := `{"model":"gpt-4","messages":[{"role":"user","content":"` + strings.Repeat("x", 10<<20) + `"}],"stream":false}`
	tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
	h := &Handler{upstream: upstream.NewClient(tp, nil, false)}
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(payload))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()

	h.handlePassthrough(rec, req, "/chat/completions")

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d; body: %s", rec.Code, rec.Body.String())
	}
	if receivedSize <= 10<<20 {
		t.Fatalf("expected upstream request body larger than 10 MiB, got %d bytes", receivedSize)
	}
}

func TestGenerateRequestID(t *testing.T) {
	id1 := copilot.GenerateRequestID()
	id2 := copilot.GenerateRequestID()

	if id1 == "" {
		t.Error("GenerateRequestID should return a non-empty string")
	}

	if !strings.HasPrefix(id1, "req_") {
		t.Errorf("GenerateRequestID should start with 'req_', got %s", id1)
	}

	if id1 == id2 {
		t.Error("GenerateRequestID should generate unique IDs")
	}
}

func TestUpstreamError(t *testing.T) {
	err := &upstream.UpstreamError{
		StatusCode: 429,
		Body:       []byte(`{"error": "rate limited"}`),
	}

	expected := "upstream error: status 429, body: {\"error\": \"rate limited\"}"
	if err.Error() != expected {
		t.Errorf("Expected %q, got %q", expected, err.Error())
	}
}

func TestHandleEmbeddingsNormalizesResponseMetadata(t *testing.T) {
	tests := []struct {
		name           string
		upstreamBody   string
		expectedModel  string
		expectedObject string
	}{
		{
			name:           "null metadata",
			upstreamBody:   `{"object":null,"model":null,"data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}`,
			expectedModel:  "text-embedding-3-small",
			expectedObject: "list",
		},
		{
			name:           "missing metadata",
			upstreamBody:   `{"data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}`,
			expectedModel:  "text-embedding-3-small",
			expectedObject: "list",
		},
		{
			name:           "empty metadata",
			upstreamBody:   `{"object":"","model":"","data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}`,
			expectedModel:  "text-embedding-3-small",
			expectedObject: "list",
		},
		{
			name:           "non-empty upstream metadata",
			upstreamBody:   `{"object":"upstream-list","model":"upstream-model","data":[{"object":"embedding","index":0,"embedding":[0.25,-0.5]}],"usage":{"prompt_tokens":1,"total_tokens":1}}`,
			expectedModel:  "upstream-model",
			expectedObject: "upstream-list",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var forwardedInput []string
			fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				var request struct {
					Input []string `json:"input"`
				}
				if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
					t.Errorf("decode upstream request: %v", err)
				}
				forwardedInput = request.Input
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(tt.upstreamBody))
			}))
			defer fakeUpstream.Close()

			tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
			handler := &Handler{upstream: upstream.NewClient(tp, nil, false)}
			req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(
				`{"model":"text-embedding-3-small","input":"hello"}`,
			))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()

			handler.ServeHTTP(rec, req)

			if rec.Code != http.StatusOK {
				t.Fatalf("expected 200, got %d; body: %s", rec.Code, rec.Body.String())
			}
			if !reflect.DeepEqual(forwardedInput, []string{"hello"}) {
				t.Fatalf("expected string input forwarded as array, got %#v", forwardedInput)
			}

			var response struct {
				Model  string          `json:"model"`
				Object string          `json:"object"`
				Data   json.RawMessage `json:"data"`
				Usage  json.RawMessage `json:"usage"`
			}
			if err := json.Unmarshal(rec.Body.Bytes(), &response); err != nil {
				t.Fatalf("decode response: %v", err)
			}
			if response.Model != tt.expectedModel {
				t.Errorf("model = %q, want %q", response.Model, tt.expectedModel)
			}
			if response.Object != tt.expectedObject {
				t.Errorf("object = %q, want %q", response.Object, tt.expectedObject)
			}
			if string(response.Data) != `[{"object":"embedding","index":0,"embedding":[0.25,-0.5]}]` {
				t.Errorf("data changed: %s", response.Data)
			}
			if string(response.Usage) != `{"prompt_tokens":1,"total_tokens":1}` {
				t.Errorf("usage changed: %s", response.Usage)
			}
		})
	}
}

func TestHandleEmbeddingsPreservesUnnormalizableResponses(t *testing.T) {
	tests := []struct {
		name         string
		status       int
		upstreamBody string
	}{
		{name: "malformed success body", status: http.StatusOK, upstreamBody: `{"broken"`},
		{name: "non-object success body", status: http.StatusOK, upstreamBody: `[1,2,3]`},
		{name: "JSON error success body", status: http.StatusOK, upstreamBody: "{\n  \"error\": \"upstream rejected request\"\n}"},
		{name: "upstream error", status: http.StatusBadRequest, upstreamBody: `{"error":"upstream rejected request"}`},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			fakeUpstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.WriteHeader(tt.status)
				_, _ = w.Write([]byte(tt.upstreamBody))
			}))
			defer fakeUpstream.Close()

			tp := &stubTokenProvider{baseURL: fakeUpstream.URL}
			handler := &Handler{upstream: upstream.NewClient(tp, nil, false)}
			req := httptest.NewRequest(http.MethodPost, "/v1/embeddings", strings.NewReader(
				`{"model":"text-embedding-3-small","input":"hello"}`,
			))
			rec := httptest.NewRecorder()

			handler.ServeHTTP(rec, req)

			if rec.Code != tt.status {
				t.Errorf("status = %d, want %d", rec.Code, tt.status)
			}
			if rec.Body.String() != tt.upstreamBody {
				t.Errorf("body changed: got %q, want %q", rec.Body.String(), tt.upstreamBody)
			}
		})
	}
}

// stubTokenProvider implements upstream.TokenProvider for tests.
type stubTokenProvider struct {
	baseURL string
}

func (s *stubTokenProvider) GetToken(_ context.Context) (string, error) {
	return "test-token", nil
}

func (s *stubTokenProvider) GetBaseURL() string {
	return s.baseURL
}

// TestHandlePassthrough_StreamingNetworkFailure_Returns502 verifies that when
// the upstream connection fails before any response headers are written (e.g.
// connection refused), the client receives a 502 instead of an empty 200.
func TestHandlePassthrough_StreamingNetworkFailure_Returns502(t *testing.T) {
	// Start a listener and immediately close it to get a guaranteed-refused port.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	ln.Close()

	tp := &stubTokenProvider{baseURL: "http://" + addr}
	handler := &Handler{
		upstream: upstream.NewClient(tp, nil, false),
	}

	body := `{"model":"gpt-4","messages":[],"stream":true}`
	req := httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(body))
	req.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()

	handler.handlePassthrough(rec, req, "/chat/completions")

	if rec.Code != http.StatusBadGateway {
		t.Fatalf("expected status 502, got %d; body: %s", rec.Code, rec.Body.String())
	}

	var errResp OpenAIErrorResponse
	if err := json.NewDecoder(rec.Body).Decode(&errResp); err != nil {
		t.Fatalf("failed to decode error response: %v", err)
	}
	if errResp.Error.Type != OpenAIErrorTypeServerError {
		t.Fatalf("expected error type %q, got %q", OpenAIErrorTypeServerError, errResp.Error.Type)
	}
}
