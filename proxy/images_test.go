package proxy

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/whtsky/copilot2api/internal/upstream"
)

func TestTrimHistoricalImages(t *testing.T) {
	image := func(c string) string {
		return `{"type":"input_image","image_url":"data:image/png;base64,` + strings.Repeat(c, 512) + `"}`
	}
	old, recent, current := image("A"), image("B"), image("C")
	body := []byte(fmt.Sprintf(`{"metadata":{"n":9007199254740993},"input":[
  {"role":"user","content":[%s,{"type":"input_image","image_url":"https://example.org/a"}]},
  {"type":"function_call_output","output":[%s,{"type":"input_text","text":"keep"}]},
  {"role":"user","content":[%s]}]}`, old, recent, current))
	for _, tc := range []struct {
		name        string
		limit, want int
	}{
		{"at limit", len(body), 0}, {"one", len(body) - 100, 1}, {"two", len(body) - 600, 2}, {"cannot fit", 100, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, n := trimHistoricalImages(body, tc.limit)
			if n != tc.want || !json.Valid(got) {
				t.Fatalf("omitted %d, want %d", n, tc.want)
			}
			if n == 0 {
				if !bytes.Equal(got, body) {
					t.Fatal("unexpected rewrite")
				}
				return
			}
			if len(got) > tc.limit || bytes.Contains(got, []byte("AAAA")) || bytes.Contains(got, []byte("BBBB")) != (n == 1) {
				t.Fatal("incorrect image selection or size")
			}
			for _, s := range []string{"9007199254740993", "https://example.org/a", "keep", "CCCC", "Earlier image omitted"} {
				if !bytes.Contains(got, []byte(s)) {
					t.Errorf("missing %s", s)
				}
			}
		})
	}
	for _, bad := range [][]byte{body[:len(body)-1], append(bytes.Clone(body), '0'), []byte(`{"input":"data:image/png;base64,ABC"}`)} {
		if got, n := trimHistoricalImages(bad, 1); n != 0 || !bytes.Equal(got, bad) {
			t.Fatal("unexpected malformed or text request rewrite")
		}
	}
}

func TestResponsesOversizedToolHistory(t *testing.T) {
	upstreamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil || len(body) > responsesBodyLimit || !json.Valid(body) || !bytes.Contains(body, []byte("Earlier image omitted")) || !bytes.Contains(body, []byte("latest")) {
			t.Error("unexpected upstream body")
			w.WriteHeader(http.StatusRequestEntityTooLarge)
			return
		}
		if bytes.Contains(body, []byte(`"stream":true`)) {
			w.Header().Set("Content-Type", "text/event-stream")
			fmt.Fprint(w, "data: [DONE]\n\n")
		} else {
			fmt.Fprint(w, `{"ok":true}`)
		}
	}))
	defer upstreamServer.Close()
	h := &Handler{upstream: upstream.NewClient(&stubTokenProvider{baseURL: upstreamServer.URL}, nil, false)}
	for _, stream := range []bool{true, false} {
		payload := fmt.Sprintf(`{"stream":%t,"input":[{"role":"user","content":"inspect"},
   {"type":"custom_tool_call_output","output":[{"type":"input_image","image_url":"data:image/png;base64,%s"}]},
   {"type":"custom_tool_call","call_id":"next"},{"type":"custom_tool_call_output","call_id":"next","output":"latest"}]}`, stream, strings.Repeat("A", responsesBodyLimit))
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest("POST", "/v1/responses", strings.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("stream=%v: status %d", stream, rec.Code)
		}
	}
}
