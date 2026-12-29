package proxy

import (
	"bytes"
	"encoding/json"
	"io"
	"strings"
)

// Copilot can reject the JSON body before checking the model's token budget.
// Reserve space for contextTier added by the upstream client.
const responsesBodyLimit = (32 << 20) - (64 << 10)

// trimHistoricalImages only changes the forwarded copy. Never omit images from
// the latest user message or pending tool results, even if they alone exceed
// the budget. If trimming cannot help, preserve the original upstream behavior.
func trimHistoricalImages(body []byte, limit int) ([]byte, int) {
	if len(body) <= limit || !bytes.Contains(body, []byte("data:image/")) {
		return body, 0
	}
	var req map[string]any
	dec := json.NewDecoder(bytes.NewReader(body))
	dec.UseNumber()
	if dec.Decode(&req) != nil || dec.Decode(new(any)) != io.EOF {
		return body, 0
	}
	items, _ := req["input"].([]any)
	lastUser, cutoff := -1, 0
	for i, item := range items {
		msg, _ := item.(map[string]any)
		if msg["role"] == "user" {
			lastUser = i
			cutoff = i
		} else if msg["type"] == "function_call" || msg["type"] == "custom_tool_call" {
			// A later call lets us retire previous tool results even within a single turn.
			cutoff = i
		}
	}
	if cutoff == 0 {
		return body, 0
	}

	const note = "[Earlier image omitted to fit Copilot request size limit.]"
	remaining, count := len(body), 0
	for index, item := range items[:cutoff] {
		msg, _ := item.(map[string]any)
		field := "content"
		switch msg["type"] {
		case "function_call_output", "custom_tool_call_output":
			field = "output"
		case "message", nil:
			if index == lastUser || msg["role"] != "user" {
				continue
			}
		default:
			continue
		}
		parts, _ := msg[field].([]any)
		for i, part := range parts {
			p, _ := part.(map[string]any)
			url, _ := p["image_url"].(string)
			if p["type"] != "input_image" || !strings.HasPrefix(url, "data:image/") || !strings.Contains(url, ";base64,") || len(url) <= len(note) {
				continue
			}
			parts[i] = map[string]string{"type": "input_text", "text": note}
			count++
			remaining -= len(url) - len(note)
			if remaining <= limit {
				var buf bytes.Buffer
				enc := json.NewEncoder(&buf)
				enc.SetEscapeHTML(false)
				if enc.Encode(req) == nil && buf.Len()-1 <= limit {
					return bytes.TrimSpace(buf.Bytes()), count
				}
				return body, 0
			}
		}
	}
	return body, 0
}
