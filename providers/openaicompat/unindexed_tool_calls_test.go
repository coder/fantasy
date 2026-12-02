package openaicompat

import (
	"cmp"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func serveRawSSE(t *testing.T, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func streamFrom(t *testing.T, body string) []fantasy.StreamPart {
	t.Helper()
	srv := serveRawSSE(t, body)
	provider, err := New(WithBaseURL(srv.URL), WithAPIKey("x"))
	require.NoError(t, err)
	lm, err := provider.LanguageModel(t.Context(), "m")
	require.NoError(t, err)
	return streamParts(t, lm, fantasy.Prompt{fantasy.NewUserMessage("hi")})
}

type streamedCall struct {
	id    string
	name  string
	input string
}

func (c streamedCall) String() string {
	return c.id + ":" + c.name + "=" + c.input
}

type toolCallStream struct {
	calls   []streamedCall
	started []string
	finish  fantasy.FinishReason
}

// collectCalls verifies tool-call stream parts: ToolInputEnd counts must match
// ToolInputStart counts per id, deltas attach to the most recently started call
// for that id, and each ToolCall pairs with an uncalled started call whose name
// and streamed deltas match its input (allowing "{}" when no deltas streamed).
func collectCalls(t *testing.T, parts []fantasy.StreamPart) toolCallStream {
	t.Helper()

	type progress struct {
		name   string
		deltas string
		called bool
	}

	var out toolCallStream
	seen := map[string][]*progress{}
	ends := map[string]int{}
	called := map[string]int{}

	matches := func(c *progress, p fantasy.StreamPart) bool {
		if c.called || c.name != p.ToolCallName {
			return false
		}
		return c.deltas == p.ToolCallInput || (c.deltas == "" && p.ToolCallInput == "{}")
	}

	for _, p := range parts {
		switch p.Type {
		case fantasy.StreamPartTypeError:
			t.Fatalf("stream error: %v", p.Error)

		case fantasy.StreamPartTypeToolInputStart:
			seen[p.ID] = append(seen[p.ID], &progress{name: p.ToolCallName})
			out.started = append(out.started, p.ID)

		case fantasy.StreamPartTypeToolInputDelta:
			calls := seen[p.ID]
			require.Greater(t, len(calls), ends[p.ID], "ToolInputDelta without an open ToolInputStart for %s", p.ID)
			calls[len(calls)-1].deltas += p.Delta

		case fantasy.StreamPartTypeToolInputEnd:
			require.Greater(t, len(seen[p.ID]), ends[p.ID], "ToolInputEnd without an open ToolInputStart for %s", p.ID)
			ends[p.ID]++

		case fantasy.StreamPartTypeToolCall:
			require.Greater(t, ends[p.ID], called[p.ID], "ToolCall before ToolInputEnd for %s", p.ID)
			var c *progress
			for _, candidate := range seen[p.ID] {
				if matches(candidate, p) {
					c = candidate
					break
				}
			}
			require.NotNil(t, c, "ToolCall %s:%s=%s matches no started call's name and streamed deltas", p.ID, p.ToolCallName, p.ToolCallInput)
			c.called = true
			called[p.ID]++
			out.calls = append(out.calls, streamedCall{id: p.ID, name: p.ToolCallName, input: p.ToolCallInput})

		case fantasy.StreamPartTypeFinish:
			out.finish = p.FinishReason
		}
	}

	for id, calls := range seen {
		require.Equal(t, len(calls), ends[id], "ToolInputEnd count differs from ToolInputStart count for %s", id)
	}
	return out
}

func callStrings(calls []streamedCall) []string {
	var out []string
	for _, c := range calls {
		out = append(out, c.String())
	}
	return out
}

func TestStream_UnindexedGeminiParallelToolCalls(t *testing.T) {
	t.Parallel()

	// Fixture models a stream where each parallel tool call arrives whole in
	// its own chunk with a unique id, no index field, and a trailing "stop"
	// finish reason.
	capture, err := os.ReadFile("testdata/gemini_parallel_unindexed.sse")
	require.NoError(t, err)

	got := collectCalls(t, streamFrom(t, string(capture)))

	require.Equal(t, []string{
		`call_6886726613787760133:get_weather={"city":"Paris"}`,
		`call_6886726613787759528:get_weather={"city":"Tokyo"}`,
		`call_6886726613787761809:get_weather={"city":"Lima"}`,
	}, callStrings(got.calls))
	require.Equal(t, fantasy.FinishReasonStop, got.finish)
}

func TestStream_UnindexedToolCallShapes(t *testing.T) {
	t.Parallel()

	chunk := func(toolCalls string) string {
		return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` + toolCalls + `]}}]}` + "\n\n"
	}
	finishChunk := func(reason string) string {
		return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"` + reason + `"}]}` + "\n\n"
	}
	const done = "data: [DONE]\n\n"

	tests := []struct {
		name        string
		chunks      []string
		finish      string
		noFinish    bool
		want        []string
		wantStarted []string
		wantFinish  fantasy.FinishReason
	}{
		{
			name: "one call split into id-less fragments",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"function":{"arguments":"1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "fragments that repeat the id and name",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "two calls in one chunk",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:f={"x":2}`},
		},
		{
			name: "calls without ids, same name",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`, `tool-call-1:f={"x":2}`},
		},
		{
			name: "id-less fragment repeating the name before the arguments complete",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":"1}"}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`},
		},
		{
			name: "calls stay in arrival order",
			chunks: []string{
				chunk(`{"id":"z","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"m","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":3}"}}`),
			},
			want: []string{`z:f={"x":1}`, `m:f={"x":2}`, `a:f={"x":3}`},
		},
		{
			name: "complete calls in a stream without a finish reason",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			noFinish:   true,
			want:       []string{`a:f={"x":1}`, `b:f={"x":2}`},
			wantFinish: fantasy.FinishReasonToolCalls,
		},
		{
			name: "indexed deltas are unchanged",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}},{"index":1,"id":"b","type":"function","function":{"name":"g","arguments":""}}`),
				chunk(`{"index":1,"function":{"arguments":"{\"y\":2}"}}`),
				chunk(`{"index":0,"function":{"arguments":"{\"x\":1}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:g={"y":2}`},
		},
		{
			name: "indexed opener continued by id-less fragments",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"function":{"arguments":"{\"x\":"}}`),
				chunk(`{"function":{"arguments":"1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "indexed opener continued by id-less fragments without a finish reason",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"function":{"arguments":"{\"x\":"}}`),
				chunk(`{"function":{"arguments":"1}"}}`),
			},
			noFinish:   true,
			want:       []string{`a:f={"x":1}`},
			wantFinish: fantasy.FinishReasonToolCalls,
		},
		{
			name: "interleaved fragments correlated by id",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"id":"b","type":"function","function":{"name":"g","arguments":"{\"y\":"}}`),
				chunk(`{"id":"a","function":{"arguments":"1}"}}`),
				chunk(`{"id":"b","function":{"arguments":"2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:g={"y":2}`},
		},
		{
			name: "whitespace fragment after complete arguments, same name, no id",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":" "}}`),
			},
			want: []string{`tool-call-0:f={"x":1} `},
		},
		{
			name: "different names without ids, first with empty arguments",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"type":"function","function":{"name":"g","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`tool-call-0:f={}`, `tool-call-1:g={"y":2}`},
		},
		{
			name: "different named call on a bound wire index before the first call completes",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"id":"b","type":"function","function":{"name":"g","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`a:f={"x":`, `b:g={"y":2}`},
		},
		{
			name: "leading empty id-less delta",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"","arguments":""}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"type":"function","function":{"name":"g","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`, `tool-call-1:g={"y":2}`},
		},
		{
			name: "explicit index after synthetic calls took its key",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"b","type":"function","function":{"name":"g","arguments":"{\"y\":2}"}}`),
				chunk(`{"index":0,"id":"c","type":"function","function":{"name":"h","arguments":""}}`),
				chunk(`{"index":0,"function":{"arguments":"{\"z\":3}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:g={"y":2}`, `c:h={"z":3}`},
		},
		{
			name: "unindexed opener continued by indexed deltas with the same id",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"id":"a","function":{"arguments":"1"}}`),
				chunk(`{"index":0,"function":{"arguments":"}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "unindexed delta continues the indexed call with its id",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"id":"a","function":{"arguments":"{\"x\":1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "same name with empty arguments after complete arguments, no id",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":""}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`},
		},
		{
			name: "named delta reusing the id of a complete unindexed call",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `a:f={"x":2}`},
		},
		{
			name: "named delta at a new wire index reusing the id of an incomplete indexed call",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}},{"index":1,"id":"a","type":"function","function":{"name":"f","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`a:f={"x":`, `a:f={"y":2}`},
		},
		{
			name: "unindexed opener continued by an indexed delta repeating its id and name",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "unindexed opener continued by a nameless id-less indexed delta",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"function":{"arguments":"1}"}}`),
			},
			want: []string{`a:f={"x":1}`},
		},
		{
			name: "named delta at wire index 0 reusing the id of an unindexed call",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}`),
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`a:f={}`, `a:f={"y":2}`},
		},
		{
			name: "different id at a bound wire index",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"index":0,"id":"b","type":"function","function":{"name":"g","arguments":"{\"y\":"}}`),
				chunk(`{"index":0,"function":{"arguments":"2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:g={"y":2}`},
		},
		{
			name: "complete named calls with the same id at the same wire index",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}`),
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`a:f={}`, `a:f={"y":2}`},
		},
		{
			name: "nameless fragments with a fresh id each at a bound wire index",
			chunks: []string{
				chunk(`{"index":0,"id":"call_A","type":"function","function":{"name":"list_dir","arguments":""}}`),
				chunk(`{"index":0,"id":"frag1","function":{"arguments":"{\"pa"}}`),
				chunk(`{"index":0,"id":"frag2","function":{"arguments":"th\": \"repo\"}"}}`),
			},
			want: []string{`call_A:list_dir={"path": "repo"}`},
		},
		{
			name: "id continuation after duplicate-id calls arrive at out-of-order indexes",
			chunks: []string{
				chunk(`{"index":1,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"y\":"}}`),
				chunk(`{"id":"a","function":{"arguments":"2}"}}`),
			},
			want:        []string{`a:f={"y":2}`, `a:f={"x":1}`},
			wantStarted: []string{"a", "a"},
		},
		{
			name: "same-name openers with new ids and empty arguments on one wire index",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"index":0,"function":{"arguments":"{\"x\":1}"}}`),
				chunk(`{"index":0,"id":"b","type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"index":0,"function":{"arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:f={"x":2}`},
		},
		{
			name: "same-name call with a new id on one wire index before the first completes",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"id":"b","type":"function","function":{"name":"f","arguments":"{\"y\":2}"}}`),
			},
			want: []string{`a:f={"x":`, `b:f={"y":2}`},
		},
		{
			name: "nameless fragments with a fresh id each and no index",
			chunks: []string{
				chunk(`{"id":"call_A","type":"function","function":{"name":"list_dir","arguments":""}}`),
				chunk(`{"id":"frag1","function":{"arguments":"{\"pa"}}`),
				chunk(`{"id":"frag2","function":{"arguments":"th\": 1}"}}`),
			},
			want: []string{`call_A:list_dir={"path": 1}`},
		},
		{
			name: "indexed opener without id continued by a named delta carrying an id",
			chunks: []string{
				chunk(`{"index":0,"type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"index":0,"id":"x","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`},
		},
		{
			name: "spec opener at a new wire index after a complete unindexed call",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"index":1,"type":"function","function":{"name":"f","arguments":""}}`),
				chunk(`{"index":1,"function":{"arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `tool-call-1:f={"x":2}`},
		},
		{
			name: "named call reusing the id of a call that lost its wire index to a split",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"index":0,"id":"b","type":"function","function":{"name":"f","arguments":"{\"y\":2}"}}`),
				chunk(`{"index":1,"id":"a","type":"function","function":{"name":"f","arguments":"{\"z\":3}"}}`),
			},
			want: []string{`a:f={"x":`, `b:f={"y":2}`, `a:f={"z":3}`},
		},
		{
			name: "named same-id call at wire index 1 after an incomplete unindexed call",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"path\":"}}`),
				chunk(`{"index":1,"id":"a","type":"function","function":{"name":"f","arguments":"{\"path\":\"b\"}"}}`),
			},
			want: []string{`a:f={"path":`, `a:f={"path":"b"}`},
		},
		{
			name: "id-less stream cut mid-arguments by length",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
			},
			finish:      "length",
			wantStarted: []string{"a"},
			wantFinish:  fantasy.FinishReasonLength,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			body := strings.Join(tt.chunks, "")
			if !tt.noFinish {
				body += finishChunk(cmp.Or(tt.finish, "stop"))
			}
			body += done

			got := collectCalls(t, streamFrom(t, body))

			require.Equal(t, tt.want, callStrings(got.calls))

			wantStarted := tt.wantStarted
			if wantStarted == nil {
				for _, c := range got.calls {
					wantStarted = append(wantStarted, c.id)
				}
			}
			require.Equal(t, wantStarted, got.started)

			require.Equal(t, cmp.Or(tt.wantFinish, fantasy.FinishReasonStop), got.finish)
		})
	}
}
