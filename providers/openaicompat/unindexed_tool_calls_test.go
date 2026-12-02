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

// collectCalls asserts the per-id lifecycle (ToolInputStart, deltas,
// ToolInputEnd, and at most one ToolCall matching the start name and
// concatenated deltas, allowing "{}" when no deltas streamed) and returns the
// emitted calls, started ids, and finish reason.
func collectCalls(t *testing.T, parts []fantasy.StreamPart) toolCallStream {
	t.Helper()

	type progress struct {
		name   string
		deltas string
		ended  bool
		called bool
	}

	var out toolCallStream
	seen := map[string]*progress{}

	for _, p := range parts {
		switch p.Type {
		case fantasy.StreamPartTypeError:
			t.Fatalf("stream error: %v", p.Error)

		case fantasy.StreamPartTypeToolInputStart:
			require.NotContains(t, seen, p.ID, "second ToolInputStart for %s", p.ID)
			seen[p.ID] = &progress{name: p.ToolCallName}
			out.started = append(out.started, p.ID)

		case fantasy.StreamPartTypeToolInputDelta:
			c := seen[p.ID]
			require.NotNil(t, c, "ToolInputDelta before ToolInputStart for %s", p.ID)
			require.False(t, c.ended, "ToolInputDelta after ToolInputEnd for %s", p.ID)
			c.deltas += p.Delta

		case fantasy.StreamPartTypeToolInputEnd:
			c := seen[p.ID]
			require.NotNil(t, c, "ToolInputEnd before ToolInputStart for %s", p.ID)
			require.False(t, c.ended, "second ToolInputEnd for %s", p.ID)
			c.ended = true

		case fantasy.StreamPartTypeToolCall:
			c := seen[p.ID]
			require.NotNil(t, c, "ToolCall before ToolInputStart for %s", p.ID)
			require.True(t, c.ended, "ToolCall before ToolInputEnd for %s", p.ID)
			require.False(t, c.called, "second ToolCall for %s", p.ID)
			c.called = true

			require.Equal(t, c.name, p.ToolCallName, "ToolCall name differs from ToolInputStart for %s", p.ID)
			if c.deltas != "" || p.ToolCallInput != "{}" {
				require.Equal(t, c.deltas, p.ToolCallInput, "streamed input deltas differ from the final input for %s", p.ID)
			}
			out.calls = append(out.calls, streamedCall{id: p.ID, name: p.ToolCallName, input: p.ToolCallInput})

		case fantasy.StreamPartTypeFinish:
			out.finish = p.FinishReason
		}
	}

	for id, c := range seen {
		require.True(t, c.ended, "no ToolInputEnd for %s", id)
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
