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

// PROSE: serveRawSSE answers every request with body verbatim as an SSE stream.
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
	id     string
	name   string
	input  string
	deltas string
}

// PROSE: collectCalls returns the emitted tool calls in order with their concatenated input deltas, and the finish reason; it fails on stream errors and on a ToolInputStart count that differs from the ToolCall count.
func collectCalls(t *testing.T, parts []fantasy.StreamPart) ([]streamedCall, fantasy.FinishReason) {
	t.Helper()

	var (
		calls  []streamedCall
		starts int
		finish fantasy.FinishReason
	)
	deltas := map[string]string{}

	for _, p := range parts {
		switch p.Type {
		case fantasy.StreamPartTypeError:
			t.Fatalf("stream error: %v", p.Error)
		case fantasy.StreamPartTypeToolInputStart:
			starts++
		case fantasy.StreamPartTypeToolInputDelta:
			deltas[p.ID] += p.Delta
		case fantasy.StreamPartTypeToolCall:
			calls = append(calls, streamedCall{id: p.ID, name: p.ToolCallName, input: p.ToolCallInput})
		case fantasy.StreamPartTypeFinish:
			finish = p.FinishReason
		}
	}

	require.Equal(t, len(calls), starts, "one ToolInputStart per ToolCall")
	for i := range calls {
		calls[i].deltas = deltas[calls[i].id]
	}
	return calls, finish
}

func TestStream_GeminiParallelToolCallsWithoutIndex(t *testing.T) {
	t.Parallel()

	// PROSE: the testdata is a live capture of Google's OpenAI-compatible endpoint through the Coder AI gateway; each parallel call arrives whole in its own chunk with no index.
	capture, err := os.ReadFile("testdata/gemini_parallel_unindexed.sse")
	require.NoError(t, err)

	calls, finish := collectCalls(t, streamFrom(t, string(capture)))

	want := []struct{ id, input string }{
		{"call_6886726613787760133", `{"city":"Paris"}`},
		{"call_6886726613787759528", `{"city":"Tokyo"}`},
		{"call_6886726613787761809", `{"city":"Lima"}`},
	}
	require.Len(t, calls, len(want))
	for i, w := range want {
		require.Equal(t, w.id, calls[i].id)
		require.Equal(t, "get_weather", calls[i].name)
		require.Equal(t, w.input, calls[i].input)
		require.Equal(t, w.input, calls[i].deltas, "streamed input deltas must match the final input")
	}

	// PROSE: Google reports "stop" on tool-call turns and the provider keeps that reason.
	require.Equal(t, fantasy.FinishReasonStop, finish)
}

func TestStream_UnindexedToolCallShapes(t *testing.T) {
	t.Parallel()

	chunk := func(toolCalls string) string {
		return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` + toolCalls + `]}}]}` + "\n\n"
	}
	const (
		finishStop = `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n"
		done       = "data: [DONE]\n\n"
	)

	tests := []struct {
		name       string
		chunks     []string
		noFinish   bool
		want       []string
		wantFinish fantasy.FinishReason
	}{
		{
			name: "one call split into id-less fragments",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"function":{"arguments":"1}"}}`),
			},
			want: []string{`a={"x":1}`},
		},
		{
			name: "fragments that repeat the id and name",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"1}"}}`),
			},
			want: []string{`a={"x":1}`},
		},
		{
			name: "two calls in one chunk",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a={"x":1}`, `b={"x":2}`},
		},
		{
			name: "calls without ids, same name",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`tool-call-0={"x":1}`, `tool-call-1={"x":2}`},
		},
		{
			name: "id-less fragment repeating the name before the arguments complete",
			chunks: []string{
				chunk(`{"type":"function","function":{"name":"f","arguments":"{\"x\":"}}`),
				chunk(`{"type":"function","function":{"name":"f","arguments":"1}"}}`),
			},
			want: []string{`tool-call-0={"x":1}`},
		},
		{
			name: "calls stay in arrival order",
			chunks: []string{
				chunk(`{"id":"z","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"m","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":3}"}}`),
			},
			want: []string{`z={"x":1}`, `m={"x":2}`, `a={"x":3}`},
		},
		{
			name: "complete calls in a stream without a finish reason",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			noFinish:   true,
			want:       []string{`a={"x":1}`, `b={"x":2}`},
			wantFinish: fantasy.FinishReasonToolCalls,
		},
		{
			name: "indexed deltas are unchanged",
			chunks: []string{
				chunk(`{"index":0,"id":"a","type":"function","function":{"name":"f","arguments":""}},{"index":1,"id":"b","type":"function","function":{"name":"g","arguments":""}}`),
				chunk(`{"index":1,"function":{"arguments":"{\"y\":2}"}}`),
				chunk(`{"index":0,"function":{"arguments":"{\"x\":1}"}}`),
			},
			want: []string{`a={"x":1}`, `b={"y":2}`},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			body := strings.Join(tt.chunks, "")
			if !tt.noFinish {
				body += finishStop
			}
			body += done

			calls, finish := collectCalls(t, streamFrom(t, body))

			var got []string
			for _, c := range calls {
				require.Equal(t, c.input, c.deltas)
				got = append(got, c.id+"="+c.input)
			}
			require.Equal(t, tt.want, got)
			require.Equal(t, cmp.Or(tt.wantFinish, fantasy.FinishReasonStop), finish)
		})
	}
}
