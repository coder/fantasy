package openaicompat

import (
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

// collectCalls checks each call's start, delta, end, and ToolCall sequence
// (matching name and concatenated deltas) and returns the emitted calls and
// finish reason.
func collectCalls(t *testing.T, parts []fantasy.StreamPart) ([]string, fantasy.FinishReason) {
	t.Helper()

	type progress struct {
		name   string
		deltas string
		ended  bool
		called bool
	}

	var (
		calls  []string
		finish fantasy.FinishReason
	)
	seen := map[string]*progress{}

	for _, p := range parts {
		switch p.Type {
		case fantasy.StreamPartTypeError:
			t.Fatalf("stream error: %v", p.Error)

		case fantasy.StreamPartTypeToolInputStart:
			require.NotContains(t, seen, p.ID, "second ToolInputStart for %s", p.ID)
			seen[p.ID] = &progress{name: p.ToolCallName}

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
			require.Equal(t, c.deltas, p.ToolCallInput, "streamed input deltas differ from the final input for %s", p.ID)
			calls = append(calls, streamedCall{id: p.ID, name: p.ToolCallName, input: p.ToolCallInput}.String())

		case fantasy.StreamPartTypeFinish:
			finish = p.FinishReason
		}
	}

	for id, c := range seen {
		require.True(t, c.called, "no ToolCall for %s", id)
	}
	return calls, finish
}

func TestStream_UnindexedGeminiParallelToolCalls(t *testing.T) {
	t.Parallel()

	// Fixture models a stream where each parallel tool call arrives whole in
	// its own chunk with a unique id, no index field, and a trailing "stop"
	// finish reason.
	capture, err := os.ReadFile("testdata/gemini_parallel_unindexed.sse")
	require.NoError(t, err)

	calls, finish := collectCalls(t, streamFrom(t, string(capture)))

	require.Equal(t, []string{
		`call_6886726613787760133:get_weather={"city":"Paris"}`,
		`call_6886726613787759528:get_weather={"city":"Tokyo"}`,
		`call_6886726613787761809:get_weather={"city":"Lima"}`,
	}, calls)
	require.Equal(t, fantasy.FinishReasonStop, finish)
}

// PROSE: TestStream_UnindexedGeminiLengthSuppressesToolCalls replays a live gemini-3.1-pro-preview capture that ends with finish_reason "length" after two complete index-less calls; both calls end their input but none is dispatched.
func TestStream_UnindexedGeminiLengthSuppressesToolCalls(t *testing.T) {
	t.Parallel()

	capture, err := os.ReadFile("testdata/gemini_unindexed_length.sse")
	require.NoError(t, err)

	var (
		inputEnds int
		toolCalls int
		finish    fantasy.FinishReason
	)
	for _, p := range streamFrom(t, string(capture)) {
		switch p.Type {
		case fantasy.StreamPartTypeError:
			t.Fatalf("stream error: %v", p.Error)
		case fantasy.StreamPartTypeToolInputEnd:
			inputEnds++
		case fantasy.StreamPartTypeToolCall:
			toolCalls++
		case fantasy.StreamPartTypeFinish:
			finish = p.FinishReason
		}
	}

	require.Equal(t, 2, inputEnds)
	require.Zero(t, toolCalls)
	require.Equal(t, fantasy.FinishReasonLength, finish)
}

func TestStream_UnindexedToolCallShapes(t *testing.T) {
	t.Parallel()

	chunk := func(toolCalls string) string {
		return `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{"tool_calls":[` + toolCalls + `]}}]}` + "\n\n"
	}
	const end = `data: {"id":"c","object":"chat.completion.chunk","created":1,"model":"m","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" +
		"data: [DONE]\n\n"

	tests := []struct {
		name   string
		chunks []string
		want   []string
	}{
		{
			name: "two calls in one chunk",
			chunks: []string{
				chunk(`{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}},{"id":"b","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`a:f={"x":1}`, `b:f={"x":2}`},
		},
		{
			name: "calls with empty ids stay separate",
			chunks: []string{
				chunk(`{"id":"","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}`),
				chunk(`{"id":"","type":"function","function":{"name":"f","arguments":"{\"x\":2}"}}`),
			},
			want: []string{`tool-call-0:f={"x":1}`, `tool-call-1:f={"x":2}`},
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
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			calls, finish := collectCalls(t, streamFrom(t, strings.Join(tt.chunks, "")+end))

			require.Equal(t, tt.want, calls)
			require.Equal(t, fantasy.FinishReasonStop, finish)
		})
	}
}
