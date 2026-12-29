package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestToolSearchRequest(t *testing.T) {
	t.Parallel()

	tool := func(name string, deferred bool) fantasy.FunctionTool {
		ft := fantasy.FunctionTool{Name: name, InputSchema: map[string]any{"properties": map[string]any{}}}
		if deferred {
			ft.ProviderOptions = NewToolOptions(&ToolOptions{DeferLoading: true})
		}
		return ft
	}
	const text = `{"type":"text","text":"search output"}`
	const reference = `{"type":"tool_reference","tool_name":"echo"}`

	for _, tc := range []struct {
		name    string
		tools   []fantasy.Tool
		names   []string
		output  fantasy.ToolResultOutputContent
		content string
	}{
		{name: "references deferred tools", tools: []fantasy.Tool{tool("find", false), tool("echo", true)}, names: []string{"echo"}, content: "[" + reference + "]"},
		{name: "skips unknown, loaded, and repeated names", tools: []fantasy.Tool{tool("find", false), tool("echo", true)}, names: []string{"gone", "find", "echo", "echo"}, content: "[" + reference + "]"},
		{name: "sends text when no name remains", tools: []fantasy.Tool{tool("find", false)}, names: []string{"echo"}, content: "[" + text + "]"},
		{name: "sends text without tools", names: []string{"echo"}, content: "[" + text + "]"},
		{name: "keeps errors", tools: []fantasy.Tool{tool("find", false), tool("echo", true)}, names: []string{"echo"}, output: fantasy.ToolResultOutputContentError{Error: errors.New("failed")}, content: `[{"type":"text","text":"failed"}]`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			server, calls := newAnthropicJSONServer(mockAnthropicGenerateResponse())
			defer server.Close()
			provider, err := New(WithAPIKey("test-api-key"), WithBaseURL(server.URL))
			require.NoError(t, err)
			model, err := provider.LanguageModel(context.Background(), "claude-opus-5-6")
			require.NoError(t, err)

			output := tc.output
			if output == nil {
				output = fantasy.ToolResultOutputContentText{Text: "search output"}
			}
			options := &ToolReferenceOptions{ToolNames: tc.names}
			before := append([]string(nil), tc.names...)
			prompt := append(testPrompt(),
				fantasy.Message{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{
					fantasy.ToolCallPart{ToolCallID: "call_1", ToolName: "find", Input: "{}"},
				}},
				fantasy.Message{
					Role: fantasy.MessageRoleTool,
					Content: []fantasy.MessagePart{fantasy.ToolResultPart{
						ToolCallID:      "call_1",
						Output:          output,
						ProviderOptions: fantasy.ProviderOptions{Name: options},
					}},
					ProviderOptions: NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: CacheControl{Type: "ephemeral"}}),
				},
			)
			_, err = model.Generate(context.Background(), fantasy.Call{Prompt: prompt, Tools: tc.tools})
			require.NoError(t, err)

			call := awaitAnthropicCall(t, calls)
			messages := call.body["messages"].([]any)
			result := messages[len(messages)-1].(map[string]any)["content"].([]any)[0].(map[string]any)
			content, err := json.Marshal(result["content"])
			require.NoError(t, err)
			require.JSONEq(t, tc.content, string(content))
			require.NotNil(t, result["cache_control"], "the message cache breakpoint must survive")
			require.Equal(t, before, options.ToolNames, "the caller's prompt must not change")

			sent, _ := call.body["tools"].([]any)
			require.Len(t, sent, len(tc.tools))
			for i, raw := range sent {
				_, deferred := raw.(map[string]any)["defer_loading"]
				require.Equal(t, deferLoading(tc.tools[i].(fantasy.FunctionTool).ProviderOptions), deferred)
			}
		})
	}
}

func TestToolSearchOptionsRoundTrip(t *testing.T) {
	t.Parallel()

	for _, options := range []fantasy.ProviderOptions{
		NewToolOptions(&ToolOptions{DeferLoading: true}),
		{Name: &ToolReferenceOptions{ToolNames: []string{"echo"}}},
	} {
		data, err := json.Marshal(options)
		require.NoError(t, err)
		var raw map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(data, &raw))
		decoded, err := fantasy.UnmarshalProviderOptions(raw)
		require.NoError(t, err)
		require.Equal(t, options, decoded)
	}
}

func TestSupportsToolSearch(t *testing.T) {
	t.Parallel()

	for model, want := range map[string]bool{
		"claude-3-5-sonnet-20241022": false,
		"claude-sonnet-4-20250514":   false,
		"claude-opus-4-1-20250805":   false,
		"claude-haiku-4-5-20251001":  true,
		"claude-opus-4-6":            true,
		"claude-sonnet-5":            true,
		"claude-fable-5-2":           true,
		"claude-mythos-preview":      true,
		"my-claude-alias":            false,
		"gpt-5":                      false,
	} {
		require.Equal(t, want, SupportsToolSearch(model), model)
	}
}
