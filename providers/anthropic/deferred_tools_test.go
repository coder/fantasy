package anthropic

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

func TestDeferredTools(t *testing.T) {
	t.Parallel()
	opts := fantasy.ProviderOptions{Name: &ToolOptions{DeferLoading: true}}
	raw, _, warnings, _ := languageModel{}.toTools([]fantasy.Tool{
		fantasy.FunctionTool{Name: "find_tools", InputSchema: map[string]any{}},
		fantasy.FunctionTool{Name: "repo__echo", InputSchema: map[string]any{}, ProviderOptions: opts},
	}, nil, false)
	require.Empty(t, warnings)
	require.NotContains(t, string(raw[0]), "defer_loading")
	require.Contains(t, string(raw[1]), `"defer_loading":true`)

	for _, names := range [][]string{{"repo__echo", "repo__other"}, nil} {
		_, messages, warnings := toPrompt(fantasy.Prompt{
			{Role: fantasy.MessageRoleUser, Content: []fantasy.MessagePart{fantasy.TextPart{Text: "hi"}}},
			{Role: fantasy.MessageRoleAssistant, Content: []fantasy.MessagePart{fantasy.ToolCallPart{ToolCallID: "c1", ToolName: "find_tools", Input: `{}`}}},
			{
				Role:            fantasy.MessageRoleTool,
				ProviderOptions: NewProviderCacheControlOptions(&ProviderCacheControlOptions{CacheControl: CacheControl{Type: "ephemeral"}}),
				Content: []fantasy.MessagePart{fantasy.ToolResultPart{
					ToolCallID:      "c1",
					Output:          fantasy.ToolResultOutputContentText{Text: "raw result"},
					ProviderOptions: fantasy.ProviderOptions{Name: &ToolReferenceOptions{ToolNames: names}},
				}},
			},
		}, true)
		require.Empty(t, warnings)
		got, err := json.Marshal(messages[2].Content[0])
		require.NoError(t, err)
		require.Contains(t, string(got), `"cache_control":{"type":"ephemeral"}`)
		if names == nil {
			require.Contains(t, string(got), `"text":"raw result"`)
			continue
		}
		require.Contains(t, string(got), `"content":[{"tool_name":"repo__echo","type":"tool_reference"},{"tool_name":"repo__other","type":"tool_reference"}]`)
		require.NotContains(t, string(got), "raw result")
	}

	data, err := json.Marshal(opts)
	require.NoError(t, err)
	var rawOpts map[string]json.RawMessage
	require.NoError(t, json.Unmarshal(data, &rawOpts))
	back, err := fantasy.UnmarshalProviderOptions(rawOpts)
	require.NoError(t, err)
	require.Equal(t, opts, back)
}
