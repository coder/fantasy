package openai

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/openai/openai-go/v3"
	"github.com/stretchr/testify/require"
)

func TestResponsesAdditionalTools(t *testing.T) {
	t.Parallel()

	tool := func(name string) fantasy.FunctionTool {
		return fantasy.FunctionTool{Name: name, InputSchema: map[string]any{"type": "object"}}
	}
	toolTurn := func(callID string, inline ...string) []fantasy.Message {
		return []fantasy.Message{
			{
				Role:    fantasy.MessageRoleAssistant,
				Content: []fantasy.MessagePart{fantasy.ToolCallPart{ToolCallID: callID, ToolName: "find_tools", Input: "{}"}},
			},
			{
				Role:            fantasy.MessageRoleTool,
				ProviderOptions: NewResponsesAdditionalToolsOptions(inline...),
				Content: []fantasy.MessagePart{fantasy.ToolResultPart{
					ToolCallID: callID,
					Output:     fantasy.ToolResultOutputContentText{Text: "{}"},
				}},
			},
		}
	}

	model := newResponsesLanguageModel("gpt-5.4", Name, openai.Client{}, fantasy.ObjectModeAuto, nil, nil)

	t.Run("EmitsInlineAndRemovesFromTopLevel", func(t *testing.T) {
		t.Parallel()

		prompt := fantasy.Prompt{fantasy.NewUserMessage("find echo")}
		prompt = append(prompt, toolTurn("call_1", "repo__echo", "repo__missing")...)
		prompt = append(prompt, toolTurn("call_2", "repo__echo", "repo__list")...)

		params, warnings, err := model.prepareParams(fantasy.Call{
			Prompt: prompt,
			Tools:  []fantasy.Tool{tool("find_tools"), tool("repo__echo"), tool("repo__list")},
		})
		require.NoError(t, err)
		require.Empty(t, warnings)

		raw, err := json.Marshal(params)
		require.NoError(t, err)

		var body struct {
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
			Input []struct {
				Type   string `json:"type"`
				Role   string `json:"role"`
				CallID string `json:"call_id"`
				Tools  []struct {
					Type string `json:"type"`
					Name string `json:"name"`
				} `json:"tools"`
			} `json:"input"`
		}
		require.NoError(t, json.Unmarshal(raw, &body))

		require.Len(t, body.Tools, 1)
		require.Equal(t, "find_tools", body.Tools[0].Name)

		type addition struct {
			prevType   string
			prevCallID string
			role       string
			names      []string
		}
		var additions []addition
		for i, item := range body.Input {
			if item.Type != "additional_tools" {
				continue
			}
			var names []string
			for _, ft := range item.Tools {
				require.Equal(t, "function", ft.Type)
				names = append(names, ft.Name)
			}
			additions = append(additions, addition{
				prevType:   body.Input[i-1].Type,
				prevCallID: body.Input[i-1].CallID,
				role:       item.Role,
				names:      names,
			})
		}
		require.Equal(t, []addition{
			{prevType: "function_call_output", prevCallID: "call_1", role: "developer", names: []string{"repo__echo"}},
			{prevType: "function_call_output", prevCallID: "call_2", role: "developer", names: []string{"repo__list"}},
		}, additions)
	})

	t.Run("FallbackWithoutInlineTools", func(t *testing.T) {
		t.Parallel()

		// Compaction: tool message gone, all tools remain top-level.
		params, _, err := model.prepareParams(fantasy.Call{
			Prompt: fantasy.Prompt{fantasy.NewUserMessage("summary")},
			Tools:  []fantasy.Tool{tool("find_tools"), tool("repo__echo")},
		})
		require.NoError(t, err)
		raw, err := json.Marshal(params)
		require.NoError(t, err)
		require.NotContains(t, string(raw), `"additional_tools"`)
		require.Contains(t, string(raw), `"repo__echo"`)

		// No tools in call: inline declarations are skipped cleanly.
		prompt := append(fantasy.Prompt{fantasy.NewUserMessage("hi")}, toolTurn("call_1", "repo__echo")...)
		params, _, err = model.prepareParams(fantasy.Call{Prompt: prompt})
		require.NoError(t, err)
		raw, err = json.Marshal(params)
		require.NoError(t, err)
		require.NotContains(t, string(raw), `"additional_tools"`)
	})

	t.Run("OptionsRoundTrip", func(t *testing.T) {
		t.Parallel()

		opts := NewResponsesAdditionalToolsOptions("repo__echo", "repo__list")
		data, err := json.Marshal(opts)
		require.NoError(t, err)
		var raw map[string]json.RawMessage
		require.NoError(t, json.Unmarshal(data, &raw))
		got, err := fantasy.UnmarshalProviderOptions(raw)
		require.NoError(t, err)
		require.Equal(t, opts, got)
	})
}

func TestResponsesSupportsAdditionalTools(t *testing.T) {
	t.Parallel()

	for _, tc := range []struct {
		model string
		want  bool
	}{
		{"gpt-5.4", true},
		{"gpt-5.4-mini", true},
		{"gpt-5.5", true},
		{"gpt-5.6-sol", true},
		{"gpt-6.1-sol", true},
		{"gpt-6-luna", true},
		{"GPT-5.4 ", true},
		{"gpt-5.3", false},
		{"gpt-5", false},
		{"gpt-4o", false},
		{"o3", false},
		{"gpt-60", false},
	} {
		require.Equal(t, tc.want, ResponsesSupportsAdditionalTools(tc.model), tc.model)
	}
}
