package openaicompat

import (
	"encoding/json"
	"testing"

	"charm.land/fantasy"
	"github.com/stretchr/testify/require"
)

// Gemini streams parallel calls without an index and signs only the first.
// Each call must come back with exactly the extra_content it arrived with.
func TestStream_ToolCallExtraContentRoundTrip(t *testing.T) {
	t.Parallel()

	parts := streamFrom(t, `data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{\"p\":1}"},"extra_content":{"google":{"thought_signature":"sig+/="}}}]}}]}

data: {"id":"1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"tool_calls":[{"id":"b","type":"function","function":{"name":"read","arguments":"{\"p\":2}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]

`)

	var content []fantasy.MessagePart
	for _, part := range parts {
		if part.Type == fantasy.StreamPartTypeToolCall {
			content = append(content, fantasy.ToolCallPart{
				ToolCallID: part.ID, ToolName: part.ToolCallName, Input: part.ToolCallInput,
				ProviderOptions: fantasy.ProviderOptions(part.ProviderMetadata),
			})
		}
	}
	messages, warnings := ToPromptFunc(fantasy.Prompt{{Role: fantasy.MessageRoleAssistant, Content: content}}, Name, "gemini")
	require.Empty(t, warnings)
	require.Len(t, messages, 1)
	body, err := json.Marshal(messages[0])
	require.NoError(t, err)
	var message struct {
		ToolCalls []struct {
			ID           string          `json:"id"`
			ExtraContent json.RawMessage `json:"extra_content"`
		} `json:"tool_calls"`
	}
	require.NoError(t, json.Unmarshal(body, &message))
	require.Len(t, message.ToolCalls, 2)
	require.Equal(t, "a", message.ToolCalls[0].ID)
	require.JSONEq(t, `{"google":{"thought_signature":"sig+/="}}`, string(message.ToolCalls[0].ExtraContent))
	require.Equal(t, "b", message.ToolCalls[1].ID)
	require.Empty(t, message.ToolCalls[1].ExtraContent)
}
