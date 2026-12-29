package anthropic

import (
	"encoding/json"
	"maps"
	"slices"
	"strings"

	"charm.land/fantasy"
	"github.com/charmbracelet/anthropic-sdk-go"
)

// Global type identifiers for client-side tool search provider data.
const (
	TypeToolOptions          = Name + ".tool_options"
	TypeToolReferenceOptions = Name + ".tool_reference_options"
)

func init() {
	fantasy.RegisterProviderType(TypeToolOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ToolOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
	fantasy.RegisterProviderType(TypeToolReferenceOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ToolReferenceOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
}

// ToolOptions configures a function tool for the Anthropic provider.
type ToolOptions struct {
	// DeferLoading keeps the tool definition out of the model's context, and
	// so out of the cached prompt prefix, until a tool result references it.
	// Anthropic rejects requests whose tools are all deferred.
	DeferLoading bool `json:"defer_loading"`
}

// Options implements the ProviderOptionsData interface.
func (*ToolOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ToolOptions.
func (o ToolOptions) MarshalJSON() ([]byte, error) {
	type plain ToolOptions
	return fantasy.MarshalProviderType(TypeToolOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ToolOptions.
func (o *ToolOptions) UnmarshalJSON(data []byte) error {
	type plain ToolOptions
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*o = ToolOptions(p)
	return nil
}

// NewToolOptions creates function tool options for the Anthropic provider.
func NewToolOptions(opts *ToolOptions) fantasy.ProviderOptions {
	return fantasy.ProviderOptions{Name: opts}
}

// ToolReferenceOptions makes a text tool result load deferred tools. The
// result is sent as tool_reference blocks, which Anthropic expands into full
// tool definitions, instead of its text. Names that the request does not
// define as deferred tools are skipped, because Anthropic rejects them. The
// text is sent when no name remains.
type ToolReferenceOptions struct {
	ToolNames []string `json:"tool_names"`
}

// Options implements the ProviderOptionsData interface.
func (*ToolReferenceOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info for ToolReferenceOptions.
func (o ToolReferenceOptions) MarshalJSON() ([]byte, error) {
	type plain ToolReferenceOptions
	return fantasy.MarshalProviderType(TypeToolReferenceOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info for ToolReferenceOptions.
func (o *ToolReferenceOptions) UnmarshalJSON(data []byte) error {
	type plain ToolReferenceOptions
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*o = ToolReferenceOptions(p)
	return nil
}

// SupportsToolSearch reports whether the model accepts deferred tools and
// tool_reference blocks, which shipped with Claude 4.5. Model IDs without a
// recognizable version are reported as unsupported.
func SupportsToolSearch(modelID string) bool {
	if strings.Contains(strings.ToLower(modelID), "claude-mythos-preview") {
		return true
	}
	major, minor, ok := claudeVersion(modelID)
	return ok && (major > 4 || (major == 4 && minor >= 5))
}

func deferLoading(options fantasy.ProviderOptions) bool {
	toolOptions, ok := options[Name].(*ToolOptions)
	return ok && toolOptions != nil && toolOptions.DeferLoading
}

func toolReferences(options fantasy.ProviderOptions) []string {
	references, ok := options[Name].(*ToolReferenceOptions)
	if !ok || references == nil {
		return nil
	}
	return references.ToolNames
}

func toolReferenceContent(names []string) []anthropic.ToolResultBlockParamContentUnion {
	content := make([]anthropic.ToolResultBlockParamContentUnion, 0, len(names))
	for _, name := range names {
		content = append(content, anthropic.ToolResultBlockParamContentUnion{
			OfToolReference: &anthropic.ToolReferenceBlockParam{ToolName: name},
		})
	}
	return content
}

// resolveToolReferences returns the prompt with every ToolReferenceOptions
// limited to the deferred tools in tools. The input prompt is not modified.
func resolveToolReferences(prompt fantasy.Prompt, tools []fantasy.Tool) fantasy.Prompt {
	deferred := make(map[string]bool)
	for _, tool := range tools {
		if ft, ok := tool.(fantasy.FunctionTool); ok && deferLoading(ft.ProviderOptions) {
			deferred[ft.Name] = true
		}
	}
	var resolved fantasy.Prompt
	for i, msg := range prompt {
		if msg.Role != fantasy.MessageRoleTool {
			continue
		}
		var content []fantasy.MessagePart
		for j, part := range msg.Content {
			result, ok := fantasy.AsMessagePart[fantasy.ToolResultPart](part)
			if !ok {
				continue
			}
			names := toolReferences(result.ProviderOptions)
			var known []string
			for _, name := range names {
				if deferred[name] && !slices.Contains(known, name) {
					known = append(known, name)
				}
			}
			if slices.Equal(names, known) {
				continue
			}
			if content == nil {
				content = slices.Clone(msg.Content)
			}
			result.ProviderOptions = maps.Clone(result.ProviderOptions)
			result.ProviderOptions[Name] = &ToolReferenceOptions{ToolNames: known}
			content[j] = result
		}
		if content == nil {
			continue
		}
		if resolved == nil {
			resolved = slices.Clone(prompt)
		}
		resolved[i].Content = content
	}
	if resolved == nil {
		return prompt
	}
	return resolved
}
