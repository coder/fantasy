package anthropic

import (
	"encoding/json"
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

// ToolOptions configures a function tool for the Anthropic provider. It takes
// the place of cache control options, which Anthropic rejects on a deferred
// tool.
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
// define as deferred tools are skipped, because Anthropic rejects names it
// cannot resolve. The text is sent when no name remains, and by providers other
// than Anthropic.
//
// It takes the place of cache control options on the tool result, so set the
// cache breakpoint on the message instead.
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

// NewToolReferenceOptions creates tool result options that load the named
// deferred tools.
func NewToolReferenceOptions(toolNames ...string) fantasy.ProviderOptions {
	return fantasy.ProviderOptions{Name: &ToolReferenceOptions{ToolNames: toolNames}}
}

// SupportsToolSearch reports whether the model accepts deferred tools and
// tool_reference blocks, which shipped with Claude 4.5. Model IDs without a
// recognizable version are reported as unsupported. The platform that serves
// the model must accept them too.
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

// resolveToolReferences returns a copy of the prompt whose tool references are
// limited to the deferred tools in tools. History can outlive a tool, and
// Anthropic rejects a request that references a tool it does not define.
func resolveToolReferences(prompt fantasy.Prompt, tools []fantasy.Tool) fantasy.Prompt {
	deferred := make(map[string]bool)
	for _, tool := range tools {
		if ft, ok := tool.(fantasy.FunctionTool); ok && deferLoading(ft.ProviderOptions) {
			deferred[ft.Name] = true
		}
	}
	resolved := slices.Clone(prompt)
	for i, msg := range resolved {
		if msg.Role != fantasy.MessageRoleTool {
			continue
		}
		content := slices.Clone(msg.Content)
		for j, part := range content {
			result, ok := fantasy.AsMessagePart[fantasy.ToolResultPart](part)
			if !ok {
				continue
			}
			names := toolReferences(result.ProviderOptions)
			if len(names) == 0 {
				continue
			}
			var known []string
			for _, name := range names {
				if deferred[name] && !slices.Contains(known, name) {
					known = append(known, name)
				}
			}
			result.ProviderOptions = NewToolReferenceOptions(known...)
			content[j] = result
		}
		resolved[i].Content = content
	}
	return resolved
}
