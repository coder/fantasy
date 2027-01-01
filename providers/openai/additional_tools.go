package openai

import (
	"encoding/json"
	"slices"
	"strings"

	"charm.land/fantasy"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/responses"
)

// TypeResponsesAdditionalToolsOptions identifies [ResponsesAdditionalToolsOptions]
// in serialized provider options.
const TypeResponsesAdditionalToolsOptions = Name + ".responses_additional_tools_options"

func init() {
	fantasy.RegisterProviderType(TypeResponsesAdditionalToolsOptions, func(data []byte) (fantasy.ProviderOptionsData, error) {
		var v ResponsesAdditionalToolsOptions
		if err := json.Unmarshal(data, &v); err != nil {
			return nil, err
		}
		return &v, nil
	})
}

// ResponsesAdditionalToolsOptions appends an `additional_tools` input item
// after a tool message in OpenAI Responses API requests, declaring the named
// function tools at that position in the conversation instead of in the
// top-level `tools` array. Because earlier items stay byte-identical, adding a
// tool mid-conversation does not invalidate the cached prefix.
//
// Each named tool must be present in [fantasy.Call.Tools] as a
// [fantasy.FunctionTool]; names not in Call.Tools are skipped, and each tool is
// emitted at most once (at its first occurrence). Tools declared inline are
// omitted from the top-level `tools` list. Providers other than OpenAI
// Responses ignore this option.
type ResponsesAdditionalToolsOptions struct {
	ToolNames []string `json:"tool_names"`
}

// Options implements [fantasy.ProviderOptionsData].
func (*ResponsesAdditionalToolsOptions) Options() {}

// MarshalJSON implements custom JSON marshaling with type info.
func (o ResponsesAdditionalToolsOptions) MarshalJSON() ([]byte, error) {
	type plain ResponsesAdditionalToolsOptions
	return fantasy.MarshalProviderType(TypeResponsesAdditionalToolsOptions, plain(o))
}

// UnmarshalJSON implements custom JSON unmarshaling with type info.
func (o *ResponsesAdditionalToolsOptions) UnmarshalJSON(data []byte) error {
	type plain ResponsesAdditionalToolsOptions
	var p plain
	if err := fantasy.UnmarshalProviderType(data, &p); err != nil {
		return err
	}
	*o = ResponsesAdditionalToolsOptions(p)
	return nil
}

// NewResponsesAdditionalToolsOptions returns provider options for a tool
// message that declare the named tools inline in an OpenAI Responses request.
func NewResponsesAdditionalToolsOptions(toolNames ...string) fantasy.ProviderOptions {
	return fantasy.ProviderOptions{Name: &ResponsesAdditionalToolsOptions{ToolNames: toolNames}}
}

func responsesAdditionalToolNames(options fantasy.ProviderOptions) []string {
	opts, _ := options[Name].(*ResponsesAdditionalToolsOptions)
	if opts == nil {
		return nil
	}
	return opts.ToolNames
}

// splitInlineResponsesTools resolves inline additional_tools declarations from
// tool messages against tools, returning the remaining top-level tools and the
// inline tool batches keyed by prompt message index.
func splitInlineResponsesTools(
	prompt fantasy.Prompt,
	tools []fantasy.Tool,
	options *ResponsesProviderOptions,
) (topLevel []fantasy.Tool, inlineByMsg map[int][]responses.ToolUnionParam) {
	fnByName := make(map[string]fantasy.FunctionTool)
	for _, tool := range tools {
		if ft, ok := tool.(fantasy.FunctionTool); ok {
			fnByName[ft.Name] = ft
		}
	}
	if len(fnByName) == 0 {
		return tools, nil
	}
	strictJSONSchema := options != nil && options.StrictJSONSchema != nil && *options.StrictJSONSchema

	// Collect inline declarations in prompt order; each tool is declared once.
	declared := make(map[string]bool)
	for i, msg := range prompt {
		if msg.Role != fantasy.MessageRoleTool {
			continue
		}
		var batch []responses.ToolUnionParam
		for _, name := range responsesAdditionalToolNames(msg.ProviderOptions) {
			ft, ok := fnByName[name]
			if !ok || declared[name] {
				continue
			}
			declared[name] = true
			batch = append(batch, functionToolToResponsesParam(ft, strictJSONSchema))
		}
		if len(batch) > 0 {
			if inlineByMsg == nil {
				inlineByMsg = make(map[int][]responses.ToolUnionParam)
			}
			inlineByMsg[i] = batch
		}
	}
	if len(declared) == 0 {
		return tools, nil
	}

	topLevel = make([]fantasy.Tool, 0, len(tools)-len(declared))
	for _, tool := range tools {
		if ft, ok := tool.(fantasy.FunctionTool); ok && declared[ft.Name] {
			continue
		}
		topLevel = append(topLevel, tool)
	}
	return topLevel, inlineByMsg
}

func functionToolToResponsesParam(ft fantasy.FunctionTool, strictJSONSchema bool) responses.ToolUnionParam {
	return responses.ToolUnionParam{
		OfFunction: &responses.FunctionToolParam{
			Name:        ft.Name,
			Description: param.NewOpt(ft.Description),
			Parameters:  ft.InputSchema,
			Strict:      param.NewOpt(strictJSONSchema),
			Type:        "function",
		},
	}
}

// ResponsesSupportsAdditionalTools reports whether the OpenAI Responses model
// accepts `additional_tools` input items (GPT-5.4 and later, including GPT-6+).
func ResponsesSupportsAdditionalTools(modelID string) bool {
	m := strings.ToLower(strings.TrimSpace(modelID))
	return slices.ContainsFunc(additionalToolsModelPrefixes, func(prefix string) bool {
		rest, ok := strings.CutPrefix(m, prefix)
		return ok && (rest == "" || strings.ContainsRune("-._:", rune(rest[0])))
	})
}

var additionalToolsModelPrefixes = []string{
	"gpt-5.4",
	"gpt-5.5",
	"gpt-5.6",
	"gpt-6",
}
