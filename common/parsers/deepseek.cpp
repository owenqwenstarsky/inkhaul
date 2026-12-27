#include "parsers.h"

bool is_deepseek_v4_1_template(const std::string & src) {
    // the space in the tag names came with V4.1
    return src.find("<｜DSML｜ calls>") != std::string::npos;
}

// DeepSeek V4.1:
//   <｜Assistant｜><think>reasoning</think>content
//
//   <｜DSML｜ calls>
//   <｜DSML｜ invoke name="NAME">
//   <｜DSML｜ parameter name="KEY" string="true|false">VALUE</｜DSML｜ parameter>
//   </｜DSML｜ invoke>
//   </｜DSML｜ calls>
// With thinking off, and for past turns without reasoning, the turn starts with a bare </think>.
common_chat_params common_chat_params_init_deepseek_v4_1(const common_chat_template &          tmpl,
                                                         const autoparser::generation_params & inputs) {
    common_chat_params data;

    const std::string DSML        = "｜DSML｜";
    const std::string GEN_PREFIX  = "<｜Assistant｜>";
    const std::string THINK_START = "<think>";
    const std::string THINK_END   = "</think>";

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    // The template writes the schema of a response format at the end of the system message
    std::optional<json> messages;
    if (has_response_format) {
        messages = json::array();
        if (inputs.messages.empty() || inputs.messages.front().at("role") != "system") {
            messages->push_back(json{ { "role", "system" }, { "content", "" } });
        }
        for (const auto & message : inputs.messages) {
            messages->push_back(message);
        }
        messages->front()["response_format"] = inputs.json_schema;
    }

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, messages);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, messages);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    // a tool call can start before the think block is closed
    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = { THINK_END, "<" + DSML + " calls>" };
    data.preserved_tokens   = { DSML, THINK_START, THINK_END };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, GEN_PREFIX                },
        { COMMON_CHAT_ROLE_TOOL,      "<｜User｜><tool_result" }, // tool results are part of a user turn
        { COMMON_CHAT_ROLE_USER,      "<｜User｜>"             },
        { COMMON_CHAT_ROLE_SYSTEM,    "<｜System｜>"           },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        // the template writes only </think> when the turn has no reasoning
        data.generation_prompt = GEN_PREFIX;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            if (!msg.reasoning_content.empty()) {
                data.generation_prompt += THINK_START + msg.reasoning_content;
            }
            data.generation_prompt += THINK_END + msg.render_content();
        } else {
            data.generation_prompt += THINK_START + msg.reasoning_content;
        }

        data.prompt.append(data.generation_prompt);
    }

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        // there is no generation prompt after an assistant message
        auto generation_prompt = data.generation_prompt.empty() ? p.eps() : p.literal(GEN_PREFIX);

        auto open  = [&](const std::string & tag) { return p.literal("<")  + p.token(DSML) + p.literal(" " + tag); };
        auto close = [&](const std::string & tag) { return p.literal("</") + p.token(DSML) + p.literal(" " + tag + ">"); };

        auto calls_start = open("calls>");
        auto calls_sep   = (p.literal("\n\n") + calls_start) | calls_start;

        auto think_body  = p.until(p.token(THINK_END) | calls_sep);
        auto think_close = p.token(THINK_END) | p.peek(calls_sep);

        auto no_reasoning = p.optional(p.token(THINK_END));
        auto reasoning    = no_reasoning;
        if (extract_reasoning) {
            reasoning = p.optional((p.token(THINK_START) + p.reasoning(think_body) + think_close) | p.token(THINK_END));
        }

        // Response format parser
        if (has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            if (!extract_reasoning) {
                reasoning = p.optional((p.token(THINK_START) + think_body + think_close) | p.token(THINK_END));
            }
            return generation_prompt + (reasoning << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Tool call parser
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_args;
                std::vector<common_peg_parser> optional_args;

                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

                    // string="true" is raw text and string="false" is JSON
                    auto arg = [&](bool is_string) {
                        auto arg_open = p.tool_arg_open(open("parameter name=\"") + p.tool_arg_name(p.literal(param.name)) +
                                                        p.literal(is_string ? "\" string=\"true\">" : "\" string=\"false\">"));
                        auto arg_close = p.tool_arg_close(close("parameter"));
                        if (is_string) {
                            return p.tool_arg(arg_open + p.tool_arg_string_value(p.until(close("parameter"))) + arg_close);
                        }
                        return p.tool_arg(arg_open + p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close);
                    };

                    auto types     = param.schema->value_types();
                    auto arg_value = p.eps();
                    if (!types.has(common_chat_schema::TYPE_STRING)) {
                        arg_value = arg(false);
                    } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = arg(true);
                    } else {
                        arg_value = arg(true) | arg(false);
                    }

                    (param.required ? required_args : optional_args).push_back(p.rule(rule_name, p.space() + arg_value));
                });

                // the model does not always follow the order of the schema
                auto args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
                if (!optional_args.empty()) {
                    args = args + p.zero_or_more(p.choice(optional_args));
                }

                auto tool_open  = p.tool_open(open("invoke name=\"") + p.tool_name(p.literal(name)) + p.literal("\">"));
                auto tool_close = p.tool_close(p.space() + close("invoke"));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(tool_open + p.tool_args(args) + tool_close));
            });

            auto tool_call  = p.rule("tool-call", p.space() + tool_choice);
            auto tool_rest  = tool_call + (inputs.parallel_tool_calls ? p.zero_or_more(tool_call) : p.eps()) + p.space() + close("calls");
            auto tool_calls = p.trigger_rule("tool-calls", calls_start, tool_rest);
            auto min_calls  = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;

            return generation_prompt + reasoning + p.content(p.until(calls_sep)) + p.space() + p.repeat(tool_calls, min_calls, 1);
        }

        // Content only parser
        return generation_prompt + reasoning + p.content(p.rest());
    });

    if (include_grammar) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);
        });
    }

    return data;
}
