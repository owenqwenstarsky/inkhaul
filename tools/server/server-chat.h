// Chat conversion functions for server (Responses API, Anthropic API, OAI streaming diffs)

#pragma once

#include "chat.h"
#include "server-common.h"
#include "server-http.h"

#include "json.h"

#include <list>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

// Server-side bridge that remembers generated assistant messages keyed by a SHA-256 chain
// over the stripped, key-order-canonicalized conversation prefix.
// Restores reasoning_content and original tool_calls JSON key ordering when a client strips them.
struct server_thinking_bridge {
    explicit server_thinking_bridge(size_t max_entries = 512) : max_entries(max_entries) {}

    // Restores matching assistant messages in-place (preserving incoming tool_calls[].id)
    // and returns the chained stripped-prefix hash of the full message list.
    std::string restore_messages(std::vector<common_chat_msg> & messages, size_t * out_restored = nullptr);

    // Records a generated assistant message under the stripped prefix hash of the request that produced it.
    void record_response(const std::string & input_prefix_hash, const common_chat_msg & msg);

    size_t size() const;

    static std::string canonicalize_tool_arguments(const std::string & args);
    static std::string hash_stripped_msg(const std::string & prev_hash, const common_chat_msg & msg);

private:
    struct entry {
        std::string     key;
        common_chat_msg msg;
    };

    size_t max_entries = 512;
    mutable std::mutex mtx;
    std::list<entry> lru;
    std::unordered_map<std::string, std::list<entry>::iterator> index;
};

// Convert OpenAI Responses API format to OpenAI Chat Completions API format
json server_chat_convert_responses_to_chatcmpl(const json & body);

// Convert OpenAI Responses API tools to OpenAI Chat Completions API tools, non-function tools are skipped
json server_chat_convert_responses_tools(const json & tools);

// Convert Anthropic Messages API format to OpenAI Chat Completions API format
json server_chat_convert_anthropic_to_oai(const json & body);

// convert OpenAI transcriptions API format to OpenAI Chat Completions API format
json convert_transcriptions_to_chatcmpl(
    const json & body,
    const std::map<std::string, uploaded_file> & in_files,
    std::vector<raw_buffer> & out_files);

// convert OpenAI speech API format to the /tts format
json convert_speech_to_tts(const json & body);

// prompt of the "asr" chat template, live ASR models (e.g. LFM3-Audio live ASR) transcribe with it
// empty if the model has no such template, throws on a template error
llama_tokens server_chat_get_asr_prompt(const llama_model * model);

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);
