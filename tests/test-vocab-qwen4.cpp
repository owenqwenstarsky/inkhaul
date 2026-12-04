// the "qwen4" pre-tokenizer is the Qwen 3.5 regex with ignore_merges (tiktoken looks up the whole pre-token first)
// a tiny BPE vocab has the word "abcd" as a token that its merges cannot reach, so the two names give different splits

#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

// byte-level BPE: U+0120 is the space byte, U+010A the newline byte
static const std::vector<std::string> TOKENS = { "a", "b", "c", "d", "\xC4\xA0", "\xC4\x8A", "ab", "cd", "abcd" };
static const std::vector<std::string> MERGES = { "a b", "c d" };

static std::string write_vocab(const char * pre) {
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", pre);

    std::vector<const char *> toks;
    for (const auto & t : TOKENS) {
        toks.push_back(t.c_str());
    }
    std::vector<const char *> merges;
    for (const auto & m : MERGES) {
        merges.push_back(m.c_str());
    }
    std::vector<int32_t> types(TOKENS.size(), 1);
    gguf_set_arr_str (ctx, "tokenizer.ggml.tokens", toks.data(), toks.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str (ctx, "tokenizer.ggml.merges", merges.data(), merges.size());

    const std::string path = (std::filesystem::temp_directory_path() /
            ("test-vocab-qwen4-" + std::string(pre) + "-" + std::to_string(std::random_device{}()) + ".gguf")).string();
    const bool ok = gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    if (!ok) {
        fprintf(stderr, "failed to write %s\n", path.c_str());
        return "";
    }
    return path;
}

static llama_model * load_vocab(const std::string & path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    return llama_model_load_from_file(path.c_str(), mparams);
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    std::vector<llama_token> out(text.size() + 4);
    const int n = llama_tokenize(vocab, text.c_str(), text.size(), out.data(), out.size(), false, false);
    out.resize(n < 0 ? 0 : n);
    return out;
}

static std::string dump(const std::vector<llama_token> & toks) {
    std::string s;
    for (llama_token t : toks) {
        s += (s.empty() ? "" : " ") + std::to_string(t);
    }
    return "[" + s + "]";
}

static int check(const char * pre, const std::string & text, const std::vector<llama_token> & expected) {
    const std::string path = write_vocab(pre);
    if (path.empty()) {
        return 1;
    }
    llama_model * model = load_vocab(path);
    std::filesystem::remove(path);
    if (!model) {
        fprintf(stderr, "FAIL: %s: the vocab did not load\n", pre);
        return 1;
    }
    const auto got = tokenize(llama_model_get_vocab(model), text);
    llama_model_free(model);
    if (got != expected) {
        fprintf(stderr, "FAIL: %s: '%s' gave %s, expected %s\n", pre, text.c_str(), dump(got).c_str(), dump(expected).c_str());
        return 1;
    }
    printf("ok: %s: '%s' -> %s\n", pre, text.c_str(), dump(got).c_str());
    return 0;
}

int main() {
    llama_backend_init();

    const llama_token AB = 6, CD = 7, ABCD = 8, SPACE = 4;

    int n_fail = 0;
    // the whole pre-token is a token: qwen4 takes it, qwen35 follows the merges
    n_fail += check("qwen4",  "abcd", { ABCD });
    n_fail += check("qwen35", "abcd", { AB, CD });
    // " abcd" is not a token, so both fall back to the merges
    n_fail += check("qwen4",  " abcd", { SPACE, AB, CD });
    n_fail += check("qwen35", " abcd", { SPACE, AB, CD });

    {
        const std::string path = write_vocab("qwen5-unknown");
        llama_model * model = path.empty() ? nullptr : load_vocab(path);
        std::filesystem::remove(path);
        if (model) {
            fprintf(stderr, "FAIL: an unknown pre-tokenizer loaded\n");
            llama_model_free(model);
            n_fail++;
        } else {
            printf("ok: an unknown pre-tokenizer is rejected\n");
        }
    }

    llama_backend_free();

    if (n_fail) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
