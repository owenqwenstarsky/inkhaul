// SentencePiece (tokenizer model "llama") with a tiny vocab built in memory, no model file
// the vocab has the LLaMA and the Sarvam-30B layout: control tokens, 256 byte tokens, scored pieces

#include "llama.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define SP "\xe2\x96\x81" // U+2581, SentencePiece space

enum spm_token_type {
    SPM_NORMAL  = 1,
    SPM_UNKNOWN = 2,
    SPM_CONTROL = 3,
    SPM_BYTE    = 6,
};

struct spm_vocab {
    std::vector<std::string> text;
    std::vector<float>       score;
    std::vector<int32_t>     type;

    int32_t add(const std::string & t, float s, int32_t ty) {
        text.push_back(t);
        score.push_back(s);
        type.push_back(ty);
        return (int32_t) text.size() - 1;
    }

    int32_t id(const std::string & t) const {
        for (size_t i = 0; i < text.size(); ++i) {
            if (text[i] == t) {
                return (int32_t) i;
            }
        }
        return -1;
    }
};

static spm_vocab make_vocab() {
    spm_vocab v;
    v.add("<unk>", 0.0f, SPM_UNKNOWN);
    v.add("<s>",   0.0f, SPM_CONTROL);
    v.add("</s>",  0.0f, SPM_CONTROL);
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        snprintf(buf, sizeof(buf), "<0x%02X>", b);
        v.add(buf, 0.0f, SPM_BYTE);
    }
    v.add("<|end_of_turn|>", 0.0f, SPM_CONTROL);

    for (const char * c : { SP, "h", "e", "l", "o", "w", "r", "d", "\n" }) {
        v.add(c, -100.0f, SPM_NORMAL);
    }

    // a higher score merges first
    v.add("he",            -10.0f, SPM_NORMAL);
    v.add("ll",            -11.0f, SPM_NORMAL);
    v.add("hell",          -12.0f, SPM_NORMAL);
    v.add("hello",         -13.0f, SPM_NORMAL);
    v.add(SP "w",          -14.0f, SPM_NORMAL);
    v.add("or",            -15.0f, SPM_NORMAL);
    v.add(SP "wor",        -16.0f, SPM_NORMAL);
    v.add("ld",            -17.0f, SPM_NORMAL);
    v.add(SP "world",      -18.0f, SPM_NORMAL);
    v.add(SP "hello",      -19.0f, SPM_NORMAL);
    return v;
}

// sarvam: the Sarvam-30B keys (no space prefix, no BOS, special ids set in the file)
static llama_model * load_vocab(const spm_vocab & v, bool sarvam) {
    gguf_context * ctx = gguf_init_empty();

    const char * arch = "bailingmoe2";
    auto key = [&](const char * k) { return std::string(arch) + "." + k; };

    gguf_set_val_str(ctx, "general.architecture", arch);
    gguf_set_val_u32(ctx, key("context_length").c_str(),           256);
    gguf_set_val_u32(ctx, key("embedding_length").c_str(),         64);
    gguf_set_val_u32(ctx, key("feed_forward_length").c_str(),      128);
    gguf_set_val_u32(ctx, key("block_count").c_str(),              2);
    gguf_set_val_u32(ctx, key("attention.head_count").c_str(),     4);
    gguf_set_val_u32(ctx, key("attention.head_count_kv").c_str(),  1);
    gguf_set_val_f32(ctx, key("attention.layer_norm_rms_epsilon").c_str(), 1e-6f);
    gguf_set_val_u32(ctx, key("rope.dimension_count").c_str(),     16);
    gguf_set_val_u32(ctx, key("expert_count").c_str(),             4);
    gguf_set_val_u32(ctx, key("expert_used_count").c_str(),        2);
    gguf_set_val_u32(ctx, key("expert_shared_count").c_str(),      1);
    gguf_set_val_u32(ctx, key("expert_feed_forward_length").c_str(), 32);
    gguf_set_val_u32(ctx, key("expert_gating_func").c_str(),       2);

    std::vector<const char *> text;
    for (const auto & t : v.text) {
        text.push_back(t.c_str());
    }
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", text.data(), text.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.scores",     GGUF_TYPE_FLOAT32, v.score.data(), v.score.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32,   v.type.data(),  v.type.size());

    if (sarvam) {
        gguf_set_val_str (ctx, "tokenizer.ggml.pre",              "default");
        gguf_set_val_bool(ctx, "tokenizer.ggml.add_space_prefix", false);
        gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token",    false);
        gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token",    false);
        gguf_set_val_u32 (ctx, "tokenizer.ggml.bos_token_id",     1);
        gguf_set_val_u32 (ctx, "tokenizer.ggml.eos_token_id",     v.id("<|end_of_turn|>"));
        gguf_set_val_u32 (ctx, "tokenizer.ggml.unknown_token_id", 0);
    }

    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_init_from_user(ctx, nullptr, nullptr, mparams);
    gguf_free(ctx);
    return model;
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special, bool parse_special) {
    std::vector<llama_token> out(text.size() + 8);
    const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), out.data(), (int32_t) out.size(), add_special, parse_special);
    out.resize(n < 0 ? 0 : n);
    return out;
}

static std::string detokenize(const llama_vocab * vocab, const std::vector<llama_token> & tokens, bool remove_special, bool unparse_special) {
    std::string out(256, '\0');
    const int32_t n = llama_detokenize(vocab, tokens.data(), (int32_t) tokens.size(), out.data(), (int32_t) out.size(), remove_special, unparse_special);
    out.resize(n < 0 ? 0 : n);
    return out;
}

static int n_fail = 0;

static void check_tokens(const char * name, const std::vector<llama_token> & got, const std::vector<llama_token> & exp) {
    if (got == exp) {
        printf("  %s: OK\n", name);
        return;
    }
    printf("  %s: FAIL\n    got:", name);
    for (auto t : got) {
        printf(" %d", t);
    }
    printf("\n    exp:");
    for (auto t : exp) {
        printf(" %d", t);
    }
    printf("\n");
    n_fail++;
}

static void check_text(const char * name, const std::string & got, const std::string & exp) {
    if (got == exp) {
        printf("  %s: OK\n", name);
        return;
    }
    printf("  %s: FAIL\n    got: '%s'\n    exp: '%s'\n", name, got.c_str(), exp.c_str());
    n_fail++;
}

static void check(const char * name, bool ok) {
    printf("  %s: %s\n", name, ok ? "OK" : "FAIL");
    n_fail += ok ? 0 : 1;
}

int main() {
    llama_backend_init();

    const spm_vocab v = make_vocab();

    const llama_token t_bos    = v.id("<s>");
    const llama_token t_eot    = v.id("<|end_of_turn|>");
    const llama_token t_nl     = v.id("\n");
    const llama_token t_byte_n = v.id("<0x0A>");
    const llama_token t_space  = v.id(SP);
    const llama_token t_hello  = v.id("hello");
    const llama_token t_shello = v.id(SP "hello");
    const llama_token t_sworld = v.id(SP "world");

    printf("LLaMA defaults:\n");
    {
        llama_model * model = load_vocab(v, false);
        check("load", model != nullptr);
        if (model == nullptr) {
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);

        check("type SPM", llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM);
        check("default BOS", llama_vocab_bos(vocab) == t_bos && llama_vocab_get_add_bos(vocab));
        check("newline is the byte token", llama_vocab_nl(vocab) == t_byte_n);

        // the space prefix makes "hello" the "_hello" piece
        check_tokens("tokenize with BOS", tokenize(vocab, "hello world", true, false), { t_bos, t_shello, t_sworld });

        const std::vector<llama_token> plain = tokenize(vocab, "hello world", false, false);
        check_tokens("tokenize without BOS", plain, { t_shello, t_sworld });
        check_text("detokenize removes the space prefix", detokenize(vocab, plain, false, false), "hello world");

        // the UTF-8 bytes of U+00FC are not in the vocab: byte fallback
        const std::vector<llama_token> bytes = tokenize(vocab, "\xc3\xbc", false, false);
        check_tokens("byte fallback", bytes, { t_space, v.id("<0xC3>"), v.id("<0xBC>") });
        check_text("byte fallback round trip", detokenize(vocab, bytes, false, false), "\xc3\xbc");

        check_tokens("empty text", tokenize(vocab, "", false, false), {});

        llama_model_free(model);
    }

    printf("Sarvam-30B keys:\n");
    {
        llama_model * model = load_vocab(v, true);
        check("load", model != nullptr);
        if (model == nullptr) {
            return 1;
        }
        const llama_vocab * vocab = llama_model_get_vocab(model);

        check("no BOS added", !llama_vocab_get_add_bos(vocab));
        check("EOS from the file", llama_vocab_eos(vocab) == t_eot && llama_vocab_is_eog(vocab, t_eot));

        // no space prefix, "\n" is a normal piece, the control token is parsed
        const std::string text = "hello world\n<|end_of_turn|>";
        const std::vector<llama_token> toks = tokenize(vocab, text, true, true);
        check_tokens("tokenize", toks, { t_hello, t_sworld, t_nl, t_eot });
        check_text("detokenize", detokenize(vocab, toks, false, true), text);
        check_text("detokenize hides control tokens", detokenize(vocab, toks, false, false), "hello world\n");

        // a control token in the middle: the text after it gets no space prefix
        check_tokens("text after a control token", tokenize(vocab, "<|end_of_turn|>hello", false, true), { t_eot, t_hello });

        llama_model_free(model);
    }

    llama_backend_free();

    printf("%s\n", n_fail == 0 ? "OK" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
