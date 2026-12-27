#include "arg.h"
#include "common.h"
#include "fit.h"
#include "log.h"
#include "speculative.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"
#include "../src/llama-impl.h"
#include "ggml-rpc.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <regex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

static bool arch_matches(const std::string & filter, llm_arch arch) {
    if (filter.empty()) {
        return true;
    }
    return std::regex_search(llama_arch_name(arch), std::regex(filter));
}

// normalized mean squared error = mse(a, b) / mse(a, 0)
static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    double mse_a_b = 0.0;
    double mse_a_0 = 0.0;

    for (size_t i = 0; i < a.size(); i++) {
        float a_i = a[i];
        float b_i = b[i];

        mse_a_b += (a_i - b_i) * (a_i - b_i);
        mse_a_0 += a_i * a_i;
    }

    return mse_a_b / mse_a_0;
}

// the largest NMSE of the rows of n values (the logits of one token), so that an error in a few tokens is not averaged away
static double nmse_max_row(const std::vector<float> & a, const std::vector<float> & b, size_t n) {
    GGML_ASSERT(a.size() == b.size() && n > 0 && a.size() % n == 0);
    double res = 0.0;
    for (size_t i0 = 0; i0 < a.size(); i0 += n) {
        res = std::max(res, nmse(std::vector<float>(a.begin() + i0, a.begin() + i0 + n), std::vector<float>(b.begin() + i0, b.begin() + i0 + n)));
    }
    return res;
}

struct tensor_data_params {
    size_t seed;
    float  stdev;
};

// fills the values of one tensor, the name carries whatever the property needs
typedef void (*tensor_filler)(std::vector<float> & dst, const char * name, const tensor_data_params & params);

// a pool of normal draws, generated once and reused for every model
static std::vector<float> g_normal_pool;
static const size_t NORMAL_POOL_SIZE = 16 * 1024 * 1024;

// fill the pool once; each tensor copies a slice of it
static void init_normal_pool(const size_t seed, const float stdev) {
    g_normal_pool.resize(NORMAL_POOL_SIZE);
    std::mt19937 gen(seed);
    std::normal_distribution<float> dist(0.0f, stdev);
    for (float & v : g_normal_pool) {
        v = dist(gen);
    }
}

// a normal draw keyed on a name, so that tensors which share a draw ask for the same key
static void fill_normal(std::vector<float> & dst, const char * key, const tensor_data_params &) {
    const size_t n = dst.size();
    const size_t pool_size = g_normal_pool.size();
    const size_t start = std::hash<std::string>{}(key) % pool_size;

    // copy a cyclic slice of the pool, so a tensor larger than the pool still fills
    size_t i = 0;
    size_t pos = start;
    while (i < n) {
        const size_t chunk = std::min(pool_size - pos, n - i);
        std::memcpy(dst.data() + i, g_normal_pool.data() + pos, chunk * sizeof(float));
        i += chunk;
        pos = 0;
    }
}

// Mamba A must be negative (state decay)
static void fill_ssm_a(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = -fabsf(v);
    }
}

// RoPE factors divide the frequencies, a value close to 0 gives angles too large for F32 sin/cos to stay accurate
static void fill_rope_factors(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = 1.0f + fabsf(v);
    }
}

// FFN act scales divide the activation, a value close to 0 overflows the F16 staging of the Metal mul-mat kernel
static void fill_ffn_act(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    fill_normal(dst, name, params);
    for (float & v : dst) {
        v = copysignf(1.0f + fabsf(v), v);
    }
}

// a norm preserving residual gate holds alpha^2 + beta^2 == 1, and the conversion resolves both from one raw weight
// the alpha and the beta of a block share that weight, so the key drops the suffix and keeps the block
static void fill_resid_gate(std::vector<float> & dst, const char * name, const tensor_data_params & params) {
    const char * suffix = strstr(name, "_resid_");
    const bool is_beta = strstr(suffix, "_resid_beta") != nullptr;
    fill_normal(dst, std::string(name, suffix - name).c_str(), params);
    for (float & v : dst) {
        const float beta = 1.0f / (1.0f + expf(-v));
        v = is_beta ? beta : sqrtf(1.0f - beta*beta);
    }
}

// a random router bias can tie within the noise between the backends, a ramp keeps the top-k selection the same
static void fill_exp_probs_b(std::vector<float> & dst, const char *, const tensor_data_params &) {
    for (size_t i = 0; i < dst.size(); i++) {
        dst[i] = 2.0f*i;
    }
}

// a tensor whose values hold a property of their own, matched on a substring of its name, first match wins
static const struct { const char * match; tensor_filler fill; } TENSOR_FILLERS[] = {
    { "ssm_a",        fill_ssm_a        },
    { "_resid_",      fill_resid_gate   },
    { "exp_probs_b",  fill_exp_probs_b  },
    { "ffn.act",      fill_ffn_act      },
    { "rope_freqs",   fill_rope_factors },
    { "rope_factors", fill_rope_factors },
};

// scales the up experts, so that the inputs of the down projection exceed the range the amax scaling leaves alone, see test_longhaul_flint
static float g_up_exps_scale = 1.0f;

static void set_tensor_data(struct ggml_tensor * tensor, void * userdata) {
    const tensor_data_params & params = *(const tensor_data_params *) userdata;

    tensor_filler fill = fill_normal;
    for (const auto & filler : TENSOR_FILLERS) {
        if (strstr(tensor->name, filler.match) != nullptr) {
            fill = filler.fill;
            break;
        }
    }

    std::vector<float> tmp(ggml_nelements(tensor));
    fill(tmp, tensor->name, params);
    if (g_up_exps_scale != 1.0f && strstr(tensor->name, "ffn_up_exps") != nullptr) {
        for (float & v : tmp) {
            v *= g_up_exps_scale;
        }
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(tensor, tmp.data(), 0, ggml_nbytes(tensor));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> tmp16(tmp.size());
        for (size_t i = 0; i < tmp.size(); i++) {
            tmp16[i] = ggml_fp32_to_fp16(tmp[i]);
        }
        ggml_backend_tensor_set(tensor, tmp16.data(), 0, ggml_nbytes(tensor));
    } else if (ggml_is_quantized(tensor->type)) {
        std::vector<uint8_t> tmpq(ggml_nbytes(tensor));
        ggml_quantize_chunk(tensor->type, tmp.data(), tmpq.data(), 0, ggml_nrows(tensor), tensor->ne[0], nullptr);
        ggml_backend_tensor_set(tensor, tmpq.data(), 0, ggml_nbytes(tensor));
    } else {
        GGML_ABORT("fatal error");
    }
}

static void usage(char ** argv) {
    LOG("Usage: %s [options]\n\n", argv[0]);
    LOG("Options:\n");
    LOG("  -a, --arch <arch|regex>  Run only matching LLM architectures (default: all supported)\n");
    LOG("  -s, --seed <seed>        Set the random seed for tensor initialization and token generation\n");
    LOG("  -d, --stdev <stdev>      Set the standard deviation of the tensor initialization distribution (default: 0.1f)\n");
    LOG("  -o, --out <dir>          Save generated test models to <dir> instead of running backend tests\n");
    LOG("  -v <N>                   Set log verbosity level\n");
    LOG("  -b, --backend <backend>  Run only on the given backend device\n");
    LOG("  --kv-shift               Check K-shift against a decode at the shifted positions (CPU only)\n");
    LOG("  --rpc                    Check LongHaul, -sm tensor and --kv-remote over RPC servers on threads of this process (127.0.0.1)\n");
    LOG("  -h, --help               Show this help message\n\n");
    LOG("Examples:\n");
    LOG("  %s\n", argv[0]);
    LOG("  %s -a qwen35moe\n", argv[0]);
    LOG("  %s -a deepseek4 -o tests/test-models/\n", argv[0]);
    LOG("  %s -a cohere2moe -v 5\n", argv[0]);
}

static std::vector<llama_token> get_tokens(const uint32_t n_tokens, const uint32_t n_vocab, const size_t seed){
    std::mt19937 gen(seed);
    std::uniform_int_distribution<> dis(0, n_vocab - 1);
    std::vector<llama_token> ret;
    ret.reserve(n_tokens);
    for (uint32_t i = 0; i < n_tokens; i++) {
        ret.push_back(dis(gen));
    }
    return ret;
}

// writes arch-resolved GGUF keys into the fixture context, the test-side equivalent of llama_model_saver
struct kv_writer {
    struct gguf_context * gguf_ctx;
    const llm_arch        arch;

    kv_writer(enum llm_arch arch, struct gguf_context * gguf_ctx) : gguf_ctx(gguf_ctx), arch(arch) {}

    void add_kv(enum llm_kv key, uint32_t     value) { gguf_set_val_u32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, int32_t      value) { gguf_set_val_i32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, uint64_t     value) { gguf_set_val_u64 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, float        value) { gguf_set_val_f32 (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, bool         value) { gguf_set_val_bool(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }
    void add_kv(enum llm_kv key, const char * value) { gguf_set_val_str (gguf_ctx, llama_arch_kv_name(arch, key).c_str(), value); }

    template <typename T>
    void add_kv(enum llm_kv key, const std::vector<T> & value) {
        if (value.empty()) {
            return;
        }
        if (std::is_same<T, uint32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, value.data(), value.size());
        } else if (std::is_same<T, int32_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_INT32, value.data(), value.size());
        } else if (std::is_same<T, uint64_t>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, value.data(), value.size());
        } else if (std::is_same<T, float>::value) {
            gguf_set_arr_data(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_FLOAT32, value.data(), value.size());
        } else {
            GGML_ABORT("fatal error");
        }
    }

    void add_kv(enum llm_kv key, const std::vector<std::string> & value) {
        std::vector<const char *> tmp(value.size());
        for (size_t i = 0; i < value.size(); ++i) {
            tmp[i] = value[i].c_str();
        }
        gguf_set_arr_str(gguf_ctx, llama_arch_kv_name(arch, key).c_str(), tmp.data(), tmp.size());
    }
};

// n_ff_min: a larger FFN, so that -sm tensor gives each of two devices some rows (it splits in steps of 128)
static gguf_context_ptr get_gguf_ctx(const llm_arch arch, const bool moe, const uint32_t n_layer_min = 0, const uint32_t n_ff_min = 0) {
    gguf_context_ptr ret(gguf_init_empty());
    kv_writer ms(arch, ret.get());
    const uint32_t n_ctx = 256;

    uint32_t n_vocab = 128;
    uint32_t n_embd  = 256;
    uint32_t n_head  = 2;
    uint32_t n_ff    = 384;
    uint32_t n_layer = 2;
    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        n_embd  = 128;
        n_head  = 4;
        n_ff    = 24;
        n_layer = 3;
    } else if (arch == LLM_ARCH_BAILINGMOE2) {
        n_layer = 3; // the dense lead layer, then MoE layers
    } else if (arch == LLM_ARCH_BAILINGMOE3) {
        n_embd  = 128;
        n_ff    = 192;
        n_layer = 3; // the dense lead layer, then MoE layers
    } else if (arch == LLM_ARCH_KOLIBRI1) {
        n_head  = 8;
        n_ff    = 192;
        n_layer = 8; // see the layer layout below
    } else if (arch == LLM_ARCH_FLINT) {
        n_head  = 4;
        n_ff    = 192;
        n_layer = 4; // the dense lead layer, then MoE layers
    } else if (arch == LLM_ARCH_GLM5_NEXT) {
        // several heads, so that the MLA flash attention has GQA > 1
        n_embd  = 128;
        n_head  = 16;
        n_ff    = 192;
        n_layer = 4; // see the layer layout below
    } else if (arch == LLM_ARCH_HY_V4_FLASH) {
        n_embd  = 128;
        n_head  = 1;
        n_ff    = 192;
        n_layer = 4; // dense + MoE across both sparse and sliding attention layers
    } else if (arch == LLM_ARCH_DEEPSEEK41) {
        // window only, Engram, ratio 2 and ratio 1 sources, top-k reuse and an index layer that uses the candidates
        // head size 64, as the GPU flash attention kernels need
        n_embd  = 512;
        n_head  = 8;
        n_ff    = 1024;
        n_layer = 6;
    }

    uint32_t n_head_kv = n_head;
    if (arch == LLM_ARCH_KOLIBRI1) {
        n_head_kv = 2; // 4 routing heads in the first KV head
    } else if (arch == LLM_ARCH_FLINT) {
        n_head_kv = 2;
    }
    if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_DEEPSEEK41) {
        n_head_kv = 1; // GQA, as Ling 2.0; deepseek41 has one KV head
    }
    n_layer = std::max(n_layer, n_layer_min);
    n_ff    = std::max(n_ff, n_ff_min);
    const uint32_t n_embd_head = n_embd / n_head;

    ms.add_kv(LLM_KV_GENERAL_ARCHITECTURE,      llama_arch_name(arch));
    ms.add_kv(LLM_KV_VOCAB_SIZE,                n_vocab);
    ms.add_kv(LLM_KV_CONTEXT_LENGTH,            n_ctx);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH,          n_embd);
    ms.add_kv(LLM_KV_FEATURES_LENGTH,           n_embd);
    ms.add_kv(LLM_KV_BLOCK_COUNT,               n_layer);
    ms.add_kv(LLM_KV_LEADING_DENSE_BLOCK_COUNT, uint32_t(1));


    ms.add_kv(LLM_KV_FEED_FORWARD_LENGTH, n_ff);

    ms.add_kv(LLM_KV_USE_PARALLEL_RESIDUAL,   false);
    ms.add_kv(LLM_KV_LOGIT_SCALE,             1.0f);
    ms.add_kv(LLM_KV_TIME_MIX_EXTRA_DIM,      uint32_t(64));
    ms.add_kv(LLM_KV_TIME_DECAY_EXTRA_DIM,    uint32_t(128));
    ms.add_kv(LLM_KV_FULL_ATTENTION_INTERVAL, uint32_t(2));

    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT, n_head);
    ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, n_head_kv);

    ms.add_kv(LLM_KV_ATTENTION_MAX_ALIBI_BIAS, 8.0f);

    ms.add_kv(LLM_KV_ATTENTION_CLAMP_KQV,              1.0f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,      1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_EPS,          1e-5f);
    ms.add_kv(LLM_KV_ATTENTION_GROUPNORM_GROUPS,       uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,            uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_KV_LORA_RANK,           uint32_t(512));
    ms.add_kv(LLM_KV_ATTENTION_RELATIVE_BUCKETS_COUNT, uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW,         n_ctx/8);

    ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, uint32_t(2));



    // MSA requires one indexer head per GQA (KV) head, unlike the DSA archs where the
    // indexer head count is independent of the main attention head count.

    if (arch == LLM_ARCH_QWEN4EXP) {
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,    uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, uint32_t(8));
        // without this the QSA layers fall back to dense and go uncovered
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS, std::vector<uint32_t>(n_layer, 4));

        // has_cell_ext() needs ple_n_heads here: the indexer cache serializes no ext without it
        const uint32_t ple_ngram_size      = 3;
        const uint32_t ple_heads_per_ngram = 2;
        const uint32_t ple_n_heads         = (ple_ngram_size - 1)*ple_heads_per_ngram;
        GGML_ASSERT(n_embd % ple_n_heads == 0);
        const uint32_t ple_head_dim = n_embd/ple_n_heads;

        std::vector<uint64_t> ple_head_offsets(ple_n_heads);
        std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
        for (uint32_t h = 0; h < ple_n_heads; h++) {
            ple_head_offsets[h] = uint64_t(h)*n_vocab;
        }

        // the PLE history lives in the recurrent cache, so it must sit on a linear attention layer
        ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({ 0 }));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             ple_ngram_size);
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        ple_heads_per_ngram);
        ms.add_kv(LLM_KV_PLE_CONV_KERNEL,            uint32_t(4));
        ms.add_kv(LLM_KV_PLE_EOS_TOKEN_ID,           uint32_t(0));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, ple_head_dim);
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({ 1, 3, 5 }));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           ple_head_offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       ple_head_vocab_sizes);
    }

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,   uint32_t(64));
    // qwen4exp ropes indexer keys with the main rotary width, so its head can't be < n_rot
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,   arch == LLM_ARCH_QWEN4EXP ? n_embd_head : uint32_t(128));

    // note: using a realistic top-k here makes the results unstable and hard to match between CPU and GPU
    //       a large value makes things deterministic since all data is selected by the indexer
    //ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(8));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,        uint32_t(131072));

    ms.add_kv(LLM_KV_ATTENTION_INDEXER_BLOCK_SIZE,   uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL,        uint32_t(4));
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, true);
    ms.add_kv(LLM_KV_ATTENTION_INDEXER_LOCAL_BLOCKS, uint32_t(1));
    // mrope sections count rope pairs; Ling 3.0 VL files carry [t, h, w] sections
    // summing to n_rot / 2 (n_rot is 64 in this fixture)
    ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS, std::vector<uint32_t>({n_embd_head/4, n_embd_head/4, n_embd_head/4, n_embd_head/4}));










    if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
        const bool loop = arch == LLM_ARCH_INKLING2_LOOP;
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_LENGTH,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_EXTENT,   uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_QK_CLIP,           0.25f);
        ms.add_kv(LLM_KV_ATTENTION_RELATIVE_CLIP,     0.1f);
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_FLOOR,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_LOG_SCALE_ALPHA,   0.1f);
        ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(2));
        if (loop) {
            // prelude 0, core 1, coda 2; the loader adds slot 3 for the second pass over the core
            ms.add_kv(LLM_KV_LOOP_START,     uint32_t(1));
            ms.add_kv(LLM_KV_LOOP_END,       uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_COUNT,     uint32_t(2));
            ms.add_kv(LLM_KV_LOOP_GATE_RANK, uint32_t(8));
            ms.add_kv(LLM_KV_LOOP_VARYING,   false);
        }
        ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(4));
        ms.add_kv(LLM_KV_VOCAB_SIZE,                  n_vocab + 2);
        ms.add_kv(LLM_KV_VOCAB_SIZE_UNPADDED,         n_vocab);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        0.2f);
        ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 0.3f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,        8.0f);
        ms.add_kv(LLM_KV_FINAL_LOGIT_SOFTCAPPING,     30.0f);
        ms.add_kv(LLM_KV_EXPERT_COUNT,                uint32_t(4));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,           uint32_t(2));
        std::vector<bool> pattern(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            pattern[i] = i % 2 == 0;
        }
        std::vector<uint8_t> values(pattern.begin(), pattern.end());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, values.data(), values.size());
    }

    if (arch == LLM_ARCH_BAILINGMOE2) {
        // partial rotary: Ling 2.0 ropes half of each head
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT, n_embd_head/2);
    }

    if (arch == LLM_ARCH_BAILINGMOE3) {
        // the trunk alternates KDA (no KV head) and MLA (one latent KV head) layers, then one NextN (MTP) layer
        const uint32_t n_block = n_layer + 1;
        std::vector<uint32_t> n_head_kv_per_layer;
        std::vector<float>    clamp_exp;
        std::vector<float>    clamp_shexp;
        for (uint32_t il = 0; il < n_block; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 1 || il == n_layer ? 1 : 0);
            // small limits, so that the clamps bite on the activations of the random weights
            clamp_exp  .push_back(il % 2 == 1 ? 0.05f : 0.0f);
            clamp_shexp.push_back(il % 2 == 1 ? 0.07f : 0.0f);
        }
        ms.add_kv(LLM_KV_BLOCK_COUNT,                n_block);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,       uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,    n_head_kv_per_layer);
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,      uint32_t(0)); // Ling 3 has no q LoRA
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
        // VL files carry mrope sections, the text model ropes with NORM anyway
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,    std::vector<uint32_t>({8, 12, 12, 0}));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP,         clamp_shexp);
    }

    if (arch == LLM_ARCH_KOLIBRI1) {
        // Kolibri-1.1: S = sliding window, I = indexer, R = reindexer (uses the pool of the last indexer)
        // S S I S R R I S, layer 4 and 6 read the K/V of layer 2, extra layers are S
        const uint8_t  swa_8[8]     = { 1, 1, 0, 1, 0, 0, 0, 1 };
        const uint32_t kv_src_8[8]  = { 0, 1, 2, 3, 2, 5, 2, 7 };
        const uint8_t  indexer_8[8] = { 0, 0, 1, 0, 0, 0, 1, 0 };
        std::vector<uint8_t>  swa(n_layer, 1);
        std::vector<uint32_t> kv_src(n_layer);
        std::vector<uint8_t>  indexer(n_layer, 0);
        for (uint32_t il = 0; il < n_layer; il++) {
            kv_src[il] = il;
            if (il < 8) {
                swa[il]     = swa_8[il];
                kv_src[il]  = kv_src_8[il];
                indexer[il] = indexer_8[il];
            }
        }
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, swa.data(), swa.size());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TYPES).c_str(), GGUF_TYPE_BOOL, indexer.data(), indexer.size());
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_MAP, kv_src);
        // the Metal lightning indexer needs a head size of 128
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,   uint32_t(128));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH, uint32_t(128));
        // with 128 tokens no query has candidates (N_SINK + N_RECENT = 136), so CPU and GPU attend to the same keys
        // the pool of blocks starts above 4*8 = 32 cells
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TOP_K,                  uint32_t(16));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(8));
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, false);
    }

    if (arch == LLM_ARCH_FLINT) {
        // even layers: full attention without RoPE, odd layers: sliding window with RoPE, as bool arrays like the converter writes
        std::vector<uint8_t> odd(n_layer);
        for (uint32_t il = 0; il < n_layer; il++) {
            odd[il] = il % 2;
        }
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN).c_str(), GGUF_TYPE_BOOL, odd.data(), odd.size());
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_ROPE_PATTERN).c_str(), GGUF_TYPE_BOOL, odd.data(), odd.size());
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM, true);
    }
    if (arch == LLM_ARCH_GLM5_NEXT) {
        // K = KDA, D = DSA with its own indexer, d = DSA on the selection of the last D, then one NextN (MTP) layer
        // K D K d, extra layers repeat K D
        const uint32_t n_block = n_layer + 1;
        std::vector<uint32_t> n_head_kv_per_layer;
        std::vector<uint8_t>  indexer;
        std::vector<float>    clamp_exp;
        std::vector<float>    clamp_shexp;
        for (uint32_t il = 0; il < n_block; il++) {
            n_head_kv_per_layer.push_back(il % 2 == 1 || il == n_layer ? 1 : 0);
            if (il < n_layer) {
                indexer.push_back(il == 3 ? 0 : 1);
            }
            // small limits, so that the clamps bite on the activations of the random weights, layer 2 is not clamped
            clamp_exp  .push_back(il == 2 ? 0.0f : 0.05f);
            clamp_shexp.push_back(il == 2 ? 0.0f : 0.07f);
        }
        ms.add_kv(LLM_KV_BLOCK_COUNT,                n_block);
        ms.add_kv(LLM_KV_NEXTN_PREDICT_LAYERS,       uint32_t(1));
        // the KDA heads come from the uniform head count, the MLA cache holds one latent head
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,    n_head_kv_per_layer);
        // nope-only MLA: the cache row is the latent alone
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(512));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(0));
        ms.add_kv(LLM_KV_ATTENTION_LAYERNORM_EPS,    1e-6f);
        // the Metal lightning indexer needs a head size of 128
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(8));
        gguf_set_arr_data(ret.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TYPES).c_str(), GGUF_TYPE_BOOL, indexer.data(), indexer.size());
        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(20));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           clamp_exp);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_SHEXP,         clamp_shexp);
    }
    if (arch == LLM_ARCH_HY_V4_FLASH) {
        // the odd layers are sliding-window, with twice the heads
        // MLA-as-MQA: one latent KV head on every layer, whatever the query head count
        std::vector<uint32_t> n_head_per_layer;
        std::vector<uint32_t> swa;
        std::vector<uint32_t> indexer_types;
        for (uint32_t il = 0; il < n_layer; il++) {
            n_head_per_layer.push_back(il % 2 ? 2*n_head : n_head);
            swa.push_back(il % 2);
            // the indexer lives on the non-SWA layers, the even ones here
            indexer_types.push_back(il % 2 ? 0 : 1);
        }
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT,             n_head_per_layer);
        ms.add_kv(LLM_KV_ATTENTION_HEAD_COUNT_KV,          uint32_t(1));
        ms.add_kv(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, swa);
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_TYPES,          indexer_types);

        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       uint32_t(576));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     uint32_t(512));
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       uint32_t(64));
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH_MLA,   uint32_t(192));
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, uint32_t(128));
        // the published VL sections, so the text model runs the M-RoPE path
        ms.add_kv(LLM_KV_ROPE_DIMENSION_SECTIONS,    std::vector<uint32_t>({12, 10, 10, 0}));
        ms.add_kv(LLM_KV_ROPE_FREQ_BASE_SWA,         10000.0f);

        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,     uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,   1.0e-6f);
        ms.add_kv(LLM_KV_HYPER_CONNECTION_MAGNITUDE, 2.0f);
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,           10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,       1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,        true);

        // 2 indexer heads of 96: the indexer key must be longer than n_rot
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, uint32_t(2));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, uint32_t(96));

        // one Engram module on layer 1, the head offsets are the running sum of the bucket counts
        // the loader reads the bucket ranges as u64 arrays
        const std::vector<uint64_t> primes = {7, 11, 13, 17};
        std::vector<uint64_t> offsets;
        uint64_t base = 0;
        for (uint64_t p : primes) {
            offsets.push_back(base);
            base += p;
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({1}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(32));
        // n_modules * ngram_size multipliers, odd as the reference derives them
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({3, 5, 7}));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,        uint32_t(1));
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; i++) {
            token_map[i] = (int32_t) i;
        }
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,           token_map);
    }

    if (arch == LLM_ARCH_DEEPSEEK41) {
        ms.add_kv(LLM_KV_ATTENTION_KEY_LENGTH,       n_embd_head);
        ms.add_kv(LLM_KV_ATTENTION_VALUE_LENGTH,     n_embd_head);
        ms.add_kv(LLM_KV_ROPE_DIMENSION_COUNT,       n_embd_head/2);
        ms.add_kv(LLM_KV_ATTENTION_Q_LORA_RANK,      uint32_t(64));

        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT,      uint32_t(8));
        ms.add_kv(LLM_KV_ATTENTION_OUTPUT_LORA_RANK,        uint32_t(32));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_RATIOS,         std::vector<uint32_t>({0, 0, 2, 2, 1, 1}));
        ms.add_kv(LLM_KV_ATTENTION_COMPRESS_ROPE_FREQ_BASE, 160000.0f);
        ms.add_kv(LLM_KV_ATTENTION_KV_SOURCE_LAYERS,        std::vector<uint32_t>({2, 4}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_SOURCE_LAYERS,   std::vector<uint32_t>({2, 4, 5}));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, int32_t(4));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS, uint32_t(4096));
        ms.add_kv(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE,   uint32_t(4));

        ms.add_kv(LLM_KV_HYPER_CONNECTION_COUNT,               uint32_t(4));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_SINKHORN_ITERATIONS, uint32_t(2));
        ms.add_kv(LLM_KV_HYPER_CONNECTION_EPSILON,             1e-6f);
        ms.add_kv(LLM_KV_HASH_LAYER_COUNT,                     uint32_t(0));
        ms.add_kv(LLM_KV_SWIGLU_CLAMP_EXP,                     10.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,                 1.0f);
        ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,                  true);

        // 2 Engram modules of 4 columns each: n-gram size 3, 2 heads per n-gram
        const std::vector<uint64_t> primes = {101, 103, 107, 109, 113, 127, 131, 137};
        std::vector<uint64_t> offsets;
        uint64_t base = 0;
        for (uint64_t p : primes) {
            offsets.push_back(base);
            base += p;
        }
        ms.add_kv(LLM_KV_PLE_LAYERS,                 std::vector<uint32_t>({1, 3}));
        ms.add_kv(LLM_KV_PLE_NGRAM_SIZE,             uint32_t(3));
        ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        uint32_t(2));
        ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, uint32_t(64));
        ms.add_kv(LLM_KV_PLE_LAYER_MULTIPLIERS,      std::vector<uint64_t>({
                76632096046245, 4839876093313, 35959672319349, 67716810739261, 51510806800915, 30921347202721}));
        ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ms.add_kv(LLM_KV_ENGRAM_PAD_TOKEN_ID,        uint32_t(2));
        std::vector<int32_t> token_map(n_vocab);
        for (uint32_t i = 0; i < n_vocab; i++) {
            token_map[i] = (int32_t) (i % 61);
        }
        ms.add_kv(LLM_KV_ENGRAM_TOKEN_MAP,           token_map);
    }

    // dummy tokenizer: token ids are derived from fixed-size chunks and detokenized as hex ids
    {
        std::vector<std::string> tokenizer_list(n_vocab);
        std::vector<float>       tokenizer_scores(n_vocab, 0.0f);

        ms.add_kv(LLM_KV_TOKENIZER_MODEL,         "test");
        for (uint32_t i = 0; i < n_vocab; i++) {
            tokenizer_list[i] = "tok_" + std::to_string(i);
        }
        ms.add_kv(LLM_KV_TOKENIZER_LIST,   tokenizer_list);
        ms.add_kv(LLM_KV_TOKENIZER_SCORES, tokenizer_scores);
    }

    // ms.add_kv(LLM_KV_DENSE_2_FEAT_OUT,     n_embd);
    // ms.add_kv(LLM_KV_DENSE_3_FEAT_IN,      n_embd);

    if (moe) {
        ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, n_ff);
        // distinct from n_ff so a saver key-clobber surfaces on reload,
        // and 256 for qwen35moe so that -sm tensor gives each of two devices a slice of 128
        ms.add_kv(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, arch == LLM_ARCH_QWEN35MOE ? uint32_t(256) : n_ff / 2);
        // hy_v4_flash: a latent width distinct from n_ff_exp catches a transposed routed_down / routed_up
        ms.add_kv(LLM_KV_EXPERT_LATENT_LENGTH,       arch == LLM_ARCH_HY_V4_FLASH ? uint32_t(64) : n_ff);
        ms.add_kv(LLM_KV_INTERLEAVE_MOE_LAYER_STEP,  uint32_t(2));
        // with more experts than a ubatch uses, the copy of the used experts in host memory skips some of them
        ms.add_kv(LLM_KV_EXPERT_COUNT,               uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_USED_COUNT,          uint32_t(2));
        ms.add_kv(LLM_KV_EXPERT_SHARED_COUNT,        uint32_t(1));

        uint32_t gating_func = 2;
        switch (arch) {
            case LLM_ARCH_DEEPSEEK41:
                gating_func = 4;
                break;
            default:
                break;
        }

        ms.add_kv(LLM_KV_EXPERT_GATING_FUNC,         gating_func); // sigmoid : softmax : sqrtsoftplus
        ms.add_kv(LLM_KV_EXPERT_GROUP_SCALE,         1.0f);
        ms.add_kv(LLM_KV_EXPERTS_PER_GROUP,          uint32_t(1));

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            // group-limited routing, as Ling 2 and 3 (8 groups, 4 used)
            ms.add_kv(LLM_KV_EXPERT_COUNT,            uint32_t(8));
            ms.add_kv(LLM_KV_EXPERT_GROUP_COUNT,      uint32_t(4));
            ms.add_kv(LLM_KV_EXPERT_GROUP_USED_COUNT, uint32_t(2));
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE,    2.5f);
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,     true);
        }

        if (arch == LLM_ARCH_GLM5_NEXT) {
            // more experts than a token uses, as GLM-5.3-Flash (288 experts, 8 used)
            ms.add_kv(LLM_KV_EXPERT_COUNT,         uint32_t(4));
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_SCALE, 2.5f);
            ms.add_kv(LLM_KV_EXPERT_WEIGHTS_NORM,  true);
        }
    }




    ms.add_kv(LLM_KV_POSNET_EMBEDDING_LENGTH,   n_embd);
    ms.add_kv(LLM_KV_POSNET_BLOCK_COUNT,        n_layer);
    ms.add_kv(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, n_embd);
    ms.add_kv(LLM_KV_CONVNEXT_BLOCK_COUNT,      n_layer);
    ms.add_kv(LLM_KV_XIELU_ALPHA_N,             1.0f);
    ms.add_kv(LLM_KV_XIELU_ALPHA_P,             1.0f);
    ms.add_kv(LLM_KV_XIELU_BETA,                1.0f);
    ms.add_kv(LLM_KV_XIELU_EPS,                 1.0e-7f);
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,            arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP ? 256 : 2*n_embd);
    ms.add_kv(LLM_KV_ROUTER_HIDDEN_SIZE,        n_embd);
    ms.add_kv(LLM_KV_SSM_CONV_KERNEL,           uint32_t(4));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,            uint32_t(128));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,        n_head);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,           uint32_t(2));
    ms.add_kv(LLM_KV_KDA_HEAD_DIM,              uint32_t(128));
    ms.add_kv(LLM_KV_KDA_SAFE_GATE,             true);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,      -5.0f);
    ms.add_kv(LLM_KV_WKV_HEAD_SIZE,               n_embd/n_head);
    ms.add_kv(LLM_KV_SHORTCONV_L_CACHE,           uint32_t(3));
    ms.add_kv(LLM_KV_RESIDUAL_SCALE,              3.5565588200778455f);
    // the inkling2_loop core boundaries must be multiples of the block size
    ms.add_kv(LLM_KV_ATTN_RES_BLOCK_SIZE,         uint32_t(arch == LLM_ARCH_INKLING2_LOOP ? 1 : 12));
    ms.add_kv(LLM_KV_ACTIVATION_SITU_BETA,        4.0f);
    ms.add_kv(LLM_KV_ACTIVATION_SITU_LINEAR_BETA, 25.0f);
    ms.add_kv(LLM_KV_KDA_GATE_LOWER_BOUND,        -5.0f);

    for (uint32_t il = 0; il < n_layer; il++) {
        ggml_tensor t;
        memset(&t, 0, sizeof(ggml_tensor));
        t.type = GGML_TYPE_F16;
        ggml_format_name(&t, "conv%" PRIu32 "d.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv1.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "posnet.%" PRIu32 ".conv2.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
        ggml_format_name(&t, "convnext.%" PRIu32 ".dw.weight", il);
        gguf_add_tensor(ms.gguf_ctx, &t);
    }
    return ret;
}

// the ratios of the real qwen4exp files (Qwen3.8-Flash-Next, Qwen4-35B-A3B): 16 PLE heads of n_embd/16 (n-gram 3, 8 heads per n-gram), HC rank n_embd/8
static void set_qwen4exp_real_ratios(gguf_context * gguf) {
    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    kv_writer ms(arch, gguf);
    const uint32_t n_embd  = gguf_get_val_u32(gguf, gguf_find_key(gguf, llama_arch_kv_name(arch, LLM_KV_EMBEDDING_LENGTH).c_str()));
    const uint32_t n_vocab = gguf_get_val_u32(gguf, gguf_find_key(gguf, llama_arch_kv_name(arch, LLM_KV_VOCAB_SIZE).c_str()));

    const uint32_t ple_heads_per_ngram = 8;
    const uint32_t ple_n_heads         = (3 - 1)*ple_heads_per_ngram;
    GGML_ASSERT(n_embd % ple_n_heads == 0);
    std::vector<uint64_t> ple_head_offsets(ple_n_heads);
    std::vector<uint64_t> ple_head_vocab_sizes(ple_n_heads, n_vocab);
    for (uint32_t h = 0; h < ple_n_heads; h++) {
        ple_head_offsets[h] = uint64_t(h)*n_vocab;
    }
    ms.add_kv(LLM_KV_PLE_HEADS_PER_NGRAM,        ple_heads_per_ngram);
    ms.add_kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, n_embd/ple_n_heads);
    ms.add_kv(LLM_KV_PLE_HEAD_OFFSETS,           ple_head_offsets);
    ms.add_kv(LLM_KV_PLE_HEAD_VOCAB_SIZES,       ple_head_vocab_sizes);
    ms.add_kv(LLM_KV_HYPER_CONNECTION_LOW_RANK,  n_embd/8);
}

// the GDN heads of Qwen3.5-122B-A10B: 4 value heads per key head, of 128
// the expert width is a multiple of the K-quant block, so the experts can be Q4_K and Q6_K
static void set_qwen35moe_real_ratios(gguf_context * gguf) {
    kv_writer ms(LLM_ARCH_QWEN35MOE, gguf);
    ms.add_kv(LLM_KV_SSM_GROUP_COUNT,             uint32_t(2));
    ms.add_kv(LLM_KV_SSM_TIME_STEP_RANK,          uint32_t(8));
    ms.add_kv(LLM_KV_SSM_STATE_SIZE,              uint32_t(128));
    ms.add_kv(LLM_KV_SSM_INNER_SIZE,              uint32_t(8*128));
    ms.add_kv(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, uint32_t(256));
}

static bool silent_model_load_progress(float /*progress*/, void * /*user_data*/) {
    return true;
}

// Sarvam-30B: the bailingmoe2 arch with a head of 64, full rotary and no expert groups
static void set_sarvam_shape(gguf_context * ctx) {
    const llm_arch arch = LLM_ARCH_BAILINGMOE2;
    auto set_u32 = [&](enum llm_kv key, uint32_t value) {
        gguf_set_val_u32(ctx, llama_arch_kv_name(arch, key).c_str(), value);
    };
    const uint32_t n_embd      = gguf_get_val_u32(ctx, gguf_find_key(ctx, llama_arch_kv_name(arch, LLM_KV_EMBEDDING_LENGTH).c_str()));
    const uint32_t n_embd_head = 64;
    set_u32(LLM_KV_ATTENTION_HEAD_COUNT,      n_embd/n_embd_head);
    set_u32(LLM_KV_ATTENTION_HEAD_COUNT_KV,   1);
    set_u32(LLM_KV_ATTENTION_KEY_LENGTH,      n_embd_head);
    set_u32(LLM_KV_ATTENTION_VALUE_LENGTH,    n_embd_head);
    set_u32(LLM_KV_ROPE_DIMENSION_COUNT,      n_embd_head);
    set_u32(LLM_KV_EXPERT_GROUP_COUNT,        1);
    set_u32(LLM_KV_EXPERT_GROUP_USED_COUNT,   1);
}

static std::string get_tmp_gguf_path() {
    static size_t id = 0;
    return (std::filesystem::temp_directory_path() / ("test-llama-archs-" + std::to_string(++id) + ".gguf")).string();
}

// the model comes from one of: the fixture (gguf_ctx), a file, or the files of a split model (splits)
static llama_model_ptr get_model(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr,
        const std::vector<std::string> & splits = {}, const float * tensor_split = nullptr, const int32_t main_gpu = 0,
        const llama_tp_attn tp_attn = LLAMA_TP_ATTN_SPLIT, const llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_AUTO,
        const bool longhaul_ram = false) {
    GGML_ASSERT((gguf_ctx != nullptr) + (file != nullptr) + !splits.empty() == 1);
    llama_model_params model_params = llama_model_default_params();
    model_params.tp_attn = tp_attn;
    model_params.progress_callback = silent_model_load_progress;
    std::vector<ggml_backend_dev_t> devs_copy = devs;
    devs_copy.push_back(nullptr);
    model_params.devices = devs_copy.data();
    model_params.split_mode = split_mode;
    model_params.tensor_buft_overrides = tensor_buft_overrides;
    // the model reads llama_max_devices() values, the callers give one per device
    std::vector<float> tensor_split_full;
    if (tensor_split != nullptr) {
        tensor_split_full.assign(llama_max_devices(), 0.0f);
        std::copy(tensor_split, tensor_split + std::min(devs.size(), tensor_split_full.size()), tensor_split_full.begin());
    }
    model_params.tensor_split = tensor_split != nullptr ? tensor_split_full.data() : nullptr;
    model_params.main_gpu = main_gpu;
    model_params.lazy_mode = lazy_mode;
    model_params.longhaul_ram = longhaul_ram;

    tensor_data_params tensor_params = { seed, stdev };
    std::vector<const char *> split_paths;
    for (const std::string & path : splits) {
        split_paths.push_back(path.c_str());
    }
    llama_model_ptr model(
        gguf_ctx != nullptr ? llama_model_init_from_user(gguf_ctx, set_tensor_data, &tensor_params, model_params) :
        file     != nullptr ? llama_model_load_from_file_ptr(file, model_params) :
                              llama_model_load_from_splits(split_paths.data(), split_paths.size(), model_params));
    if (!model) {
        throw std::runtime_error("failed to create llama model");
    }
    return model;
}

static std::pair<llama_model_ptr, llama_context_ptr> get_model_and_ctx(
        struct gguf_context * gguf_ctx, FILE * file, const size_t seed, const float stdev,
        const std::vector<ggml_backend_dev_t> & devs,
        const llama_split_mode split_mode = LLAMA_SPLIT_MODE_LAYER,
        const llama_model_tensor_buft_override * tensor_buft_overrides = nullptr, const size_t longhaul_cache_size = 0,
        const std::vector<std::string> & splits = {}, const float * tensor_split = nullptr,
        const int32_t main_gpu = 0, const size_t * longhaul_cache_sizes = nullptr, const llama_tp_attn tp_attn = LLAMA_TP_ATTN_SPLIT,
        const llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_AUTO, const bool longhaul_ram = false) {
    llama_model_ptr model = get_model(gguf_ctx, file, seed, stdev, devs, split_mode, tensor_buft_overrides, splits, tensor_split, main_gpu, tp_attn, lazy_mode, longhaul_ram);

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = 0;
    ctx_params.n_threads = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch = 64;
    // 0: a file-backed model keeps its experts in the mapped file as the reference, see LLAMA_LONGHAUL_RESIDENT in main
    ctx_params.longhaul_cache_size = longhaul_cache_size;
    ctx_params.longhaul_cache_sizes = longhaul_cache_sizes;

    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }
    return std::make_pair(std::move(model), std::move(lctx));
}

static std::vector<float> get_logits(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_ctx    = llama_n_ctx(lctx);
    const uint32_t n_tokens = tokens.size();
    common_batch batch(lctx);
    GGML_ASSERT(n_tokens <= n_ctx);
    for (uint32_t pos = 0; pos < n_tokens; pos++) {
        batch.add(tokens[pos], pos, 0, true);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    for (uint32_t i = 0; i < n_tokens; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        for (uint32_t j = 0; j < n_vocab; j++) {
            ret.push_back(logits_ith[j]);
        }
    }
    return ret;
}

// entries [n/4, n/2) are embd rows, decoded either as token/embd/token chunks or as one mixed batch
// returns the llama_process() error code
static int32_t get_logits_mixed(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, const std::vector<float> & embd, bool mixed,
        std::vector<float> & ret) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd   = llama_model_n_embd_inp(model);
    const uint32_t n_tokens = tokens.size();
    const uint32_t i_embd_0 = n_tokens/4;
    const uint32_t i_embd_1 = n_tokens/2;

    const std::vector<uint32_t> bounds = mixed
        ? std::vector<uint32_t>{0, n_tokens}
        : std::vector<uint32_t>{0, i_embd_0, i_embd_1, n_tokens};

    llama_memory_clear(llama_get_memory(lctx), true);
    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));

    ret.clear();
    ret.reserve(n_tokens*n_vocab);
    for (size_t c = 0; c + 1 < bounds.size(); c++) {
        llama_batch_ext_clear(batch.get());
        for (uint32_t i = bounds[c]; i < bounds[c + 1]; i++) {
            const bool is_embd = i >= i_embd_0 && i < i_embd_1;
            const int32_t idx = is_embd
                ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) (i - i_embd_0)*n_embd, 1, n_embd })
                : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
            GGML_ASSERT(idx >= 0);
            const llama_pos pos[4] = { (llama_pos) i, (llama_pos) i, (llama_pos) i, 0 };
            llama_batch_ext_set_pos(batch.get(), idx, pos);
            llama_batch_ext_set_output_logits(batch.get(), idx, true);
        }
        const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (err != 0) {
            return err;
        }
        for (uint32_t i = 0; i < bounds[c + 1] - bounds[c]; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
    }
    return 0;
}

static bool check_causal_attn_toggle(
        llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_past   = tokens.size();
    const uint32_t n_ubatch = llama_n_ubatch(lctx);

    GGML_ASSERT(n_past + n_ubatch/2 + n_ubatch <= llama_n_ctx(lctx));

    llama_set_causal_attn(lctx, false);

    common_batch batch(lctx);

    bool ok = true;
    uint32_t pos = n_past;
    for (const uint32_t n_tokens : { n_ubatch/2, n_ubatch }) {
        batch.clear();
        for (uint32_t i = 0; i < n_tokens; i++) {
            batch.add(tokens[i], pos++, 0, true);
        }

        const int32_t rc = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            LOG_ERR("%s: n_tokens=%u: llama_process returned %d\n", __func__, n_tokens, rc);
            ok = false;
            break;
        }

        const float * logits = llama_get_logits_ith(lctx, n_tokens - 1);
        if (logits == nullptr) {
            LOG_ERR("%s: n_tokens=%u: no logits\n", __func__, n_tokens);
            ok = false;
            break;
        }
        for (uint32_t j = 0; j < n_vocab; j++) {
            if (std::isnan(logits[j])) {
                LOG_ERR("%s: n_tokens=%u: nan logit\n", __func__, n_tokens);
                ok = false;
                break;
            }
        }
    }

    return ok;
}

// speculative decoding: each step decodes a token and 0 to n_draft_max drafts, then rejects the drafts
// the logits of the token must match a decode without drafts
static double check_draft_rollback(llama_model * model, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const uint32_t n_vocab     = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens    = tokens.size();
    const uint32_t n_draft_max = 2;

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.n_rs_seq        = n_draft_max;

    llama_context_ptr lctx(llama_init_from_model(model, ctx_params));
    if (!lctx) {
        throw std::runtime_error("failed to create llama context");
    }

    common_batch batch(lctx.get());
    for (uint32_t pos = 0; pos < n_tokens/2; pos++) {
        batch.add(tokens[pos], pos, 0, false);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }

    std::vector<float> logits;
    std::vector<float> ref;
    for (uint32_t pos = n_tokens/2; pos < n_tokens; pos++) {
        batch.clear();
        batch.add(tokens[pos], pos, 0, true);
        const uint32_t n_draft = pos % (n_draft_max + 1);
        for (uint32_t i = 1; i <= n_draft; i++) {
            batch.add((tokens[pos] + i) % n_vocab, pos + i, 0, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }

        const float * logits_ith = llama_get_logits_ith(lctx.get(), 0);
        logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
        ref.insert(ref.end(), logits_ref.begin() + (size_t) pos*n_vocab, logits_ref.begin() + (size_t) (pos + 1)*n_vocab);

        if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, pos + 1, -1)) {
            throw std::runtime_error("failed to reject the drafts");
        }
    }

    return nmse(ref, logits);
}

static bool moe_mandatory(const llm_arch arch) {
    switch (arch) {
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_BAILINGMOE3:
        case LLM_ARCH_KOLIBRI1:
        case LLM_ARCH_FLINT:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_HY_V4_FLASH:
        case LLM_ARCH_DEEPSEEK41:
            return true;
        default:
            return false;
    }
}

static bool moe_implemented(const llm_arch arch) {
    if (moe_mandatory(arch)) {
        return true;
    }
    switch (arch) {
        case LLM_ARCH_QWEN4EXP: // dense FFN layers when expert_count is 0
            return true;
        default:
            return false;
    }
}

static bool arch_supported(const llm_arch arch) {
    if (arch == LLM_ARCH_CLIP || arch == LLM_ARCH_UNKNOWN) {
        return false; // These models don't have usable implementations.
    }
    return true;
}

static int save_models(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const std::string & dir) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_DFLASH) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (!llama_arch_supports_save(arch) || !arch_supported(arch)) {
                LOG_INF("%s: %s model (%s) is unsupported, skipping\n", __func__, llama_arch_name(arch), moe ? "MoE" : "dense");
                continue;
            }
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            const std::string path = dir + "/" + llama_arch_name(arch) + (moe ? "-moe.gguf" : "-dense.gguf");
            LOG_INF("%s: '%s %s' -> %s ...", __func__, llama_arch_name(arch), moe ? "MoE" : "dense", path.c_str());
            llama_model_save_to_file(model.get(), path.c_str());
            const std::uintmax_t size = std::filesystem::file_size(path);
            LOG_CNT(" (%.2f MB)\n", (double) size / (1024.0 * 1024.0));
        }
    }
    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return 0;
}

// the CPU and the GPU of an Apple SoC carry the same description, the name tells them apart (CPU, MTL0)
static std::string get_device_label(ggml_backend_dev_t dev) {
    const char * desc = ggml_backend_dev_description(dev);
    const char * name = ggml_backend_dev_name(dev);

    if (strcmp(desc, name) == 0) {
        return desc;
    }

    return std::string(desc) + " (" + name + ")";
}

static int test_backends(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity, const char * target_backend) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    struct device_config {
        std::vector<ggml_backend_dev_t> devs;
        std::string                     label;
        llama_split_mode                split_mode;
        std::vector<float>              tensor_split;
        llama_tp_attn                   tp_attn;

        device_config(std::vector<ggml_backend_dev_t> devs, std::string name, llama_split_mode split_mode, std::vector<float> ts = {},
                llama_tp_attn tp_attn = LLAMA_TP_ATTN_SPLIT)
            : devs(std::move(devs)), label(std::move(name)), split_mode(split_mode), tensor_split(std::move(ts)), tp_attn(tp_attn) {}
    };

    std::vector<device_config> dev_configs;
    size_t max_device_label_length = 4;
    std::vector<ggml_backend_dev_t> devices_meta;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (target_backend != nullptr && strcmp(target_backend, ggml_backend_dev_name(dev)) != 0) {
            continue;
        }
        dev_configs.emplace_back(std::vector<ggml_backend_dev_t>{dev}, get_device_label(dev), LLAMA_SPLIT_MODE_LAYER);
        max_device_label_length = std::max(max_device_label_length, dev_configs.back().label.length());
        // CPU-based devices cannot be used in tensor split mode
        if (ggml_backend_dev_buffer_type(dev) != ggml_backend_cpu_buffer_type()) {
            devices_meta.push_back(dev);
        }
    }
    // tensor parallelism over all GPUs, with an even and an uneven split
    if (target_backend == nullptr && !devices_meta.empty()) {
        dev_configs.emplace_back(devices_meta, "Meta", LLAMA_SPLIT_MODE_TENSOR);
        if (devices_meta.size() > 1) {
            std::vector<float> ts(devices_meta.size(), 1.0f);
            ts[0] = 3.0f;
            dev_configs.emplace_back(devices_meta, "Meta 3:1", LLAMA_SPLIT_MODE_TENSOR, ts);
            dev_configs.emplace_back(devices_meta, "Meta mirror", LLAMA_SPLIT_MODE_TENSOR, std::vector<float>{}, LLAMA_TP_ATTN_MIRROR);
            dev_configs.emplace_back(devices_meta, "Meta mirror 3:1", LLAMA_SPLIT_MODE_TENSOR, ts, LLAMA_TP_ATTN_MIRROR);
        }
        for (const auto & dc : dev_configs) {
            max_device_label_length = std::max(max_device_label_length, dc.label.length());
        }
    }

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }

    const std::string template_header  = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|%15s|%9s|%15s|\n";
    const std::string template_row_cfg = std::string("|%" + std::to_string(max_arch_name_length) + "s|%") + std::to_string(max_device_label_length) + "s|%6s|";
    const std::string template_row_res = "%15s %10s|%20s|%15s %10s|\n";

    bool all_ok = true;
    size_t n_tests = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_header.c_str(), "Model arch.", "Device", "Config", "NMSE vs. CPU", "Roundtrip", "Mixed batch");
    LOG("|");
    for (size_t i = 0; i < max_arch_name_length; i++) {
        LOG("-");
    }
    LOG("|");
    for (size_t i = 0; i < max_device_label_length; i++) {
        LOG("-");
    }
    LOG("|------|---------------|---------|---------------|\n");
    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN) {
            continue;
        }
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        if (arch == LLM_ARCH_DFLASH) {
            continue;
        }

        // sarvam: the MoE config with the Sarvam-30B shape
        for (const auto & [moe, sarvam] : { std::pair{false, false}, std::pair{true, false}, std::pair{true, true} }) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            if (sarvam && arch != LLM_ARCH_BAILINGMOE2) {
                continue;
            }
            const std::string config_name = sarvam ? "Sarvam" : moe ? "MoE" : "Dense";
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe);
            if (sarvam) {
                set_sarvam_shape(gguf_ctx.get());
            }
            if (arch == LLM_ARCH_BAILINGMOE3) {
                // the KDA safe gate defaults to true
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }
            std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_cpu;
            std::vector<float> logits_cpu;
            for (device_config & dc : dev_configs) {
                // print test config first; should anything fail during model loading or inference, at least we know which test case caused it
                LOG(template_row_cfg.c_str(), llama_arch_name(arch), dc.label.c_str(), config_name.c_str());
                fflush(stdout);

                std::pair<llama_model_ptr, llama_context_ptr> model_and_ctx_dev;
                std::vector<float> logits_dev;
                std::string status_nmse      = "\033[1;33mSKIP\033[0m";
                std::string status_roundtrip = "\033[1;33mSKIP\033[0m";
                std::string status_mixed     = "\033[1;33mSKIP\033[0m";
                char nmse_str[12] = {0};
                char mixed_str[12] = {0};

                bool skip = !arch_supported(arch) || (dc.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llama_arch_supports_sm_tensor(arch));
                bool test_executed = false;
                bool test_ok = true;
                const float * dc_ts = dc.tensor_split.empty() ? nullptr : dc.tensor_split.data();
                if (!skip) {
                    if (logits_cpu.empty()) {
                        model_and_ctx_cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {}, LLAMA_SPLIT_MODE_LAYER);
                        logits_cpu = get_logits(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens);
                    }
                    test_executed = true;
                    model_and_ctx_dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dc.devs, dc.split_mode, nullptr, 0, {}, dc_ts,
                        0, nullptr, dc.tp_attn);
                    logits_dev = get_logits(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens);
                    const double nmse_val = nmse(logits_cpu, logits_dev);
                    snprintf(nmse_str, sizeof(nmse_str), "(%.2e)", nmse_val);
                    status_nmse = "\033[1;32mOK\033[0m";
                    if (nmse_val > 1e-4) {
                        test_ok = false;
                        status_nmse = "\033[1;31mFAIL\033[0m";
                    }

                    // chunked decode matches a single batch only with causal attention over a memory
                    llama_context * lctx_dev = model_and_ctx_dev.second.get();
                    if (llama_get_memory(lctx_dev) != nullptr) {
                        std::vector<float> embd_mixed((size_t) llama_model_n_embd_inp(model_and_ctx_dev.first.get())*tokens.size()/4);
                        std::mt19937 gen(seed);
                        std::normal_distribution<float> dis(0.0f, stdev);
                        for (float & v : embd_mixed) {
                            v = dis(gen);
                        }
                        std::vector<float> logits_mixed;
                        std::vector<float> logits_chunks;
                        if (llama_arch_supports_mixed_batch(arch)) {
                            if (get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, false, logits_chunks) != 0 ||
                                get_logits_mixed(model_and_ctx_dev.first.get(), lctx_dev, tokens, embd_mixed, true,  logits_mixed)  != 0) {
                                throw std::runtime_error("failed to decode mixed batch");
                            }
                            const double nmse_mixed = nmse(logits_chunks, logits_mixed);
                            snprintf(mixed_str, sizeof(mixed_str), "(%.2e)", nmse_mixed);
                            status_mixed = "\033[1;32mOK\033[0m";
                            if (nmse_mixed > 1e-4) {
                                test_ok = false;
                                status_mixed = "\033[1;31mFAIL\033[0m";
                            }
                        } else {
                            // must be rejected as an invalid batch, mute the expected error log
                            ud.verbosity = LOG_LEVEL_OUTPUT;
                            const int32_t err = get_logits_mixed(model_and_ctx_cpu.first.get(), model_and_ctx_cpu.second.get(), tokens, embd_mixed, true, logits_mixed);
                            ud.verbosity = verbosity;
                            if (err != -1) {
                                test_ok = false;
                                status_mixed = "\033[1;31mFAIL\033[0m";
                            }
                        }
                    }

                    // runs after the mixed batch check, as it leaves the context with non-causal attention
                    if (!check_causal_attn_toggle(model_and_ctx_dev.first.get(), model_and_ctx_dev.second.get(), tokens)) {
                        if (test_ok) {
                            status_nmse = "\033[1;31mFAIL\033[0m (toggle)";
                        }
                        test_ok = false;
                    }

                    // rejected drafts roll the recurrent state back
                    if (llm_arch_supports_rs_rollback(arch)) {
                        const double nmse_rollback = check_draft_rollback(model_and_ctx_dev.first.get(), tokens, logits_dev);
                        if (!(nmse_rollback <= 1e-4)) {
                            if (test_ok) {
                                status_nmse = "\033[1;31mFAIL\033[0m (rollback)";
                            }
                            test_ok = false;
                        }
                    }

                    if (llama_arch_supports_save(arch)) {
                        test_executed = true;
                        GGML_ASSERT(model_and_ctx_dev.first && model_and_ctx_dev.second);
                        const std::string path = get_tmp_gguf_path();
                        llama_model_save_to_file(model_and_ctx_dev.first.get(), path.c_str());
                        FILE * file = fopen(path.c_str(), "rb");
                        GGML_ASSERT(file != nullptr);

                        {
                            auto model_and_ctx_roundtrip = get_model_and_ctx(nullptr, file, seed, stdev, dc.devs, dc.split_mode, nullptr, 0, {}, dc_ts,
                                0, nullptr, dc.tp_attn);
                            const std::vector<float> logits_roundtrip = get_logits(
                                model_and_ctx_roundtrip.first.get(), model_and_ctx_roundtrip.second.get(), tokens);
                            status_roundtrip = "\033[1;32mOK\033[0m";
                            GGML_ASSERT(logits_roundtrip.size() == logits_dev.size());
                            for (size_t i = 0; i < logits_roundtrip.size(); i++) {
                                if (logits_roundtrip[i] != logits_dev[i]) {
                                    test_ok = false;
                                    status_roundtrip = "\033[1;31mFAIL\033[0m";
                                    break;
                                }
                            }
                        }

                        fclose(file);
                        std::filesystem::remove(path);
                    }
                }

                if (test_executed) {
                    n_tests++;
                    if (!test_ok) {
                        n_failed++;
                        all_ok = false;
                    }
                }

                // log the results for this test case
                LOG(template_row_res.c_str(), status_nmse.c_str(), nmse_str, status_roundtrip.c_str(), status_mixed.c_str(), mixed_str);
            }
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return all_ok ? 0 : 1;
}

// sets an environment variable, nullptr removes it
static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// the test hook of llama_context: with a cache size of 0, a file-backed model keeps its experts in the mapped file
static void set_longhaul_resident(bool resident) {
    set_env("LLAMA_LONGHAUL_RESIDENT", resident ? "1" : nullptr);
}

// rewrites a GGUF file: edit changes the KV pairs and may add tensors, map turns each tensor into the tensors of the new file (none drops it)
// the new tensors are created in the context given to both, which holds twice the data of the file plus extra bytes
using gguf_edit_fn = std::function<void(gguf_context * gguf, ggml_context * ctx)>;
using gguf_map_fn  = std::function<void(ggml_context * ctx, ggml_tensor * t, std::vector<ggml_tensor *> & out)>;

static void rewrite_gguf(const std::string & src, const std::string & dst, const gguf_edit_fn & edit, const gguf_map_fn & map, size_t extra = 0) {
    ggml_context * ctx_in_raw = nullptr;
    gguf_init_params params = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_in_raw };
    gguf_context_ptr in(gguf_init_from_file(src.c_str(), params));
    GGML_ASSERT(in);
    ggml_context_ptr ctx_in(ctx_in_raw);

    const int64_t n_tensors = gguf_get_n_tensors(in.get());
    size_t size = 0;
    for (int64_t i = 0; i < n_tensors; i++) {
        size += gguf_get_tensor_size(in.get(), i);
    }
    ggml_init_params ctx_params = { /*.mem_size =*/ 2*size + extra + 4*(n_tensors + 16)*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context_ptr ctx_out(ggml_init(ctx_params));
    GGML_ASSERT(ctx_out);

    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), in.get());
    edit(out.get(), ctx_out.get());

    std::vector<ggml_tensor *> res;
    for (int64_t i = 0; i < n_tensors; i++) {
        ggml_tensor * t = ggml_get_tensor(ctx_in.get(), gguf_get_tensor_name(in.get(), i));
        GGML_ASSERT(t != nullptr);
        res.clear();
        map(ctx_out.get(), t, res);
        for (ggml_tensor * r : res) {
            gguf_add_tensor(out.get(), r);
        }
    }
    GGML_ASSERT(gguf_write_to_file(out.get(), dst.c_str(), false));
}

static bool ends_with(const std::string & str, const std::string & suffix) {
    return str.size() >= suffix.size() && str.compare(str.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// the expert tensors of the layers of a file, grouped like the LongHaul cache groups them: by the types and sizes of the expert tensors
struct expert_group {
    std::vector<ggml_type> types;
    std::vector<size_t>    sizes;      // of one expert, per expert tensor
    size_t                 host_bytes = 0;
    int32_t                n_layers   = 0;
};

static std::vector<expert_group> get_expert_groups(const std::string & path, const llm_arch arch, uint32_t & n_expert) {
    gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context_ptr meta(gguf_init_from_file(path.c_str(), params));
    GGML_ASSERT(meta);
    auto get_u32 = [&](llm_kv kv) -> uint32_t {
        const int64_t kid = gguf_find_key(meta.get(), llama_arch_kv_name(arch, kv).c_str());
        return kid < 0 ? 0 : gguf_get_val_u32(meta.get(), kid);
    };
    n_expert = get_u32(LLM_KV_EXPERT_COUNT);
    // the MTP block is not run, the cache does not hold its experts
    const uint32_t n_layer = get_u32(LLM_KV_BLOCK_COUNT) - get_u32(LLM_KV_NEXTN_PREDICT_LAYERS);

    std::vector<expert_group> groups;
    for (uint32_t il = 0; il < n_layer; il++) {
        expert_group cur;
        for (const char * name : { "ffn_gate_up_exps", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
            const std::string tname = "blk." + std::to_string(il) + "." + name + ".weight";
            const int64_t tid = gguf_find_tensor(meta.get(), tname.c_str());
            if (tid >= 0) {
                cur.types.push_back(gguf_get_tensor_type(meta.get(), tid));
                cur.sizes.push_back(gguf_get_tensor_size(meta.get(), tid)/n_expert);
            }
        }
        if (cur.sizes.empty()) {
            continue;
        }
        auto it = std::find_if(groups.begin(), groups.end(), [&](const expert_group & g) { return g.types == cur.types && g.sizes == cur.sizes; });
        if (it == groups.end()) {
            groups.push_back(cur);
            it = groups.end() - 1;
        }
        for (size_t size : cur.sizes) {
            it->host_bytes += size*n_expert;
        }
        it->n_layers++;
    }
    return groups;
}

// the expert bytes the cache allocates for n_slots slots of a group: one extra slot per expert tensor, padded to the alignment
static size_t get_alloc_size(const expert_group & g, const size_t alignment, const int32_t n_slots) {
    size_t res = 0;
    for (size_t s : g.sizes) {
        res += GGML_PAD(s*(n_slots + 1), alignment);
    }
    return res;
}

// the bytes that give every group the slots of a ubatch of n_ubatch tokens (at most the experts of one layer)
static size_t get_reserve(const std::vector<expert_group> & groups, const uint32_t n_expert, const uint32_t n_expert_used, const size_t alignment, const uint32_t n_ubatch) {
    size_t res = 0;
    for (const expert_group & g : groups) {
        res += get_alloc_size(g, alignment, (int32_t) std::min(n_ubatch*n_expert_used, n_expert));
    }
    return res;
}

// the slots of each group for a cache size, as the cache splits it on one device: every group first gets the slots of the
// largest ubatch that fits in half of the cache, the rest is split by the size of the experts of the groups
// empty below the reserve of one token, the cache does not load
static std::vector<int32_t> get_group_slots(const std::vector<expert_group> & groups, const uint32_t n_expert, const uint32_t n_expert_used, const size_t alignment, const size_t size) {
    if (get_reserve(groups, n_expert, n_expert_used, alignment, 1) > size) {
        return {};
    }
    const uint32_t n_max = (n_expert + n_expert_used - 1)/n_expert_used;
    uint32_t n_ubatch = 1;
    while (n_ubatch < n_max && get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch + 1) <= size/2) {
        n_ubatch++;
    }
    const size_t rest = size - std::min(size, get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch));
    size_t host_bytes = 0;
    for (const expert_group & g : groups) {
        host_bytes += g.host_bytes;
    }
    std::vector<int32_t> res;
    for (const expert_group & g : groups) {
        int32_t n_slots = (int32_t) std::min(n_ubatch*n_expert_used, n_expert);
        const size_t  budget    = get_alloc_size(g, alignment, n_slots) + (size_t) ((double) rest*g.host_bytes/host_bytes);
        const int32_t max_slots = g.n_layers*(int32_t) n_expert;
        while (n_slots < max_slots && get_alloc_size(g, alignment, n_slots + 1) <= budget) {
            n_slots++;
        }
        res.push_back(n_slots);
    }
    return res;
}

// the ubatch of a context with a cache of this size: cut to the tokens whose experts fit in the group with the fewest slots,
// unless every group holds a whole layer (64 is the n_ubatch of the test contexts)
static uint32_t get_expected_ubatch(const std::vector<expert_group> & groups, const uint32_t n_expert, const uint32_t n_expert_used, const size_t alignment, const size_t size) {
    uint32_t res = 64;
    for (int32_t n_slots : get_group_slots(groups, n_expert, n_expert_used, alignment, size)) {
        if (n_slots < (int32_t) n_expert) {
            res = std::min<uint32_t>(res, n_slots/n_expert_used);
        }
    }
    return res;
}

// the smallest cache size that gives every group at least n_slots slots
static size_t get_cache_size(const std::vector<expert_group> & groups, const uint32_t n_expert, const uint32_t n_expert_used, const size_t alignment, const int32_t n_slots) {
    // the groups cannot get more than the cache, so the search starts at the sum of their banks
    size_t size = 0;
    for (const expert_group & g : groups) {
        size += get_alloc_size(g, alignment, n_slots);
    }
    auto fits = [&](size_t sz) {
        const std::vector<int32_t> slots = get_group_slots(groups, n_expert, n_expert_used, alignment, sz);
        return !slots.empty() && std::all_of(slots.begin(), slots.end(), [&](int32_t n) { return n >= n_slots; });
    };
    // with one group the bound fits, with more the share of a group can need more: double the step until it fits, then bisect
    size_t lo = size;
    size_t step = 1;
    while (!fits(lo + step - 1)) {
        lo += step;
        step *= 2;
    }
    size_t hi = lo + step - 1;
    while (lo < hi) {
        const size_t mid = lo + (hi - lo)/2;
        if (fits(mid)) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return hi;
}

// the first GPU (or integrated GPU) other than skip, of the named backend device if name is not nullptr
static ggml_backend_dev_t get_gpu(const char * name, ggml_backend_dev_t skip) {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) && dev != skip &&
                (name == nullptr || strcmp(name, ggml_backend_dev_name(dev)) == 0)) {
            return dev;
        }
    }
    return nullptr;
}

// the expert split runs on Metal and RPC devices only, see llama_moe_cache
static bool supports_expert_split(ggml_backend_dev_t dev) {
    const char * reg_name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev));
    return strcmp(reg_name, "MTL") == 0 || strcmp(reg_name, "RPC") == 0;
}

// LongHaul with the layers split over two GPUs: each GPU caches the experts of its layers in its own banks
// size_dev is the budget that the GPU with the smallest share of a split gets, the logits must match the reference
// a small model can have all its layers on one GPU in some splits, but at least one split must use both
static bool test_longhaul_two_gpus(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, ggml_backend_dev_t gpu2, const size_t size_dev,
        const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    struct split_case {
        const char * name;
        float        ts[2];
        size_t       size;
    };
    const split_case cases[] = {
        { "even split",           { 1.0f, 1.0f }, 2*size_dev       },
        { "split 1/3",            { 1.0f, 3.0f }, 4*size_dev       },
        { "even split, 512 MiB",  { 1.0f, 1.0f }, 512ull*1024*1024 },
    };
    bool all_ok = true;
    bool spanned = false;
    for (const split_case & sc : cases) {
        FILE * file = fopen(path.c_str(), "rb");
        GGML_ASSERT(file != nullptr);
        bool ok = true;
        std::string detail;
        try {
            auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu, gpu2 }, LLAMA_SPLIT_MODE_LAYER, nullptr, sc.size, {}, sc.ts);
            const llama_model * model = model_and_ctx.first.get();

            // both GPUs hold layers, and a slot that aliases another layer is on the GPU of that layer
            int n_dev[2] = { 0, 0 };
            for (int32_t il = 0; il < llama_model_n_layer(model); il++) {
                ggml_backend_dev_t dev = llama_model_dev_layer(model, il);
                n_dev[dev == gpu2]++;
                if (dev != llama_model_dev_layer(model, llama_model_layer_phys(model, il))) {
                    ok = false;
                    detail = "layer " + std::to_string(il) + " is not on the device of its weights";
                }
            }
            spanned = spanned || (n_dev[0] > 0 && n_dev[1] > 0);
            detail += (detail.empty() ? "" : ", ") + std::string("layers ") + std::to_string(n_dev[0]) + "/" + std::to_string(n_dev[1]);

            const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
            const double nmse_val = nmse(logits_ref, logits);
            char buf[32];
            snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
            detail += detail.empty() ? buf : std::string(", ") + buf;
            ok = ok && nmse_val <= 1e-4;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        fclose(file);
        LOG("LongHaul %s, two GPUs, %s: %s (%s)\n", label.c_str(), sc.name, ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }
    if (!spanned) {
        LOG("LongHaul %s, two GPUs: FAIL (no split puts layers on both GPUs)\n", label.c_str());
    }
    return all_ok && spanned;
}

static bool test_longhaul_expert_split(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, ggml_backend_dev_t gpu2, const size_t size_dev, const size_t size_min,
        const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref);

static std::vector<float> get_logits_steps(llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, uint32_t n_prompt);

// LongHaul with the RAM store: all experts read once into host memory, the misses copied from there instead of read from the file
// the logits must match the reference; with gpu2, the layers split over both GPUs share one store, and the expert split is an error
// a headroom larger than the RAM fails the load
static bool test_longhaul_ram(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, ggml_backend_dev_t gpu2, const size_t size_min, const size_t size_mid,
        const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    struct ram_case {
        std::string                     name;
        std::vector<ggml_backend_dev_t> devs;
        size_t                          size;
        const float *                   ts; // tensor split, nullptr = by free memory
    };
    // 1/3 puts layers on both GPUs for the archs with few layers, see test_longhaul_two_gpus
    static const float ts_13[2] = { 1.0f, 3.0f };
    std::vector<ram_case> cases = {
        { "smallest cache", { gpu }, size_min,         nullptr },
        { "mid cache",      { gpu }, size_mid,         nullptr },
        { "512 MiB",        { gpu }, 512ull*1024*1024, nullptr },
    };
    if (gpu2 != nullptr) {
        cases.push_back({ "layer split 1/3 over two GPUs, mid cache", { gpu, gpu2 }, 4*size_mid, ts_13 });
    }
    bool all_ok = true;
    for (const ram_case & rc : cases) {
        std::string log;
        ggml_log_callback log_cb;
        void * log_ud;
        llama_log_get(&log_cb, &log_ud);
        llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);

        FILE * file = fopen(path.c_str(), "rb");
        GGML_ASSERT(file != nullptr);
        bool ok = true;
        std::string detail;
        size_t n_dev_used = 0;
        try {
            auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, rc.devs, LLAMA_SPLIT_MODE_LAYER, nullptr, rc.size, {}, rc.ts, 0, nullptr,
                LLAMA_TP_ATTN_SPLIT, LLAMA_LAZY_MODE_AUTO, true);
            llama_model * model = model_and_ctx.first.get();
            for (ggml_backend_dev_t dev : rc.devs) {
                for (int32_t il = 0; il < llama_model_n_layer(model); il++) {
                    if (llama_model_dev_layer(model, il) == dev) {
                        n_dev_used++;
                        break;
                    }
                }
            }
            const std::vector<float> logits       = get_logits(model, model_and_ctx.second.get(), tokens);
            const std::vector<float> logits_steps = get_logits_steps(model, model_and_ctx.second.get(), tokens, 100);
            const double nmse_val = std::max(nmse(logits_ref, logits), nmse(logits_ref, logits_steps));
            char buf[32];
            snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
            detail += buf;
            ok = ok && nmse_val <= 1e-4;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        fclose(file);
        llama_log_set(log_cb, log_ud);

        // the store was read once, and every device that caches layers copied its misses from it
        auto count = [&](const char * s) {
            size_t n = 0;
            for (size_t pos = log.find(s); pos != std::string::npos; pos = log.find(s, pos + 1)) {
                n++;
            }
            return n;
        };
        if (ok && n_dev_used != rc.devs.size()) {
            ok = false;
            detail += ", layers on " + std::to_string(n_dev_used) + " of " + std::to_string(rc.devs.size()) + " GPUs";
        }
        if (ok && count("llama_moe_store: reading ") != 1) {
            ok = false;
            detail += ", the store was read " + std::to_string(count("llama_moe_store: reading ")) + " times";
        }
        // a device with only dense layers has no cache
        const size_t n_caches = count("LongHaul cache size = ");
        if (ok && (n_caches == 0 || count("misses copied from RAM") != n_caches || count("from RAM ") == 0)) {
            ok = false;
            detail += ", no copies from RAM in the log";
        }
        if (!ok) {
            fprintf(stderr, "%s", log.c_str());
        }
        LOG("LongHaul %s, RAM store, %s: %s (%s)\n", label.c_str(), rc.name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // the whole store or nothing: no room for it fails the load, and so does the expert split
    struct error_case {
        const char *                    name;
        std::vector<ggml_backend_dev_t> devs;
        llama_split_mode                split_mode;
        const char *                    headroom; // LLAMA_LONGHAUL_RAM_HEADROOM in MiB, nullptr = default
        const char *                    error;    // part of the message
    };
    std::vector<error_case> errors = {
        { "no room in RAM", { gpu }, LLAMA_SPLIT_MODE_LAYER, "1000000000", "the LongHaul RAM store needs" },
    };
    if (gpu2 != nullptr && supports_expert_split(gpu) && supports_expert_split(gpu2)) {
        errors.push_back({ "expert split", { gpu, gpu2 }, LLAMA_SPLIT_MODE_EXPERT, nullptr, "does not support the expert split" });
    }
    for (const error_case & ec : errors) {
        // the library logs the reason, the test sees only that the load failed
        std::string log;
        ggml_log_callback log_cb;
        void * log_ud;
        llama_log_get(&log_cb, &log_ud);
        llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);
        set_env("LLAMA_LONGHAUL_RAM_HEADROOM", ec.headroom);
        FILE * file = fopen(path.c_str(), "rb");
        GGML_ASSERT(file != nullptr);
        bool failed = false;
        try {
            get_model_and_ctx(nullptr, file, seed, stdev, ec.devs, ec.split_mode, nullptr, 2*size_mid, {}, nullptr, 0, nullptr,
                LLAMA_TP_ATTN_SPLIT, LLAMA_LAZY_MODE_AUTO, true);
        } catch (const std::exception &) {
            failed = true;
        }
        fclose(file);
        set_env("LLAMA_LONGHAUL_RAM_HEADROOM", nullptr);
        llama_log_set(log_cb, log_ud);
        const bool ok = failed && log.find(ec.error) != std::string::npos;
        if (!ok) {
            fprintf(stderr, "%s", log.c_str());
        }
        LOG("LongHaul %s, RAM store error, %s: %s\n", label.c_str(), ec.name, ok ? "OK" : failed ? "FAIL (another error)" : "FAIL (no error)");
        all_ok = all_ok && ok;
    }
    return all_ok;
}

// a file for the LongHaul test, rewritten from the file saved from the in-memory model
struct longhaul_variant {
    const char * name;
    bool split_gate_up; // ffn_gate_exps and ffn_up_exps instead of ffn_gate_up_exps, as in the unsloth files
    bool mixed_down;    // ffn_down_exps of layer 1 in type_down_mixed, so the cache builds two groups, as in the unsloth files
    bool mtp;           // an MTP block after the trunk, loaded but not run
    ggml_type type_gate_up    = GGML_TYPE_F32; // with split_gate_up
    ggml_type type_down       = GGML_TYPE_F32;
    ggml_type type_down_mixed = GGML_TYPE_F16; // of layer 1 with mixed_down
    bool      split_files     = false;         // also run as 2 split files

    // the file has the weights of the in-memory model
    bool exact() const {
        return !mixed_down && type_gate_up == GGML_TYPE_F32 && type_down == GGML_TYPE_F32;
    }
};

static bool test_longhaul_splits(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, const size_t cache_size, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref);

static void write_longhaul_variant(const std::string & src, const std::string & dst, const llm_arch arch, const longhaul_variant & v, const uint32_t n_layer) {
    auto new_tensor = [](ggml_context * ctx, const std::string & name, ggml_type type, const ggml_tensor * like, int64_t ne1) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, type, like->ne[0], ne1, like->ne[2]);
        ggml_set_name(t, name.c_str());
        return t;
    };
    auto replace = [](std::string str, const std::string & from, const std::string & to) {
        return str.replace(str.find(from), from.size(), to);
    };
    // an F32 tensor in another type, with the same name and shape
    auto to_type = [&](ggml_context * ctx, ggml_tensor * t, ggml_type type) {
        GGML_ASSERT(t->type == GGML_TYPE_F32);
        if (type == GGML_TYPE_F32) {
            return t;
        }
        ggml_tensor * res = new_tensor(ctx, t->name, type, t, t->ne[1]);
        ggml_quantize_chunk(type, (const float *) t->data, res->data, 0, ggml_nrows(t), t->ne[0], nullptr);
        return res;
    };
    const std::string blk_mtp = "blk." + std::to_string(n_layer) + ".";

    auto edit = [&](gguf_context * gguf, ggml_context * ctx) {
        if (!v.mtp) {
            return;
        }
        gguf_set_val_u32(gguf, llama_arch_kv_name(arch, LLM_KV_NEXTN_PREDICT_LAYERS).c_str(), 1);
        auto get_u32 = [&](llm_kv kv) -> int64_t {
            return gguf_get_val_u32(gguf, gguf_find_key(gguf, llama_arch_kv_name(arch, kv).c_str()));
        };
        const int64_t n_embd = get_u32(LLM_KV_EMBEDDING_LENGTH);
        struct nextn_tensor { const char * name; int64_t ne0; int64_t ne1; };
        std::vector<nextn_tensor> nextn = {
            { "nextn.eh_proj.weight",          2*n_embd, n_embd },
            { "nextn.enorm.weight",            n_embd,   1      },
            { "nextn.hnorm.weight",            n_embd,   1      },
            { "nextn.shared_head_norm.weight", n_embd,   1      },
        };
        if (arch == LLM_ARCH_QWEN4EXP) {
            // the qwen4exp MTP block norms and mixes the hc streams
            const int64_t hc    = get_u32(LLM_KV_HYPER_CONNECTION_COUNT);
            const int64_t hc_lr = get_u32(LLM_KV_HYPER_CONNECTION_LOW_RANK);
            nextn = {
                { "nextn.eh_proj.weight",      2*n_embd,    n_embd      },
                { "nextn.enorm.weight",        n_embd,      1           },
                { "nextn.hnorm.weight",        n_embd,      hc          },
                { "nextn.hc_head_norm.weight", n_embd,      hc          },
                { "nextn.hc_head_down.weight", hc*n_embd,   hc_lr       },
                { "nextn.hc_head_up.weight",   hc_lr,       hc*n_embd   },
            };
        }
        for (const auto & nt : nextn) {
            ggml_tensor * t = nt.ne1 == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nt.ne0) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nt.ne0, nt.ne1);
            ggml_set_name(t, (blk_mtp + nt.name).c_str());
            float * data = (float *) t->data;
            for (int64_t i = 0; i < ggml_nelements(t); i++) {
                data[i] = 1.0f;
            }
            gguf_add_tensor(gguf, t);
        }
    };

    auto map = [&](ggml_context * ctx, ggml_tensor * t, std::vector<ggml_tensor *> & out) {
        const std::string name = t->name;
        // the scales of the MTP block are not loaded, the block is skipped
        if (v.mtp && name.rfind(blk_mtp, 0) == 0 && ends_with(name, "scale")) {
            return;
        }
        if (v.split_gate_up && name.find("ffn_gate_up_exps.weight") != std::string::npos) {
            GGML_ASSERT(t->type == GGML_TYPE_F32);
            const int64_t n_ff = t->ne[1]/2;
            ggml_tensor * gate = new_tensor(ctx, replace(name, "ffn_gate_up_exps", "ffn_gate_exps"), t->type, t, n_ff);
            ggml_tensor * up   = new_tensor(ctx, replace(name, "ffn_gate_up_exps", "ffn_up_exps"),   t->type, t, n_ff);
            for (int64_t e = 0; e < t->ne[2]; e++) {
                const char * src_e = (const char *) t->data + e*t->nb[2];
                memcpy((char *) gate->data + e*gate->nb[2], src_e,                n_ff*t->nb[1]);
                memcpy((char *) up->data   + e*up->nb[2],   src_e + n_ff*t->nb[1], n_ff*t->nb[1]);
            }
            out.push_back(to_type(ctx, gate, v.type_gate_up));
            out.push_back(to_type(ctx, up,   v.type_gate_up));
            return;
        }
        if (v.split_gate_up && name.find("ffn_gate_up_exps.") != std::string::npos) {
            // a scale of the merged tensor scales both halves
            for (const char * part : { "ffn_gate_exps", "ffn_up_exps" }) {
                ggml_tensor * s = ggml_dup_tensor(ctx, t);
                ggml_set_name(s, replace(name, "ffn_gate_up_exps", part).c_str());
                memcpy(s->data, t->data, ggml_nbytes(t));
                out.push_back(s);
            }
            return;
        }
        if (v.mixed_down && name == "blk.1.ffn_down_exps.weight") {
            out.push_back(to_type(ctx, t, v.type_down_mixed));
            return;
        }
        if (v.type_down != GGML_TYPE_F32 && ends_with(name, "ffn_down_exps.weight")) {
            out.push_back(to_type(ctx, t, v.type_down));
            return;
        }
        out.push_back(t);
    };

    rewrite_gguf(src, dst, edit, map, 64*1024*1024);
}

// LongHaul: a file-backed MoE model keeps its experts on disk and reads them into a cache on the GPU
// the logits must match the same file with its experts in the mapped file, for caches from the smallest (evictions in every layer) to one that holds all experts
static int test_longhaul(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    // a second GPU, for the layers split over two GPUs (GGML_CUDA_DEVICES=2 or GGML_METAL_DEVICES=2 emulate one)
    ggml_backend_dev_t gpu2 = get_gpu(nullptr, gpu);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    const uint32_t n_expert = 16;

    const longhaul_variant base       = { "",                         false, false, false };
    const longhaul_variant split      = { ", gate/up split",          true,  false, false };
    const longhaul_variant split_down = { ", gate/up split, F16 down", true,  true,  false };
    const longhaul_variant mtp        = { ", MTP block",              false, false, true  };
    // the lmstudio Qwen3.5-122B-A10B files: Q4_K_M has Q6_K down experts in half the layers, all files are split
    const longhaul_variant q4_k_m     = { ", Q4_K_M layout",          true,  true,  false, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, true };
    const longhaul_variant q8_0       = { ", Q8_0",                   true,  false, false, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0 };

    // type_exps: GGML_TYPE_COUNT is the default F32 experts
    // indexer_top_k: 0 keeps the fixture's, which selects all pools
    // real_ratios: the ratios of the real files (set_qwen4exp_real_ratios, set_qwen35moe_real_ratios)
    struct arch_variants {
        llm_arch                      arch;
        ggml_type                     type_exps;
        std::vector<longhaul_variant> variants;
        uint32_t                      indexer_top_k = 0;
        uint32_t                      n_expert_used = 2;
        bool                          real_ratios   = false;
        uint32_t                      n_layer_min   = 0;
        bool                          sarvam        = false;
    };
    std::vector<arch_variants> archs;
    for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
        for (const ggml_type type_exps : { GGML_TYPE_COUNT, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4 }) {
            archs.push_back({ arch, type_exps, { base } });
        }
    }
    archs.push_back({ LLM_ARCH_QWEN35MOE, GGML_TYPE_COUNT, { base, split, split_down, mtp } });
    // the qwen4exp files have separate gate and up experts, the converter merges them
    archs.push_back({ LLM_ARCH_QWEN4EXP,  GGML_TYPE_COUNT, { split, base, split_down, mtp } });
    // a top-k below the pool count, so the sparse selection runs on the ubatches the cache clamps
    archs.push_back({ LLM_ARCH_QWEN4EXP,  GGML_TYPE_COUNT, { split }, 8 });
    // the Qwen4-35B-A3B Q4_K_M layout: real ratios, 8 experts used, and the down experts of some layers in another type
    archs.push_back({ LLM_ARCH_QWEN4EXP,  GGML_TYPE_COUNT, { split, split_down }, 0, 8, true });
    // Qwen3.5-122B-A10B: 4 GDN value heads per key head, 8 experts used, K-quant experts in split files
    archs.push_back({ LLM_ARCH_QWEN35MOE, GGML_TYPE_COUNT, { q4_k_m, q8_0 }, 0, 8, true });
    // the Ling 2.0 files have separate gate and up experts
    archs.push_back({ LLM_ARCH_BAILINGMOE2, GGML_TYPE_COUNT, { split, base, split_down, mtp } });
    archs.push_back({ LLM_ARCH_BAILINGMOE2, GGML_TYPE_Q8_0,  { base } });
    // 40 cached MoE layers, for the graph size with the cache lookups
    archs.push_back({ LLM_ARCH_BAILINGMOE2, GGML_TYPE_COUNT, { split }, 0, 2, false, 41 });
    // the Sarvam-30B files have separate gate and up experts, and a down of another type
    archs.push_back({ LLM_ARCH_BAILINGMOE2, GGML_TYPE_COUNT, { split, split_down }, 0, 2, false, 0, true });

    bool all_ok = true;
    for (const arch_variants & av : archs) {
        const llm_arch  arch          = av.arch;
        const ggml_type type_exps     = av.type_exps;
        const uint32_t  n_expert_used = av.n_expert_used;
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        const std::string name = std::string(llama_arch_name(arch)) + (type_exps == GGML_TYPE_COUNT ? "" : std::string(" ") + ggml_type_name(type_exps)) +
            (av.indexer_top_k == 0 ? "" : ", top-k " + std::to_string(av.indexer_top_k)) +
            (av.real_ratios ? ", real ratios, " + std::to_string(n_expert_used) + " used" : "") +
            (av.n_layer_min == 0 ? "" : ", " + std::to_string(av.n_layer_min) + " layers") +
            (av.sarvam ? ", Sarvam" : "");
        if (gpu == nullptr) {
            LOG("LongHaul %s: SKIP (no GPU)\n", name.c_str());
            continue;
        }
        // more experts than used per token, so that the small caches evict
        auto get_gguf_ctx_longhaul = [&](uint32_t n_layer_min) {
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, n_layer_min);
            if (av.sarvam) {
                set_sarvam_shape(gguf_ctx.get());
            }
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(), n_expert);
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), n_expert_used);
            if (av.indexer_top_k != 0) {
                gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), av.indexer_top_k);
            }
            if (av.real_ratios && arch == LLM_ARCH_QWEN4EXP) {
                set_qwen4exp_real_ratios(gguf_ctx.get());
            } else if (av.real_ratios && arch == LLM_ARCH_QWEN35MOE) {
                set_qwen35moe_real_ratios(gguf_ctx.get());
            }
            if (type_exps != GGML_TYPE_COUNT) {
                // quantized experts need rows that are a multiple of the block size
                gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), 64);
                const uint32_t n_layer_ctx = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
                for (uint32_t il = 0; il < n_layer_ctx; il++) {
                    ggml_tensor t;
                    memset(&t, 0, sizeof(ggml_tensor));
                    t.type = type_exps;
                    ggml_format_name(&t, "blk.%" PRIu32 ".ffn_gate_up_exps.weight", il);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                    ggml_format_name(&t, "blk.%" PRIu32 ".ffn_down_exps.weight", il);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                }
            }
            return gguf_ctx;
        };
        gguf_context_ptr gguf_ctx = get_gguf_ctx_longhaul(av.n_layer_min);
        const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));

        // the in-memory model, the files without an F16 tensor must match it
        const std::vector<float> logits_mem = [&]() {
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            return get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        }();

        for (const longhaul_variant & v : av.variants) {
            const std::string label = name + v.name;

            // the MTP block is one more layer, of full attention like the one the MTP block of a Qwen 3.5 file has
            // the tensors of the trunk are drawn by name, so they are the same as the ones of the in-memory model
            const std::string path_saved = get_tmp_gguf_path();
            {
                gguf_context_ptr gguf_save = v.mtp ? get_gguf_ctx_longhaul(n_layer + 1) : get_gguf_ctx_longhaul(av.n_layer_min);
                if (v.mtp) {
                    // the trunk as the full attention interval of 2 gives it, then the MTP block
                    std::vector<uint32_t> recr(n_layer + 1, 0);
                    for (uint32_t il = 0; il < n_layer; il++) {
                        recr[il] = (il + 1) % 2 != 0;
                    }
                    gguf_set_arr_data(gguf_save.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_RECURRENT_LAYERS).c_str(), GGUF_TYPE_UINT32, recr.data(), recr.size());
                }
                llama_model_ptr model_cpu = get_model(gguf_save.get(), nullptr, seed, stdev, {});
                llama_model_save_with_meta(model_cpu.get(), gguf_save.get(), path_saved.c_str());
            }
            const std::string path = get_tmp_gguf_path();
            write_longhaul_variant(path_saved, path, arch, v, n_layer);
            std::filesystem::remove(path_saved);

            uint32_t n_expert_file = 0;
            const std::vector<expert_group> groups = get_expert_groups(path, arch, n_expert_file);
            GGML_ASSERT(n_expert_file == n_expert);
            GGML_ASSERT(groups.size() == (v.mixed_down ? 2u : 1u));
            const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu));
            auto cache_size = [&](int32_t n_slots) { return get_cache_size(groups, n_expert, n_expert_used, alignment, n_slots); };

            // the reference: the experts in the mapped file (cache size 0 with the test hook)
            std::vector<float> logits_ref;
            {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                bool ok = true;
                std::string detail;
                try {
                    auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu });
                    logits_ref = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                    if (v.exact()) {
                        const double nmse_val = nmse(logits_mem, logits_ref);
                        char buf[32];
                        snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                        detail = buf;
                        ok = nmse_val <= 1e-4;
                    }
                } catch (const std::exception & err) {
                    ok = false;
                    detail = err.what();
                }
                fclose(file);
                if (v.exact()) {
                    LOG("LongHaul %s, file vs. in-memory model: %s (%s)\n", label.c_str(), ok ? "OK" : "FAIL", detail.c_str());
                }
                all_ok = all_ok && ok;
                if (logits_ref.empty()) {
                    std::filesystem::remove(path);
                    continue;
                }
            }

            // n_expert_used slots cut the ubatch to 1 token, 5 slots to 2 tokens, n_expert slots hold one layer, 512 MiB all experts
            // the slots are per group, the default number of I/O threads except for the cases that name one
            struct cache_case {
                std::string     name;
                size_t          size;
                const char *    io_threads; // LLAMA_LONGHAUL_IO_THREADS, nullptr = default
                llama_lazy_mode lazy_mode = LLAMA_LAZY_MODE_AUTO;
                const char *    prefetch  = nullptr; // LLAMA_LONGHAUL_PREFETCH, nullptr = default
            };
            const size_t size_min = cache_size(n_expert_used);
            // 5 slots for 2 experts used, at most one layer less one slot
            const int32_t n_slots_mid = std::min<int32_t>(2*n_expert_used + 1, n_expert - 1);
            std::vector<cache_case> cases = {
                { std::to_string(n_expert_used) + " slots", size_min,                 nullptr },
                { std::to_string(n_slots_mid) + " slots",   cache_size(n_slots_mid),  nullptr },
                { std::to_string(n_expert) + " slots",      cache_size(n_expert), nullptr },
                { "512 MiB",                                512ull*1024*1024,     nullptr },
            };
            if (&v == &av.variants.front()) {
                cases.push_back({ std::to_string(n_expert_used) + " slots, 1 I/O thread", size_min, "1" });
                cases.push_back({ std::to_string(n_expert) + " slots, 16 I/O threads", cache_size(n_expert), "16" });
                cases.push_back({ std::to_string(n_slots_mid) + " slots, prefetch off", cache_size(n_slots_mid), nullptr, LLAMA_LAZY_MODE_AUTO, "0" });
                if (arch == LLM_ARCH_QWEN4EXP) {
                    // the PLE table read on demand from the same mapping as the experts
                    cases.push_back({ std::to_string(n_expert_used) + " slots, lazy PLE", size_min, nullptr, LLAMA_LAZY_MODE_ON });
                }
            }
            for (const cache_case & cc : cases) {
                const uint32_t n_ubatch_exp = get_expected_ubatch(groups, n_expert, n_expert_used, alignment, cc.size);

                set_env("LLAMA_LONGHAUL_IO_THREADS", cc.io_threads);
                set_env("LLAMA_LONGHAUL_PREFETCH", cc.prefetch);
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                bool ok = true;
                std::string detail;
                try {
                    auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu }, LLAMA_SPLIT_MODE_LAYER, nullptr, cc.size, {}, nullptr, 0, nullptr, LLAMA_TP_ATTN_SPLIT, cc.lazy_mode);
                    const uint32_t n_ubatch = llama_n_ubatch(model_and_ctx.second.get());
                    if (n_ubatch != n_ubatch_exp) {
                        ok = false;
                        detail = "n_ubatch = " + std::to_string(n_ubatch) + ", expected " + std::to_string(n_ubatch_exp);
                    }
                    const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                    const double nmse_val = nmse(logits_ref, logits);
                    char buf[32];
                    snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                    detail += detail.empty() ? buf : std::string(", ") + buf;
                    ok = ok && nmse_val <= 1e-4;
                } catch (const std::exception & err) {
                    ok = false;
                    detail = err.what();
                }
                fclose(file);
                set_env("LLAMA_LONGHAUL_IO_THREADS", nullptr);
                set_env("LLAMA_LONGHAUL_PREFETCH", nullptr);
                LOG("LongHaul %s, cache %s: %s (%s)\n", label.c_str(), cc.name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
                all_ok = all_ok && ok;
            }

            if (v.split_files) {
                all_ok = test_longhaul_splits(label, path, seed, stdev, gpu, cache_size(n_slots_mid), tokens, logits_ref) && all_ok;
            }

            if (gpu2 != nullptr) {
                all_ok = test_longhaul_two_gpus(label, path, seed, stdev, gpu, gpu2, cache_size(n_slots_mid), tokens, logits_ref) && all_ok;
                all_ok = test_longhaul_expert_split(label, path, seed, stdev, gpu, gpu2, cache_size(n_slots_mid), size_min, tokens, logits_ref) && all_ok;
            }
            all_ok = test_longhaul_ram(label, path, seed, stdev, gpu, gpu2, size_min, cache_size(n_slots_mid), tokens, logits_ref) && all_ok;

            // a cache that cannot hold the experts of one token, no cache without the test hook, and no GPU are errors
            if (&v == &av.variants.front() && type_exps == GGML_TYPE_COUNT) {
                struct error_case {
                    const char *                    name;
                    size_t                          size;
                    std::vector<ggml_backend_dev_t> devs;
                };
                std::vector<error_case> errors = {
                    { "cache too small", size_min - 1,         { gpu } },
                    { "no cache",        0,                    { gpu } },
                    { "no GPU",          cache_size(n_expert), {} },
                };
                set_longhaul_resident(false);
                for (const error_case & ec : errors) {
                    FILE * file = fopen(path.c_str(), "rb");
                    GGML_ASSERT(file != nullptr);
                    bool failed = false;
                    try {
                        get_model_and_ctx(nullptr, file, seed, stdev, ec.devs, LLAMA_SPLIT_MODE_LAYER, nullptr, ec.size);
                    } catch (const std::exception &) {
                        failed = true;
                    }
                    fclose(file);
                    LOG("LongHaul %s, %s: %s\n", label.c_str(), ec.name, failed ? "OK" : "FAIL (no error)");
                    all_ok = all_ok && failed;
                }
                set_longhaul_resident(true);
            }

            std::filesystem::remove(path);
        }
    }
    return all_ok ? 0 : 1;
}

// a GGUF file with its tensor data in memory
struct gguf_file {
    gguf_context_ptr gguf;
    ggml_context_ptr ctx;

    explicit gguf_file(const std::string & path) {
        ggml_context * ctx_data = nullptr;
        gguf_init_params params = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_data };
        gguf.reset(gguf_init_from_file(path.c_str(), params));
        ctx.reset(ctx_data);
        GGML_ASSERT(gguf && ctx);
    }

    // the model tensors, ctx also holds the data blob
    std::vector<ggml_tensor *> tensors() const {
        std::vector<ggml_tensor *> ret;
        for (int64_t i = 0; i < gguf_get_n_tensors(gguf.get()); i++) {
            ret.push_back(ggml_get_tensor(ctx.get(), gguf_get_tensor_name(gguf.get(), i)));
        }
        return ret;
    }
};

// adds a NextN (MTP) layer to a saved bailingmoe3 or glm5-next model, as the converter writes it: the weights of block il_src copied
// to block il_dst, and the NextN tensors (the fixture skips the layer, the saved model only has its optional KV scales)
// the glm5-next NextN layer has no mHC tensors and ends with nextn.shared_head_norm
static void add_nextn_layer(const std::string & path, uint32_t il_src, uint32_t il_dst, int64_t n_embd, llm_arch arch) {
    const bool glm = arch == LLM_ARCH_GLM5_NEXT;
    gguf_file in(path);
    gguf_context_ptr out(gguf_init_empty());
    gguf_set_kv(out.get(), in.gguf.get());

    const std::string prefix_src = "blk." + std::to_string(il_src) + ".";
    const std::string prefix_dst = "blk." + std::to_string(il_dst) + ".";

    size_t size = 4*ggml_tensor_overhead() + 8*n_embd*n_embd*sizeof(float);
    for (ggml_tensor * t : in.tensors()) {
        size += ggml_tensor_overhead() + ggml_nbytes(t);
    }
    ggml_init_params params = { /*.mem_size =*/ size, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false };
    ggml_context_ptr ctx(ggml_init(params));

    for (ggml_tensor * t : in.tensors()) {
        gguf_add_tensor(out.get(), t);
        const std::string name = ggml_get_name(t);
        const bool weight = name.size() > 7 && (name.compare(name.size() - 7, 7, ".weight") == 0 || name.compare(name.size() - 5, 5, ".bias") == 0);
        const bool hc = name.find(".hc_") != std::string::npos;
        if (name.rfind(prefix_src, 0) == 0 && weight && !(glm && hc)) {
            ggml_tensor * copy = ggml_dup_tensor(ctx.get(), t);
            memcpy(copy->data, t->data, ggml_nbytes(t));
            ggml_set_name(copy, (prefix_dst + name.substr(prefix_src.size())).c_str());
            gguf_add_tensor(out.get(), copy);
        }
    }
    for (const char * name : { "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", glm ? "nextn.shared_head_norm.weight" : "layer_output_norm.weight" }) {
        const bool proj = strcmp(name, "nextn.eh_proj.weight") == 0;
        ggml_tensor * t = proj ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 2*n_embd, n_embd) : ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n_embd);
        memset(t->data, 0, ggml_nbytes(t));
        ggml_set_name(t, (prefix_dst + name).c_str());
        gguf_add_tensor(out.get(), t);
    }
    GGML_ASSERT(gguf_write_to_file(out.get(), path.c_str(), false));
}

// writes a model as 2 split files, the tensors alternate between the files, so the experts of a layer are in both
static std::vector<std::string> write_splits(const std::string & path) {
    gguf_file in(path);
    const uint16_t n_split = 2;
    std::vector<gguf_context_ptr> outs;
    std::vector<std::string> paths;
    for (uint16_t i = 0; i < n_split; i++) {
        char split_path[512];
        llama_split_path(split_path, sizeof(split_path), path.c_str(), i, n_split);
        paths.emplace_back(split_path);
        outs.emplace_back(gguf_init_empty());
        if (i == 0) {
            gguf_set_kv(outs[i].get(), in.gguf.get());
        }
        gguf_set_val_u16(outs[i].get(), "split.no",            i);
        gguf_set_val_u16(outs[i].get(), "split.count",         n_split);
        gguf_set_val_i32(outs[i].get(), "split.tensors.count", gguf_get_n_tensors(in.gguf.get()));
    }
    size_t it = 0;
    for (ggml_tensor * t : in.tensors()) {
        gguf_add_tensor(outs[it++ % n_split].get(), t);
    }
    for (uint16_t i = 0; i < n_split; i++) {
        GGML_ASSERT(gguf_write_to_file(outs[i].get(), paths[i].c_str(), false));
    }
    return paths;
}

// the model of path as 2 split files, the experts are read from both files
static bool test_longhaul_splits(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, const size_t cache_size, const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    const std::vector<std::string> splits = write_splits(path);
    bool ok = true;
    std::string detail;
    try {
        auto model_and_ctx = get_model_and_ctx(nullptr, nullptr, seed, stdev, { gpu }, LLAMA_SPLIT_MODE_LAYER, nullptr, cache_size, splits);
        const double nmse_val = nmse(logits_ref, get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens));
        char buf[32];
        snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
        detail = buf;
        ok = nmse_val <= 1e-4;
    } catch (const std::exception & err) {
        ok = false;
        detail = err.what();
    }
    for (const std::string & p : splits) {
        std::filesystem::remove(p);
    }
    LOG("LongHaul %s, 2 split files: %s (%s)\n", label.c_str(), ok ? "OK" : "FAIL", detail.c_str());
    return ok;
}

// decodes a prompt of n_prompt tokens, then the rest in batches of 1 to 3 tokens
static std::vector<float> get_logits_steps(llama_model * model, llama_context * lctx, const std::vector<llama_token> & tokens, uint32_t n_prompt) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_tokens = tokens.size();
    llama_memory_clear(llama_get_memory(lctx), true);
    common_batch batch(lctx);

    std::vector<float> ret;
    ret.reserve(n_tokens*n_vocab);
    uint32_t n_step = 1;
    for (uint32_t i0 = 0; i0 < n_tokens; ) {
        const uint32_t i1 = std::min(n_tokens, i0 == 0 ? n_prompt : i0 + n_step);
        n_step = n_step % 3 + 1;
        batch.clear();
        for (uint32_t pos = i0; pos < i1; pos++) {
            batch.add(tokens[pos], pos, 0, true);
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode batch");
        }
        for (uint32_t i = 0; i < i1 - i0; i++) {
            const float * logits_ith = llama_get_logits_ith(lctx, i);
            ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
        }
        i0 = i1;
    }
    return ret;
}

// LongHaul with bailingmoe3: a dense lead layer, separate gate, up and down experts, a NextN layer that stays on disk,
// files with two expert layouts and split files; the logits must match the in-memory model, also when decoding in small batches
// the measured shares of the devices in the stats at exit, see llama_moe_cache::impl::log_stats
static std::vector<double> get_measured_shares(const std::string & log) {
    std::vector<double> res;
    for (size_t pos = log.find(": share target "); pos != std::string::npos; pos = log.find(": share target ", pos + 1)) {
        double target   = 0.0;
        double measured = 0.0;
        if (sscanf(log.c_str() + pos, ": share target %lf%%, measured %lf%%", &target, &measured) == 2) {
            res.push_back(measured);
        }
    }
    return res;
}

// LongHaul with the expert split over two GPUs: all layers on one GPU, the experts of every layer split by the shares
// size_dev holds a few slots of every group, size_min the experts of one token on one GPU
static bool test_longhaul_expert_split(const std::string & label, const std::string & path, const size_t seed, const float stdev,
        ggml_backend_dev_t gpu, ggml_backend_dev_t gpu2, const size_t size_dev, const size_t size_min,
        const std::vector<llama_token> & tokens, const std::vector<float> & logits_ref) {
    if (!supports_expert_split(gpu) || !supports_expert_split(gpu2)) {
        LOG("LongHaul %s, expert split: SKIP (needs Metal or RPC devices)\n", label.c_str());
        return true;
    }
    struct expert_case {
        const char *        name;
        float               ts[2];
        int32_t             main_gpu;
        size_t              size;
        std::vector<size_t> sizes; // per device, empty: none
        bool                fails;
        bool                rebalance = false; // move experts toward the shares at every graph, off in the other cases
        bool                check_splits = false; // the scheduler splits let the devices compute at the same time
    };
    const expert_case cases[] = {
        { "50/50, layers on GPU 2",           { 1.0f, 1.0f }, 1, 2*size_dev,       {},           false },
        { "30/70, layers on GPU 1",           { 3.0f, 7.0f }, 0, 4*size_dev,       {},           false, false, true },
        { "100/0, layers on GPU 2",           { 1.0f, 0.0f }, 1, size_dev,         {},           false },
        { "0/100, layers on GPU 2",           { 0.0f, 1.0f }, 1, size_dev,         {},           false },
        { "50/50, 512 MiB",                   { 1.0f, 1.0f }, 1, 512ull*1024*1024, {},           false },
        { "50/50, smallest cache on GPU 1",   { 1.0f, 1.0f }, 1, size_dev,         { size_min, 0 }, false },
        { "50/50, too small cache on GPU 1",  { 1.0f, 1.0f }, 1, size_dev,         { size_min - 1, 0 }, true },
        { "30/70, rebalanced",                { 3.0f, 7.0f }, 0, 4*size_dev,       {},           false, true },
        { "30/70, rebalanced, smallest cache on GPU 1", { 3.0f, 7.0f }, 1, size_dev, { size_min, 0 }, false, true },
    };
    bool all_ok = true;
    for (const expert_case & ec : cases) {
        std::string log;
        ggml_log_callback log_cb;
        void * log_ud;
        llama_log_get(&log_cb, &log_ud);
        llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);

        FILE * file = fopen(path.c_str(), "rb");
        GGML_ASSERT(file != nullptr);
        bool ok = true;
        bool failed = false;
        std::string detail;
        // read when the context is created
        setenv("LLAMA_EXPERT_SHARE_REBALANCE", ec.rebalance ? "1" : "0", 1);
        if (ec.rebalance) {
            setenv("LLAMA_EXPERT_SHARE_REBALANCE_INTERVAL", "1", 1);
        }
        if (ec.check_splits) {
            setenv("GGML_SCHED_DEBUG", "1", 1); // the splits of each graph in the log
        }
        try {
            auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu, gpu2 }, LLAMA_SPLIT_MODE_EXPERT, nullptr, ec.size, {}, ec.ts,
                ec.main_gpu, ec.sizes.empty() ? nullptr : ec.sizes.data());
            const llama_model * model = model_and_ctx.first.get();

            // all layers, and so the KV cache, on main_gpu
            ggml_backend_dev_t home = ec.main_gpu == 0 ? gpu : gpu2;
            for (int32_t il = 0; il < llama_model_n_layer(model); il++) {
                if (llama_model_dev_layer(model, il) != home) {
                    ok = false;
                    detail = "layer " + std::to_string(il) + " is not on main_gpu, ";
                    break;
                }
            }

            const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
            // also decode and small batches after a prompt
            const std::vector<float> logits_steps = get_logits_steps(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens, 100);
            const double nmse_val = std::max(nmse(logits_ref, logits), nmse(logits_ref, logits_steps));
            // per token, so that a wrong expert in a few tokens shows up (e.g. a slot that a move left to the old device)
            const size_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
            const double nmse_row = std::max(nmse_max_row(logits_ref, logits, n_vocab), nmse_max_row(logits_ref, logits_steps, n_vocab));
            char buf[64];
            snprintf(buf, sizeof(buf), "NMSE %.2e, per token at most %.2e", nmse_val, nmse_row);
            detail += buf;
            // the same backend as the reference, only the order of the sums differs: tighter than across backends, so that
            // rows of skipped experts that are not zeroed show up
            ok = ok && nmse_val <= 1e-5 && nmse_row <= 1e-5;
        } catch (const std::exception & err) {
            failed = true;
            detail = err.what();
        }
        fclose(file);
        llama_log_set(log_cb, log_ud);
        unsetenv("LLAMA_EXPERT_SHARE_REBALANCE");
        unsetenv("LLAMA_EXPERT_SHARE_REBALANCE_INTERVAL");
        unsetenv("GGML_SCHED_DEBUG");

        // the reason of a failed load is in the log
        if (failed) {
            const size_t pos = std::min(log.find("error"), log.find("failed to initialize"));
            if (pos != std::string::npos) {
                const size_t bol = log.rfind('\n', pos);
                const size_t eol = log.find('\n', pos);
                detail += ": " + log.substr(bol == std::string::npos ? 0 : bol + 1, eol == std::string::npos ? std::string::npos : eol - (bol == std::string::npos ? 0 : bol + 1));
            }
        }
        if (ec.fails) {
            ok = failed && log.find("is too small") != std::string::npos;
            detail = failed ? detail : "no error";
        } else if (failed) {
            ok = false;
        } else {
            // every device with a share computed some of the selected experts
            const std::vector<double> measured = get_measured_shares(log);
            const size_t n_shared = (ec.ts[0] > 0.0f) + (ec.ts[1] > 0.0f);
            const bool all_used = measured.size() == n_shared && std::all_of(measured.begin(), measured.end(), [](double m) { return m > 0.0; });
            if (!all_used) {
                ok = false;
                detail += ", " + std::to_string(measured.size()) + " devices computed experts, expected " + std::to_string(n_shared);
            }
            for (double m : measured) {
                char buf[32];
                snprintf(buf, sizeof(buf), ", %.1f%%", m);
                detail += buf;
            }
            // without the rebalance no expert moves
            size_t n_moved = 0;
            for (size_t pos = log.find(", moved in "); pos != std::string::npos; pos = log.find(", moved in ", pos + 1)) {
                size_t in = 0;
                if (sscanf(log.c_str() + pos, ", moved in %zu", &in) == 1) {
                    n_moved += in;
                }
            }
            detail += ", " + std::to_string(n_moved) + " moved";
            if (!ec.rebalance && n_moved > 0) {
                ok = false;
            }
            // a split that copies a slot map copies nothing else: the sums of the other devices are copied in a later split, so
            // the home device queues its own experts before it waits for them
            if (ec.check_splits) {
                size_t n_lookup = 0;
                size_t n_bad    = 0;
                for (size_t pos = log.find("## SPLIT #"); pos != std::string::npos; pos = log.find("## SPLIT #", pos + 1)) {
                    const std::string line = log.substr(pos, log.find('\n', pos) - pos);
                    if (line.find("moe_cache.slot_map") != std::string::npos) {
                        n_lookup++;
                        n_bad += line.find(" # 1 inputs") == std::string::npos;
                    }
                }
                detail += ", " + std::to_string(n_lookup) + " lookup splits";
                if (n_lookup == 0 || n_bad > 0) {
                    ok = false;
                    detail += " (" + std::to_string(n_bad) + " also copy other inputs)";
                }
            }
        }
        LOG("LongHaul %s, expert split, %s: %s (%s)\n", label.c_str(), ec.name, ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }
    return all_ok;
}

// LongHaul for the archs whose file carries a NextN (MTP) layer that the model loads and skips (bailingmoe3, glm5-next)
static int test_longhaul_nextn(const llm_arch arch, const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    ggml_backend_dev_t gpu2 = get_gpu(nullptr, gpu);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    // more experts than used per token, so that the small caches evict
    const uint32_t n_expert      = 16;
    const uint32_t n_expert_used = 2;

    struct variant {
        ggml_type type_exps;   // GGML_TYPE_COUNT: the default F32 experts
        uint32_t  n_layer_min;
        bool      mixed;       // the last layer keeps F32 experts, a group of its own in the cache
    };
    // a dense lead layer and 3 MoE layers (bailingmoe3: MLA, KDA, MLA, glm5-next: DSA, KDA, DSA on a shared selection)
    std::vector<variant> variants;
    for (const ggml_type type_exps : { GGML_TYPE_COUNT, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4 }) {
        variants.push_back({ type_exps, 4, type_exps != GGML_TYPE_COUNT });
    }
    // 40 cached MoE layers, for the graph size with the cache lookups
    variants.push_back({ GGML_TYPE_COUNT, 41, false });

    bool all_ok = true;
    for (const variant & v : variants) {
        const ggml_type type_exps = v.type_exps;
        std::string name = std::string(llama_arch_name(arch)) + (type_exps == GGML_TYPE_COUNT ? "" : std::string(" ") + ggml_type_name(type_exps));
        if (v.mixed) {
            name += " + F32";
        }
        if (v.n_layer_min > 4) {
            name += " " + std::to_string(v.n_layer_min) + " layers";
        }
        if (gpu == nullptr) {
            LOG("LongHaul %s: SKIP (no GPU)\n", name.c_str());
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, v.n_layer_min);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(),      n_expert);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), n_expert_used);

        const uint32_t n_block = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
        const uint32_t n_layer = n_block - 1; // without the NextN layer

        if (type_exps != GGML_TYPE_COUNT) {
            // quantized experts need rows that are a multiple of the block size
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), 64);
            for (uint32_t il = 0; il < n_layer; il++) {
                if (v.mixed && il == n_layer - 1) {
                    continue;
                }
                for (const char * e : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
                    ggml_tensor t;
                    memset(&t, 0, sizeof(ggml_tensor));
                    t.type = type_exps;
                    ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, e);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                }
            }
        }

        const std::string path = get_tmp_gguf_path();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }
        // blk.1 is an MLA (DSA) MoE layer, as the NextN layer of Ling 3 and GLM-5.3-Flash
        const uint32_t n_embd = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EMBEDDING_LENGTH).c_str()));
        add_nextn_layer(path, 1, n_layer, n_embd, arch);

        uint32_t n_expert_file = 0;
        const std::vector<expert_group> groups = get_expert_groups(path, arch, n_expert_file);
        GGML_ASSERT(n_expert_file == n_expert);
        GGML_ASSERT(groups.size() == (v.mixed ? 2u : 1u));
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu));
        auto cache_size = [&](int32_t n_slots) { return get_cache_size(groups, n_expert, n_expert_used, alignment, n_slots); };
        auto reserve    = [&](uint32_t n_ubatch) { return get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch); };

        const std::vector<float> logits_ref = [&]() {
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            return get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        }();

        // 2 experts used per token: 2 and 5 slots cut the ubatch to 1 and 2 tokens, 16 slots hold one layer, 512 MiB all experts
        // the default number of I/O threads, except for the cases that name one
        struct cache_case {
            const char * name;
            size_t       size;
            const char * io_threads; // LLAMA_LONGHAUL_IO_THREADS, nullptr = default
        };
        std::vector<cache_case> cases;
        if (v.mixed) {
            // a group of one layer gets the slots of the ubatch as the others, the smallest cache holds one token in each
            cases = {
                { "reserve(1)",     reserve(1),       nullptr },
                { "2 x reserve(4)", 2*reserve(4),     nullptr },
                { "512 MiB",        512ull*1024*1024, nullptr },
            };
            GGML_ASSERT(get_expected_ubatch(groups, n_expert, n_expert_used, alignment, reserve(1)) == 1);
            GGML_ASSERT(get_expected_ubatch(groups, n_expert, n_expert_used, alignment, 2*reserve(4)) >= 4);
        } else if (v.n_layer_min > 4) {
            cases = {
                { "5 slots", cache_size(5),    nullptr },
                { "512 MiB", 512ull*1024*1024, nullptr },
            };
        } else {
            cases = {
                { "2 slots",                  cache_size(2),    nullptr },
                { "2 slots, 1 I/O thread",    cache_size(2),    "1"     },
                { "5 slots",                  cache_size(5),    nullptr },
                { "16 slots",                 cache_size(16),   nullptr },
                { "16 slots, 16 I/O threads", cache_size(16),   "16"    },
                { "512 MiB",                  512ull*1024*1024, nullptr },
            };
        }
        for (const cache_case & cc : cases) {
            const uint32_t n_ubatch_exp = get_expected_ubatch(groups, n_expert, n_expert_used, alignment, cc.size);
            set_env("LLAMA_LONGHAUL_IO_THREADS", cc.io_threads);
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool ok = true;
            std::string detail;
            try {
                auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu }, LLAMA_SPLIT_MODE_LAYER, nullptr, cc.size);
                const uint32_t n_ubatch = llama_n_ubatch(model_and_ctx.second.get());
                if (n_ubatch != n_ubatch_exp) {
                    ok = false;
                    detail = "n_ubatch = " + std::to_string(n_ubatch) + ", expected " + std::to_string(n_ubatch_exp);
                }
                const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                // also decode and small batches after a prompt
                const double nmse_val = std::max(nmse(logits_ref, logits),
                    nmse(logits_ref, get_logits_steps(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens, 100)));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail += detail.empty() ? buf : std::string(", ") + buf;
                ok = ok && nmse_val <= 1e-4;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            set_env("LLAMA_LONGHAUL_IO_THREADS", nullptr);
            LOG("LongHaul %s, cache %s: %s (%s)\n", name.c_str(), cc.name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (gpu2 != nullptr) {
            all_ok = test_longhaul_two_gpus(name, path, seed, stdev, gpu, gpu2, v.mixed ? reserve(2) : cache_size(5), tokens, logits_ref) && all_ok;
            all_ok = test_longhaul_expert_split(name, path, seed, stdev, gpu, gpu2, v.mixed ? reserve(2) : cache_size(5), reserve(1), tokens, logits_ref) && all_ok;
        }

        if (v.mixed) {
            // below the reserve of one token, the error names the smallest cache
            std::string log;
            ggml_log_callback log_cb;
            void * log_ud;
            llama_log_get(&log_cb, &log_ud);
            llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool failed = false;
            try {
                get_model_and_ctx(nullptr, file, seed, stdev, { gpu }, LLAMA_SPLIT_MODE_LAYER, nullptr, reserve(1) - 1);
            } catch (const std::exception &) {
                failed = true;
            }
            fclose(file);
            llama_log_set(log_cb, log_ud);
            char min_str[64];
            snprintf(min_str, sizeof(min_str), "use at least %.0f MiB", std::ceil(reserve(1)/1024.0/1024.0));
            const bool ok = failed && log.find(min_str) != std::string::npos;
            LOG("LongHaul %s, cache below reserve(1): %s\n", name.c_str(), ok ? "OK" : "FAIL (no error or no minimum)");
            all_ok = all_ok && ok;
        }

        if (type_exps != GGML_TYPE_COUNT || v.n_layer_min > 4) {
            std::filesystem::remove(path);
            continue;
        }

        all_ok = test_longhaul_splits(name, path, seed, stdev, gpu, cache_size(5), tokens, logits_ref) && all_ok;

        // a cache that cannot hold the experts of one token, no cache without the test hook and no GPU are errors
        struct error_case {
            const char *                    name;
            size_t                          size;
            std::vector<ggml_backend_dev_t> devs;
        };
        std::vector<error_case> errors = {
            { "cache too small", cache_size(n_expert_used) - 1, { gpu } },
            { "no cache",        0,                             { gpu } },
            { "no GPU",          cache_size(n_expert),          {} },
        };
        set_longhaul_resident(false);
        for (const error_case & ec : errors) {
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool failed = false;
            try {
                get_model_and_ctx(nullptr, file, seed, stdev, ec.devs, LLAMA_SPLIT_MODE_LAYER, nullptr, ec.size);
            } catch (const std::exception &) {
                failed = true;
            }
            fclose(file);
            LOG("LongHaul %s, %s: %s\n", name.c_str(), ec.name, failed ? "OK" : "FAIL (no error)");
            all_ok = all_ok && failed;
        }
        set_longhaul_resident(true);

        std::filesystem::remove(path);
    }
    return all_ok ? 0 : 1;
}

// the qwen4exp weight pairs that read the same input, and the merged tensor the converter writes for them: the a rows, then the b rows
static const struct { const char * a; const char * b; const char * merged; } QWEN4EXP_MERGES[] = {
    { "attn_qkv",     "attn_gate",      "attn_qkv_gate"       },
    { "ssm_beta",     "ssm_alpha",      "ssm_beta_alpha"      },
    { "hc_attn_down", "hc_attn_inject", "hc_attn_down_inject" },
    { "hc_ffn_down",  "hc_ffn_inject",  "hc_ffn_down_inject"  },
};

// splits "blk.N.base.suffix" into "blk.N.", "base" and "suffix", false for other names
static bool split_blk_name(const std::string & name, std::string & prefix, std::string & base, std::string & suffix) {
    if (name.rfind("blk.", 0) != 0) {
        return false;
    }
    const size_t p0 = name.find('.', 4);
    const size_t p1 = p0 == std::string::npos ? p0 : name.find('.', p0 + 1);
    if (p1 == std::string::npos) {
        return false;
    }
    prefix = name.substr(0, p0 + 1);
    base   = name.substr(p0 + 1, p1 - p0 - 1);
    suffix = name.substr(p1 + 1);
    return true;
}

// a qwen4exp file without the scales of the weight pairs, as the merged form cannot keep a scale per half
// merge: each pair as its merged tensor
static void write_qwen4exp_pairs(const std::string & src, const std::string & dst, bool merge) {
    gguf_file in(src);
    auto edit = [](gguf_context *, ggml_context *) {};
    auto map = [&](ggml_context * ctx, ggml_tensor * t, std::vector<ggml_tensor *> & out) {
        std::string prefix;
        std::string base;
        std::string suffix;
        if (!split_blk_name(t->name, prefix, base, suffix)) {
            out.push_back(t);
            return;
        }
        for (const auto & m : QWEN4EXP_MERGES) {
            if (base != m.a && base != m.b) {
                continue;
            }
            if (suffix != "weight") {
                return;
            }
            if (!merge) {
                out.push_back(t);
                return;
            }
            if (base == m.b) {
                return; // written with a
            }
            const ggml_tensor * b = ggml_get_tensor(in.ctx.get(), (prefix + m.b + ".weight").c_str());
            GGML_ASSERT(b != nullptr && b->type == t->type && b->ne[0] == t->ne[0] && ggml_is_contiguous(t) && ggml_is_contiguous(b));
            GGML_ASSERT(ggml_n_dims(t) == 2 && ggml_n_dims(b) == 2);
            ggml_tensor * merged = ggml_new_tensor_2d(ctx, t->type, t->ne[0], t->ne[1] + b->ne[1]);
            ggml_set_name(merged, (prefix + m.merged + ".weight").c_str());
            memcpy(merged->data, t->data, ggml_nbytes(t));
            memcpy((char *) merged->data + ggml_nbytes(t), b->data, ggml_nbytes(b));
            out.push_back(merged);
            return;
        }
        out.push_back(t);
    };
    rewrite_gguf(src, dst, edit, map);
}

// the model loads the PLE conv kernel as [kern, 1, hc_dim], the converter writes it as [kern, hc_dim] in the file type (BF16 in the real files)
static void write_qwen4exp_conv_2d(const std::string & src, const std::string & dst, ggml_type type) {
    auto edit = [](gguf_context *, ggml_context *) {};
    auto map = [&](ggml_context * ctx, ggml_tensor * t, std::vector<ggml_tensor *> & out) {
        if (!ends_with(t->name, "ple_conv1d.weight")) {
            out.push_back(t);
            return;
        }
        GGML_ASSERT(t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && ggml_n_dims(t) == 3 && t->ne[1] == 1);
        ggml_tensor * r = ggml_new_tensor_2d(ctx, type, t->ne[0], t->ne[2]);
        ggml_set_name(r, t->name);
        const float * src_data = (const float *) t->data;
        switch (type) {
            case GGML_TYPE_F32:  memcpy(r->data, src_data, ggml_nbytes(t)); break;
            case GGML_TYPE_BF16: ggml_fp32_to_bf16_row(src_data, (ggml_bf16_t *) r->data, ggml_nelements(t)); break;
            default: GGML_ABORT("unsupported type");
        }
        out.push_back(r);
    };
    rewrite_gguf(src, dst, edit, map);
}

// writes a model as 2 split files with the PLE table alone in the second one, and the table again as an unnumbered file (ple_path)
static std::vector<std::string> write_ple_splits(const std::string & path, const std::string & ple_path) {
    gguf_file in(path);
    const uint16_t n_split = 2;
    std::vector<gguf_context_ptr> outs;
    std::vector<std::string> paths;
    for (uint16_t i = 0; i < n_split; i++) {
        char split_path[512];
        llama_split_path(split_path, sizeof(split_path), path.c_str(), i, n_split);
        paths.emplace_back(split_path);
        outs.emplace_back(gguf_init_empty());
        if (i == 0) {
            gguf_set_kv(outs[i].get(), in.gguf.get());
        }
        gguf_set_val_u16(outs[i].get(), "split.no",            i);
        gguf_set_val_u16(outs[i].get(), "split.count",         n_split);
        gguf_set_val_i32(outs[i].get(), "split.tensors.count", gguf_get_n_tensors(in.gguf.get()));
    }
    gguf_context_ptr ple(gguf_init_empty());
    for (ggml_tensor * t : in.tensors()) {
        const bool is_ple = strcmp(t->name, "per_layer_token_embd.weight") == 0;
        gguf_add_tensor(outs[is_ple ? 1 : 0].get(), t);
        if (is_ple) {
            gguf_add_tensor(ple.get(), t);
        }
    }
    for (uint16_t i = 0; i < n_split; i++) {
        GGML_ASSERT(gguf_write_to_file(outs[i].get(), paths[i].c_str(), false));
    }
    GGML_ASSERT(gguf_write_to_file(ple.get(), ple_path.c_str(), false));
    return paths;
}

// qwen4exp: the file forms and load paths of the model must give the same logits, and a small indexer top-k must not depend on the ubatch split
static int test_qwen4exp(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    std::vector<ggml_backend_dev_t> devs;
    if (ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr)) {
        devs.push_back(gpu);
    }
    const std::string dev_name = devs.empty() ? "CPU" : ggml_backend_dev_name(devs[0]);
    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    bool all_ok = true;
    auto report = [&](const char * name, const std::vector<float> & ref, const std::function<std::vector<float>()> & get) {
        bool ok = true;
        std::string detail;
        try {
            const double nmse_val = nmse(ref, get());
            char buf[32];
            snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
            detail = buf;
            ok = nmse_val <= 1e-4;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("qwen4exp %s (%s): %s (%s)\n", name, dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    };
    auto logits_file = [&](const std::string & path, llama_lazy_mode lazy_mode) {
        FILE * file = fopen(path.c_str(), "rb");
        GGML_ASSERT(file != nullptr);
        std::vector<float> res;
        try {
            auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, 0, {}, nullptr, 0, nullptr, LLAMA_TP_ATTN_SPLIT, lazy_mode);
            res = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        } catch (...) {
            fclose(file);
            throw;
        }
        fclose(file);
        return res;
    };

    // the files: separate pairs (the reference), merged pairs, and the PLE table in its own file
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    const std::string path_saved = get_tmp_gguf_path();
    {
        llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path_saved.c_str());
    }
    const std::string path_sep    = get_tmp_gguf_path();
    const std::string path_merged = get_tmp_gguf_path();
    const std::string path_ple    = get_tmp_gguf_path();
    write_qwen4exp_pairs(path_saved, path_sep,    false);
    write_qwen4exp_pairs(path_saved, path_merged, true);
    std::filesystem::remove(path_saved);
    const std::vector<std::string> splits = write_ple_splits(path_sep, path_ple);
    const std::string path_conv_f32  = get_tmp_gguf_path();
    const std::string path_conv_bf16 = get_tmp_gguf_path();
    write_qwen4exp_conv_2d(path_sep, path_conv_f32,  GGML_TYPE_F32);
    write_qwen4exp_conv_2d(path_sep, path_conv_bf16, GGML_TYPE_BF16);

    std::vector<float> logits_ref;
    try {
        logits_ref = logits_file(path_sep, LLAMA_LAZY_MODE_OFF);
    } catch (const std::exception & err) {
        LOG("qwen4exp reference (%s): FAIL (%s)\n", dev_name.c_str(), err.what());
        all_ok = false;
    }
    if (!logits_ref.empty()) {
        report("merged weights",  logits_ref, [&]() { return logits_file(path_merged, LLAMA_LAZY_MODE_OFF); });
        report("2D PLE conv kernel",      logits_ref, [&]() { return logits_file(path_conv_f32,  LLAMA_LAZY_MODE_OFF); });
        report("2D BF16 PLE conv kernel", logits_ref, [&]() { return logits_file(path_conv_bf16, LLAMA_LAZY_MODE_OFF); });
        report("lazy PLE table",  logits_ref, [&]() { return logits_file(path_sep,    LLAMA_LAZY_MODE_ON);  });
        auto logits_splits = [&](const std::vector<std::string> & paths) {
            auto model_and_ctx = get_model_and_ctx(nullptr, nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, 0, paths, nullptr, 0, nullptr, LLAMA_TP_ATTN_SPLIT, LLAMA_LAZY_MODE_ON);
            return get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        };
        report("PLE table in split 2",            logits_ref, [&]() { return logits_splits(splits); });
        report("external PLE table",              logits_ref, [&]() { return logits_splits({ splits[0], splits[1], path_ple }); });
        std::filesystem::remove(splits[1]);
        report("external PLE table, no split 2",  logits_ref, [&]() { return logits_splits({ splits[0], path_ple }); });
    }
    for (const std::string & path : { path_sep, path_merged, path_ple, splits[0], splits[1], path_conv_f32, path_conv_bf16 }) {
        std::filesystem::remove(path);
    }

    // embd rows (an image) have no token id, so the PLE hash uses ple.image_token_id for them
    // with the key the chunked and the mixed batch agree, the rows before the embd span do not change,
    // and the embd span and the rows after it differ from the file without the key (EOS)
    {
        const int32_t img_tok = 7;
        gguf_context_ptr gguf_img = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_img.get(), llama_arch_kv_name(arch, LLM_KV_PLE_IMAGE_TOKEN_ID).c_str(), img_tok);
        bool ok = true;
        std::string detail;
        try {
            auto mc_eos = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, devs);
            auto mc_img = get_model_and_ctx(gguf_img.get(), nullptr, seed, stdev, devs);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mc_img.first.get()));
            std::vector<float> embd((size_t) llama_model_n_embd_inp(mc_img.first.get())*tokens.size()/4);
            std::mt19937 gen(seed);
            std::normal_distribution<float> dis(0.0f, stdev);
            for (float & v : embd) {
                v = dis(gen);
            }
            std::vector<float> l_eos, l_img, l_img_mixed;
            if (get_logits_mixed(mc_eos.first.get(), mc_eos.second.get(), tokens, embd, false, l_eos)       != 0 ||
                get_logits_mixed(mc_img.first.get(), mc_img.second.get(), tokens, embd, false, l_img)       != 0 ||
                get_logits_mixed(mc_img.first.get(), mc_img.second.get(), tokens, embd, true,  l_img_mixed) != 0) {
                throw std::runtime_error("failed to decode the embd batch");
            }
            const size_t n_pre = (size_t) (tokens.size()/4)*n_vocab;
            const std::vector<float> pre_eos(l_eos.begin(), l_eos.begin() + n_pre);
            const std::vector<float> pre_img(l_img.begin(), l_img.begin() + n_pre);
            const std::vector<float> post_eos(l_eos.begin() + n_pre, l_eos.end());
            const std::vector<float> post_img(l_img.begin() + n_pre, l_img.end());
            const double nmse_mixed = nmse(l_img, l_img_mixed);
            const double nmse_pre   = nmse(pre_eos, pre_img);
            const double nmse_post  = nmse(post_eos, post_img);
            char buf[96];
            snprintf(buf, sizeof(buf), "mixed NMSE %.2e, before %.2e, after vs EOS %.2e", nmse_mixed, nmse_pre, nmse_post);
            detail = buf;
            ok = nmse_mixed <= 1e-4 && nmse_pre <= 1e-12 && nmse_post > 1e-6;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("qwen4exp image token id (%s): %s (%s)\n", dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // a top-k below the pool count, so the indexer drops pools: one ubatch per 64 tokens vs. a prompt and then steps of 1 to 3 tokens
    // with the random weights the sparse selection moves the logits by 1e-11 to 1e-5 NMSE, which only the CPU resolves:
    // there the steps match to about 1e-13, so the check is strict and the dense logits must differ by 100x that noise,
    // on the GPU it only catches gross errors
    {
        gguf_context_ptr gguf_topk = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_topk.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
        std::vector<std::vector<ggml_backend_dev_t>> devs_topk = { {} };
        if (!devs.empty()) {
            devs_topk.push_back(devs);
        }
        for (const auto & dt : devs_topk) {
            const bool cpu = dt.empty();
            const double thold = cpu ? 1e-12 : 1e-4;
            const char * name = cpu ? "CPU" : ggml_backend_dev_name(dt[0]);
            bool ok = true;
            std::string detail;
            try {
                auto model_and_ctx = get_model_and_ctx(gguf_topk.get(), nullptr, seed, stdev, dt);
                const std::vector<float> logits_batch = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                const double nmse_steps = nmse(logits_batch, get_logits_steps(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens, 40));
                char buf[64];
                snprintf(buf, sizeof(buf), "steps NMSE %.2e", nmse_steps);
                detail = buf;
                ok = nmse_steps <= thold;
                if (cpu) {
                    auto model_and_ctx_dense = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, dt);
                    const double nmse_dense = nmse(logits_batch, get_logits(model_and_ctx_dense.first.get(), model_and_ctx_dense.second.get(), tokens));
                    snprintf(buf, sizeof(buf), ", dense NMSE %.2e", nmse_dense);
                    detail += buf;
                    ok = ok && nmse_dense > std::max(thold, 1e2*nmse_steps);
                }
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            LOG("qwen4exp top-k 8, steps vs. ubatches (%s): %s (%s)\n", name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }
    }

    // the ratios of the real files, 8 of 16 experts used: the device must match the CPU, and a prompt then steps must match one ubatch per 64 tokens
    {
        gguf_context_ptr gguf_real = get_gguf_ctx(arch, true);
        set_qwen4exp_real_ratios(gguf_real.get());
        gguf_set_val_u32(gguf_real.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(), 16);
        gguf_set_val_u32(gguf_real.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), 8);
        bool ok = true;
        std::string detail;
        try {
            auto mc_cpu = get_model_and_ctx(gguf_real.get(), nullptr, seed, stdev, {});
            const std::vector<float> logits_cpu = get_logits(mc_cpu.first.get(), mc_cpu.second.get(), tokens);
            const double nmse_steps = nmse(logits_cpu, get_logits_steps(mc_cpu.first.get(), mc_cpu.second.get(), tokens, 40));
            char buf[64];
            snprintf(buf, sizeof(buf), "steps NMSE %.2e", nmse_steps);
            detail = buf;
            ok = nmse_steps <= 1e-8;
            if (!devs.empty()) {
                auto mc_dev = get_model_and_ctx(gguf_real.get(), nullptr, seed, stdev, devs);
                const double nmse_dev = nmse(logits_cpu, get_logits(mc_dev.first.get(), mc_dev.second.get(), tokens));
                snprintf(buf, sizeof(buf), ", vs. CPU NMSE %.2e", nmse_dev);
                detail += buf;
                ok = ok && nmse_dev <= 1e-4;
            }
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("qwen4exp real ratios (%s): %s (%s)\n", dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // a dense file (expert_count 0) has no experts on disk: with a cache size it gets no LongHaul tensors and the same logits as without it
    if (!devs.empty()) {
        bool ok = true;
        std::string detail;
        const std::string path_dense = get_tmp_gguf_path();
        const std::string path_moe   = get_tmp_gguf_path();
        try {
            for (const auto & [path, moe] : { std::make_pair(path_dense, false), std::make_pair(path_moe, true) }) {
                gguf_context_ptr g = get_gguf_ctx(arch, moe);
                llama_model_ptr model_cpu = get_model(g.get(), nullptr, seed, stdev, {});
                llama_model_save_with_meta(model_cpu.get(), g.get(), path.c_str());
            }
            auto load = [&](const std::string & path, size_t cache_size) {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                try {
                    auto res = get_model_and_ctx(nullptr, file, seed, stdev, devs, LLAMA_SPLIT_MODE_LAYER, nullptr, cache_size);
                    fclose(file);
                    return res;
                } catch (...) {
                    fclose(file);
                    throw;
                }
            };
            const size_t cache_size = 512u*1024*1024;
            auto mc_moe = load(path_moe, cache_size);
            if (!llama_model_has_longhaul(mc_moe.first.get())) {
                throw std::runtime_error("the MoE file has no LongHaul tensors");
            }
            auto mc_dense = load(path_dense, cache_size);
            if (llama_model_has_longhaul(mc_dense.first.get())) {
                throw std::runtime_error("the dense file has LongHaul tensors");
            }
            const std::vector<float> logits_cache = get_logits(mc_dense.first.get(), mc_dense.second.get(), tokens);
            auto mc_plain = load(path_dense, 0);
            const double nmse_val = nmse(get_logits(mc_plain.first.get(), mc_plain.second.get(), tokens), logits_cache);
            char buf[32];
            snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
            detail = buf;
            ok = nmse_val == 0.0;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        std::filesystem::remove(path_dense);
        std::filesystem::remove(path_moe);
        LOG("qwen4exp dense, no experts on disk (%s): %s (%s)\n", dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    return all_ok ? 0 : 1;
}

// qwen4exp MTP: the files are written from a model with one more layer, a full-attention layer without PLE
// full: the trunk and the MTP block, as a main file that has the block; mtp: token_embd, output and the block, without the PLE keys (mtp-*.gguf)
static void write_qwen4exp_mtp_files(const std::string & src, const std::string & dst_full, const std::string & dst_mtp, const uint32_t n_layer) {
    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    const std::string blk_mtp = "blk." + std::to_string(n_layer) + ".";

    auto edit_full = [&](gguf_context * gguf, ggml_context * ctx) {
        gguf_set_val_u32(gguf, llama_arch_kv_name(arch, LLM_KV_NEXTN_PREDICT_LAYERS).c_str(), 1);
        auto get_u32 = [&](llm_kv kv) -> int64_t {
            return gguf_get_val_u32(gguf, gguf_find_key(gguf, llama_arch_kv_name(arch, kv).c_str()));
        };
        const int64_t n_embd = get_u32(LLM_KV_EMBEDDING_LENGTH);
        const int64_t hc     = get_u32(LLM_KV_HYPER_CONNECTION_COUNT);
        const int64_t hc_lr  = get_u32(LLM_KV_HYPER_CONNECTION_LOW_RANK);
        struct nextn_tensor { const char * name; int64_t ne0; int64_t ne1; };
        const nextn_tensor nextn[] = {
            { "nextn.eh_proj.weight",      2*n_embd,  n_embd    },
            { "nextn.enorm.weight",        n_embd,    1         },
            { "nextn.hnorm.weight",        n_embd,    hc        },
            { "nextn.hc_head_norm.weight", n_embd,    hc        },
            { "nextn.hc_head_down.weight", hc*n_embd, hc_lr     },
            { "nextn.hc_head_up.weight",   hc_lr,     hc*n_embd },
        };
        for (const auto & nt : nextn) {
            ggml_tensor * t = nt.ne1 == 1 ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nt.ne0) : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nt.ne0, nt.ne1);
            const std::string name = blk_mtp + nt.name;
            ggml_set_name(t, name.c_str());
            std::vector<float> data(ggml_nelements(t));
            fill_normal(data, name.c_str(), {});
            memcpy(t->data, data.data(), ggml_nbytes(t));
            gguf_add_tensor(gguf, t);
        }
    };
    auto map_full = [&](ggml_context *, ggml_tensor * t, std::vector<ggml_tensor *> & out) {
        // the optional scales of the MTP block are not loaded when the block is skipped, as in the LongHaul MTP variant
        if (std::string(t->name).rfind(blk_mtp, 0) == 0 && ends_with(t->name, "scale")) {
            return;
        }
        out.push_back(t);
    };
    rewrite_gguf(src, dst_full, edit_full, map_full, 16*1024*1024);

    auto edit_mtp = [&](gguf_context * gguf, ggml_context *) {
        const std::string prefix = std::string(llama_arch_name(arch)) + ".ple.";
        for (int64_t i = gguf_get_n_kv(gguf) - 1; i >= 0; i--) {
            const std::string key = gguf_get_key(gguf, i);
            if (key.rfind(prefix, 0) == 0) {
                gguf_remove_key(gguf, key.c_str());
            }
        }
    };
    auto map_mtp = [&](ggml_context *, ggml_tensor * t, std::vector<ggml_tensor *> & out) {
        const std::string name = t->name;
        if (name == "token_embd.weight" || name == "output.weight" || name.rfind(blk_mtp, 0) == 0) {
            out.push_back(t);
        }
    };
    rewrite_gguf(dst_full, dst_mtp, edit_mtp, map_mtp);
}

// an MTP context, null if the model cannot make one
static llama_context_ptr get_mtp_ctx(llama_model * model, const size_t cache_size, const uint32_t n_ubatch = 64, const uint32_t n_seq = 1,
        const llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_MTP) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx               = 0;
    ctx_params.n_threads           = 4;
    ctx_params.n_threads_batch     = 4;
    ctx_params.n_ubatch            = n_ubatch;
    ctx_params.n_seq_max           = n_seq;
    ctx_params.longhaul_cache_size = cache_size;
    ctx_params.ctx_type            = ctx_type;
    return llama_context_ptr(llama_init_from_model(model, ctx_params));
}

static size_t argmax_row(const float * logits, const uint32_t n_vocab) {
    return std::max_element(logits, logits + n_vocab) - logits;
}

// decodes the tokens with their state rows (h, n_state floats per token) into an MTP context, n_chunk entries per batch, all outputs
// returns the logits and the h rows of the MTP block
static void get_mtp_outputs(llama_context * ctx, const std::vector<llama_token> & tokens, const std::vector<float> & h, const size_t n_state,
        const uint32_t n_chunk, std::vector<float> & logits, std::vector<float> & h_out) {
    const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const uint32_t n_tokens = tokens.size();
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_set_embeddings_nextn(ctx, true, /*masked*/ true);
    logits.clear();
    h_out.clear();
    common_batch batch(ctx);
    for (uint32_t i0 = 0; i0 < n_tokens; i0 += n_chunk) {
        const uint32_t i1 = std::min(n_tokens, i0 + n_chunk);
        batch.clear();
        for (uint32_t pos = i0; pos < i1; pos++) {
            const int32_t idx = batch.add(tokens[pos], pos, 0, true);
            GGML_ASSERT(batch.set_embd_state(idx, { h.data() + (size_t) pos*n_state, 1, n_state }));
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the MTP batch");
        }
        for (uint32_t i = 0; i < i1 - i0; i++) {
            const float * l = llama_get_logits_ith(ctx, i);
            const float * r = llama_get_embeddings_nextn_ith(ctx, i);
            logits.insert(logits.end(), l, l + n_vocab);
            h_out.insert(h_out.end(), r, r + n_state);
        }
    }
}

struct mtp_draft_call {
    llama_pos                pos0;
    llama_token              id_last;
    std::vector<llama_token> draft;
};

struct mtp_spec_result {
    std::vector<llama_token>    seq;      // the prompt, then the generated tokens
    std::vector<llama_token>    seq_all;  // seq with the tokens after the last draft round, seq_all[n_past] is the last id_last
    llama_pos                   n_past = 0;
    std::vector<mtp_draft_call> drafts;
    size_t n_drafted  = 0;
    size_t n_accepted = 0;
};

// greedy generation of n_gen tokens after the prompt, as speculative-simple does it
// without ctx_dft no draft is made; n_force takes the first n_force draft tokens as accepted even when the target disagrees,
// so that accept() sees n_accepted > 0 with the random weights (the output is not the greedy output then)
static mtp_spec_result run_mtp_spec(llama_context * ctx_tgt, llama_context * ctx_dft, const std::vector<llama_token> & prompt,
        const int32_t n_gen, const int32_t n_max, const int32_t n_force, const bool backend_sampling) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
    const int32_t  n_prompt = prompt.size();
    GGML_ASSERT(n_prompt >= 2);

    auto * mem_tgt = llama_get_memory(ctx_tgt);
    auto * mem_dft = ctx_dft ? llama_get_memory(ctx_dft) : nullptr;
    llama_memory_clear(mem_tgt, true);
    if (mem_dft) {
        llama_memory_clear(mem_dft, true);
    }

    common_speculative_ptr spec;
    if (ctx_dft) {
        common_params_speculative sp;
        sp.types                  = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sp.draft.n_max            = n_max;
        sp.draft.n_min            = 0;
        sp.draft.p_min            = 0.0f;
        sp.draft.backend_sampling = backend_sampling;
        sp.draft.ctx_tgt          = ctx_tgt;
        sp.draft.ctx_dft          = ctx_dft;
        spec.reset(common_speculative_init(sp, 1));
        if (!spec) {
            throw std::runtime_error("failed to init draft-mtp");
        }
    }

    mtp_spec_result res;
    res.seq = prompt;

    common_batch batch(ctx_tgt);
    for (int32_t i = 0; i < n_prompt - 1; i++) {
        batch.add(prompt[i], i, 0, false);
    }
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode the prompt");
    }
    if (spec && !common_speculative_process(spec.get(), batch)) {
        throw std::runtime_error("draft-mtp failed to process the prompt");
    }

    llama_tokens prompt_tgt(prompt.begin(), prompt.end() - 1);
    llama_token  id_last = prompt.back();
    llama_pos    n_past  = n_prompt - 1;
    if (spec) {
        common_speculative_begin(spec.get(), 0, prompt_tgt);
    }

    llama_tokens draft;
    while ((int32_t) res.seq.size() - n_prompt < n_gen) {
        draft.clear();
        if (spec) {
            const int32_t n_gen_left = n_gen - ((int32_t) res.seq.size() - n_prompt);
            common_speculative_get_draft_params(spec.get(), 0) = {
                /* .drafting = */ true,
                /* .n_max    = */ std::max(0, std::min(n_max, n_gen_left - 1)),
                /* .pos0     = */ n_past,
                /* .id_last  = */ id_last,
                /* .prompt   = */ &prompt_tgt,
                /* .result   = */ &draft,
            };
            common_speculative_draft(spec.get());
            res.drafts.push_back({ n_past, id_last, draft });
            llama_memory_seq_rm(mem_dft, 0, n_past, -1);
        }

        batch.clear();
        batch.add(id_last, n_past, 0, true);
        for (size_t i = 0; i < draft.size(); i++) {
            batch.add(draft[i], n_past + 1 + i, 0, true);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the verify batch");
        }
        if (spec && !common_speculative_process(spec.get(), batch)) {
            throw std::runtime_error("draft-mtp failed to process the verify batch");
        }

        std::vector<llama_token> ids;
        for (size_t i = 0; i <= draft.size(); i++) {
            const llama_token t = argmax_row(llama_get_logits_ith(ctx_tgt, i), n_vocab);
            if (i < draft.size() && (t == draft[i] || (int32_t) i < n_force)) {
                ids.push_back(draft[i]);
                continue;
            }
            ids.push_back(t);
            break;
        }
        const uint16_t n_acc = ids.size() - 1;
        if (spec) {
            common_speculative_accept(spec.get(), 0, n_acc);
        }
        res.n_drafted  += draft.size();
        res.n_accepted += n_acc;

        prompt_tgt.push_back(id_last);
        prompt_tgt.insert(prompt_tgt.end(), ids.begin(), ids.end() - 1);
        res.seq.insert(res.seq.end(), ids.begin(), ids.end());
        n_past += 1 + n_acc;
        id_last = ids.back();

        if (!llama_memory_seq_rm(mem_tgt, 0, n_past, -1)) {
            throw std::runtime_error("failed to reject the drafts on the target");
        }
        if (mem_dft) {
            llama_memory_seq_rm(mem_dft, 0, n_past, -1);
        }
    }
    res.seq_all = res.seq;
    res.n_past  = n_past;
    res.seq.resize(n_prompt + n_gen);
    return res;
}

// the target h rows of the first n tokens of seq, in one batch
static std::vector<float> get_target_h(llama_context * ctx_tgt, const std::vector<llama_token> & seq, const uint32_t n, const size_t n_state) {
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
    common_batch batch(ctx_tgt);
    for (uint32_t i = 0; i < n; i++) {
        batch.add(seq[i], i, 0, i == n - 1);
    }
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode the sequence on the target");
    }
    std::vector<float> h((size_t) n*n_state);
    for (uint32_t i = 0; i < n; i++) {
        memcpy(h.data() + (size_t) i*n_state, llama_get_embeddings_nextn_ith(ctx_tgt, i), n_state*sizeof(float));
    }
    return h;
}

// the draft context of a run holds the catch-up of the tokens before n_past: one step on it must give the logits of the same step
// after a catch-up of (token k, target h row k - 1) in one batch on ctx_ref
static double mtp_catchup_nmse(llama_context * ctx_tgt, llama_context * ctx_dft, llama_context * ctx_ref, const mtp_spec_result & r) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
    const size_t   n_state = llama_model_n_embd_nextn(llama_get_model(ctx_ref));
    const llama_pos n_past = r.n_past;
    const std::vector<float> h_tgt = get_target_h(ctx_tgt, r.seq_all, n_past, n_state);
    const std::vector<float> zeros(n_state, 0.0f);

    std::vector<float> logits[2];
    llama_context * ctxs[2] = { ctx_dft, ctx_ref };
    for (int c = 0; c < 2; c++) {
        llama_context * ctx = ctxs[c];
        llama_set_embeddings_nextn(ctx, true, /*masked*/ true);
        common_batch batch(ctx);
        if (ctx == ctx_ref) {
            llama_memory_clear(llama_get_memory(ctx), true);
            for (llama_pos k = 0; k < n_past; k++) {
                const int32_t idx = batch.add(r.seq_all[k], k, 0, false);
                batch.set_embd_state(idx, { k == 0 ? zeros.data() : h_tgt.data() + (size_t) (k - 1)*n_state, 1, n_state });
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode the MTP catch-up");
            }
            batch.clear();
        } else if (llama_memory_seq_pos_max(llama_get_memory(ctx), 0) != n_past - 1) {
            throw std::runtime_error("the draft context does not end before n_past");
        }
        batch.add(r.seq_all[n_past], n_past, 0, true);
        batch.set_embd_state(0, { h_tgt.data() + (size_t) (n_past - 1)*n_state, 1, n_state });
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the MTP probe");
        }
        const float * l = llama_get_logits_ith(ctx, 0);
        logits[c].assign(l, l + n_vocab);
    }
    return nmse(logits[1], logits[0]);
}

// recomputes every draft of a run from the final sequence: the target h rows of the whole sequence in one batch,
// then for each draft the MTP block over (token k, h row k - 1) for the tokens before pos0 and an autoregressive step per draft token
// returns the number of draft tokens that differ
static size_t count_mtp_draft_mismatches(llama_context * ctx_tgt, llama_context * ctx_mtp, const mtp_spec_result & r) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx_tgt)));
    const size_t   n_state = llama_model_n_embd_nextn(llama_get_model(ctx_mtp));
    const uint32_t n_seq   = r.seq.size();

    const std::vector<float> h_tgt = get_target_h(ctx_tgt, r.seq, n_seq, n_state);
    const std::vector<float> zeros(n_state, 0.0f);
    auto h_row = [&](llama_pos pos) { return pos < 0 ? zeros.data() : h_tgt.data() + (size_t) pos*n_state; };

    llama_set_embeddings_nextn(ctx_mtp, true, /*masked*/ true);
    common_batch batch(ctx_mtp);
    std::vector<float> h_prev(n_state);
    size_t n_mismatch = 0;
    for (const mtp_draft_call & d : r.drafts) {
        if (d.draft.empty()) {
            continue;
        }
        GGML_ASSERT(r.seq[d.pos0] == d.id_last);
        llama_memory_clear(llama_get_memory(ctx_mtp), true);
        batch.clear();
        for (llama_pos k = 0; k < d.pos0; k++) {
            const int32_t idx = batch.add(r.seq[k], k, 0, false);
            batch.set_embd_state(idx, { h_row(k - 1), 1, n_state });
        }
        if (batch.size() > 0 && llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            throw std::runtime_error("failed to decode the MTP catch-up");
        }
        memcpy(h_prev.data(), h_row(d.pos0 - 1), n_state*sizeof(float));
        llama_token tok = d.id_last;
        for (size_t j = 0; j < d.draft.size(); j++) {
            batch.clear();
            batch.add(tok, d.pos0 + j, 0, true);
            batch.set_embd_state(0, { h_prev.data(), 1, n_state });
            if (llama_process(ctx_mtp, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                throw std::runtime_error("failed to decode an MTP step");
            }
            n_mismatch += (llama_token) argmax_row(llama_get_logits_ith(ctx_mtp, 0), n_vocab) != d.draft[j];
            memcpy(h_prev.data(), llama_get_embeddings_nextn_ith(ctx_mtp, 0), n_state*sizeof(float));
            tok = d.draft[j];
        }
    }
    return n_mismatch;
}

// qwen4exp MTP (--spec-type draft-mtp): a separate MTP-only file drafts for the trunk
// the main file skips the MTP block; the MTP context gives the same outputs for any batch split and on the device as on the CPU;
// the drafts of draft-mtp are the ones the MTP block makes from the final sequence; greedy speculative generation gives the greedy output
static int test_qwen4exp_mtp(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    std::vector<std::vector<ggml_backend_dev_t>> devs_list = { {} };
    if (ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr)) {
        devs_list.push_back({ gpu });
    }
    auto dev_label = [](const std::vector<ggml_backend_dev_t> & devs) {
        return devs.empty() ? std::string("CPU") : std::string(ggml_backend_dev_name(devs[0]));
    };

    bool all_ok = true;
    auto report = [&](const std::string & name, const std::function<std::string()> & check) {
        std::string err;
        try {
            err = check();
        } catch (const std::exception & e) {
            err = e.what();
        }
        const bool ok = err.rfind("OK", 0) == 0;
        LOG("qwen4exp MTP %s: %s\n", name.c_str(), ok ? err.c_str() : ("FAIL (" + err + ")").c_str());
        all_ok = all_ok && ok;
    };

    // the trunk of the fixture, then the MTP block as a full-attention layer
    gguf_context_ptr gguf_trunk = get_gguf_ctx(arch, true);
    const uint32_t n_layer = gguf_get_val_u32(gguf_trunk.get(), gguf_find_key(gguf_trunk.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
    const std::string path_full = get_tmp_gguf_path();
    const std::string path_mtp  = get_tmp_gguf_path();
    {
        gguf_context_ptr gguf_all = get_gguf_ctx(arch, true, n_layer + 1);
        std::vector<uint32_t> recr(n_layer + 1, 0);
        for (uint32_t il = 0; il < n_layer; il++) {
            recr[il] = (il + 1) % 2 != 0; // the full attention interval of 2 of the fixture
        }
        gguf_set_arr_data(gguf_all.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_RECURRENT_LAYERS).c_str(), GGUF_TYPE_UINT32, recr.data(), recr.size());
        const std::string path_saved = get_tmp_gguf_path();
        llama_model_ptr model_cpu = get_model(gguf_all.get(), nullptr, seed, stdev, {});
        llama_model_save_with_meta(model_cpu.get(), gguf_all.get(), path_saved.c_str());
        write_qwen4exp_mtp_files(path_saved, path_full, path_mtp, n_layer);
        std::filesystem::remove(path_saved);
    }

    // a model from a file, the file stays open while the model lives
    using file_ptr = std::unique_ptr<FILE, int (*)(FILE *)>;
    auto load = [&](const std::string & path, const std::vector<ggml_backend_dev_t> & devs) {
        file_ptr file(fopen(path.c_str(), "rb"), fclose);
        GGML_ASSERT(file);
        llama_model_ptr model = get_model(nullptr, file.get(), seed, stdev, devs);
        return std::make_pair(std::move(file), std::move(model));
    };

    const std::vector<llama_token> tokens = get_tokens(48, 128, seed);
    const size_t cache_size = 512ull*1024*1024;

    // the main file loads and skips the MTP block: the logits of the trunk alone
    report("main file skips the block (CPU)", [&]() -> std::string {
        auto mc_ref = get_model_and_ctx(gguf_trunk.get(), nullptr, seed, stdev, {});
        const std::vector<float> ref = get_logits(mc_ref.first.get(), mc_ref.second.get(), tokens);
        auto fm = load(path_full, {});
        llama_context_ptr lctx(get_mtp_ctx(fm.second.get(), 0, 64, 1, LLAMA_CONTEXT_TYPE_DEFAULT));
        if (!lctx) {
            return "no context on the main file";
        }
        const double nmse_val = nmse(ref, get_logits(fm.second.get(), lctx.get(), tokens));
        return (nmse_val <= 1e-12 ? "OK" : "") + string_format(" (NMSE %.2e)", nmse_val);
    });

    // the errors: the file of a kind used as the other kind, and an MTP batch without the state
    report("errors (CPU)", [&]() -> std::string {
        auto fm_mtp  = load(path_mtp,  {});
        auto fm_full = load(path_full, {});
        if (llama_model_n_layer_nextn(fm_mtp.second.get()) != 1 || llama_model_n_embd_nextn(fm_mtp.second.get()) != llama_model_n_embd_nextn(fm_full.second.get())) {
            return "wrong nextn layer count or width";
        }
        if (get_mtp_ctx(fm_mtp.second.get(), 0, 64, 1, LLAMA_CONTEXT_TYPE_DEFAULT)) {
            return "a default context on the MTP file";
        }
        if (get_mtp_ctx(fm_full.second.get(), 0)) {
            return "an MTP context on the main file (the block is skipped)";
        }
        llama_model_ptr model_mem = get_model(gguf_trunk.get(), nullptr, seed, stdev, {});
        if (get_mtp_ctx(model_mem.get(), 0)) {
            return "an MTP context on a model without the block";
        }
        llama_context_ptr ctx_mtp = get_mtp_ctx(fm_mtp.second.get(), 0);
        if (!ctx_mtp) {
            return "no MTP context on the MTP file";
        }
        common_batch batch(ctx_mtp.get());
        batch.add(tokens[0], 0, 0, true);
        if (llama_process(ctx_mtp.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0) {
            return "an MTP batch without the state decodes";
        }
        // draft-mtp on a draft context that is not an MTP context
        llama_context_ptr ctx_tgt = get_mtp_ctx(model_mem.get(), 0, 64, 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        common_params_speculative sp;
        sp.types         = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sp.draft.ctx_tgt = ctx_tgt.get();
        sp.draft.ctx_dft = ctx_tgt.get();
        try {
            common_speculative_ptr spec(common_speculative_init(sp, 1));
            return "draft-mtp on a default draft context";
        } catch (const std::exception &) {
        }
        // draft-mtp with a target of another arch, which does not export the hidden state
        gguf_context_ptr gguf_other = get_gguf_ctx(LLM_ARCH_QWEN35MOE, true);
        llama_model_ptr model_other = get_model(gguf_other.get(), nullptr, seed, stdev, {});
        llama_context_ptr ctx_other = get_mtp_ctx(model_other.get(), 0, 64, 1, LLAMA_CONTEXT_TYPE_DEFAULT);
        sp.draft.ctx_tgt = ctx_other.get();
        sp.draft.ctx_dft = ctx_mtp.get();
        try {
            common_speculative_ptr spec(common_speculative_init(sp, 1));
            return "draft-mtp with a qwen35moe target";
        } catch (const std::exception & e) {
            if (std::string(e.what()).find("the MTP model is for 'qwen4exp', the target is 'qwen35moe'") == std::string::npos) {
                return std::string("draft-mtp with a qwen35moe target: ") + e.what();
            }
        }
        return "OK";
    });

    // MTP context outputs: one batch in one ubatch is the reference for smaller ubatches, chunks and single tokens, and for the device
    std::vector<float> h_in;
    std::vector<float> logits_cpu;
    std::vector<float> h_out_cpu;
    for (const auto & devs : devs_list) {
        const bool cpu = devs.empty();
        const std::string label = dev_label(devs);
        report("outputs, splits (" + label + ")", [&]() -> std::string {
            auto fm = load(path_mtp, devs);
            if (!cpu && !llama_model_has_longhaul(fm.second.get())) {
                return "the MTP experts are not on disk";
            }
            const size_t n_state = llama_model_n_embd_nextn(fm.second.get());
            if (h_in.empty()) {
                h_in.resize(tokens.size()*n_state);
                std::mt19937 gen(seed);
                std::normal_distribution<float> dis(0.0f, 1.0f);
                for (float & v : h_in) {
                    v = dis(gen);
                }
            }
            llama_context_ptr ctx    = get_mtp_ctx(fm.second.get(), cpu ? 0 : cache_size);
            llama_context_ptr ctx_16 = get_mtp_ctx(fm.second.get(), cpu ? 0 : cache_size, 16);
            if (!ctx || !ctx_16) {
                return "no MTP context";
            }
            std::vector<float> logits_ref, h_ref, logits, h;
            get_mtp_outputs(ctx.get(), tokens, h_in, n_state, tokens.size(), logits_ref, h_ref);
            const double thold = cpu ? 1e-10 : 1e-4;
            std::string detail;
            bool ok = true;
            struct split { const char * name; llama_context * ctx; uint32_t n_chunk; };
            for (const split & s : { split{ "ubatch 16", ctx_16.get(), (uint32_t) tokens.size() }, split{ "chunks of 5", ctx.get(), 5u }, split{ "tokens", ctx.get(), 1u } }) {
                get_mtp_outputs(s.ctx, tokens, h_in, n_state, s.n_chunk, logits, h);
                const double nl = nmse(logits_ref, logits);
                const double nh = nmse(h_ref, h);
                detail += string_format(", %s %.2e/%.2e", s.name, nl, nh);
                ok = ok && nl <= thold && nh <= thold;
            }
            if (cpu) {
                // the state input moves the outputs: the same tokens with the state rows of other tokens
                std::vector<float> h_rot(h_in.begin() + n_state, h_in.end());
                h_rot.insert(h_rot.end(), h_in.begin(), h_in.begin() + n_state);
                get_mtp_outputs(ctx.get(), tokens, h_rot, n_state, tokens.size(), logits, h);
                const double nl = nmse(logits_ref, logits);
                detail += string_format(", other state rows %.2e", nl);
                ok = ok && nl > 1e-3;
                logits_cpu = logits_ref;
                h_out_cpu  = h_ref;
            } else if (!logits_cpu.empty()) {
                const double nl = nmse(logits_cpu, logits_ref);
                const double nh = nmse(h_out_cpu,  h_ref);
                detail += string_format(", vs. CPU %.2e/%.2e", nl, nh);
                ok = ok && nl <= 1e-4 && nh <= 1e-4;
            }
            return (ok ? "OK" : "") + std::string(" (logits/h NMSE") + detail.substr(1) + ")";
        });
    }

    // speculative generation with draft-mtp
    const std::vector<llama_token> prompt(tokens.begin(), tokens.begin() + 16);
    const int32_t n_gen = 32;
    const int32_t n_max = 3;
    for (const auto & devs : devs_list) {
        const bool cpu = devs.empty();
        const std::string label = dev_label(devs);
        llama_model_ptr model_tgt = get_model(gguf_trunk.get(), nullptr, seed, stdev, devs);
        llama_context_params tgt_params = llama_context_default_params();
        tgt_params.n_ctx           = 0;
        tgt_params.n_threads       = 4;
        tgt_params.n_threads_batch = 4;
        tgt_params.n_ubatch        = 64;
        tgt_params.n_rs_seq        = n_max; // the recurrent layers roll back rejected drafts
        llama_context_ptr ctx_tgt(llama_init_from_model(model_tgt.get(), tgt_params));
        GGML_ASSERT(ctx_tgt);
        auto fm = load(path_mtp, devs);
        llama_context_ptr ctx_dft = get_mtp_ctx(fm.second.get(), cpu ? 0 : cache_size);
        llama_context_ptr ctx_ref = get_mtp_ctx(fm.second.get(), cpu ? 0 : cache_size);
        GGML_ASSERT(ctx_dft && ctx_ref);

        const mtp_spec_result greedy = run_mtp_spec(ctx_tgt.get(), nullptr, prompt, n_gen, n_max, 0, false);
        // the catch-up runs in the batches of the run, the reference in one batch
        const double thold_catchup = cpu ? 1e-10 : 1e-4;
        for (const bool backend_sampling : { false, true }) {
            const std::string bs = backend_sampling ? ", backend sampling" : "";
            report("greedy = no drafts (" + label + bs + ")", [&]() -> std::string {
                const mtp_spec_result r = run_mtp_spec(ctx_tgt.get(), ctx_dft.get(), prompt, n_gen, n_max, 0, backend_sampling);
                const double nmse_catchup = mtp_catchup_nmse(ctx_tgt.get(), ctx_dft.get(), ctx_ref.get(), r);
                const size_t n_mismatch = count_mtp_draft_mismatches(ctx_tgt.get(), ctx_ref.get(), r);
                const bool ok = r.seq == greedy.seq && r.n_drafted > 0 && n_mismatch == 0 && nmse_catchup <= thold_catchup;
                return (ok ? "OK" : "") + string_format(" (same output %d, %zu drafts, %zu drafted, %zu accepted, %zu draft tokens differ from the reference, catch-up NMSE %.2e)",
                        r.seq == greedy.seq, r.drafts.size(), r.n_drafted, r.n_accepted, n_mismatch, nmse_catchup);
            });
        }
        // forced acceptance: the pending h row follows n_accepted
        for (const int32_t n_force : { 1, 2, 3 }) {
            report("forced acceptance of " + std::to_string(n_force) + " (" + label + ")", [&]() -> std::string {
                const mtp_spec_result r = run_mtp_spec(ctx_tgt.get(), ctx_dft.get(), prompt, n_gen, n_max, n_force, true);
                const double nmse_catchup = mtp_catchup_nmse(ctx_tgt.get(), ctx_dft.get(), ctx_ref.get(), r);
                const size_t n_mismatch = count_mtp_draft_mismatches(ctx_tgt.get(), ctx_ref.get(), r);
                const size_t n_long = std::count_if(r.drafts.begin(), r.drafts.end(), [&](const mtp_draft_call & d) { return (int32_t) d.draft.size() >= n_force; });
                const bool ok = n_long > 0 && r.n_accepted >= (size_t) n_force*n_long && n_mismatch == 0 && nmse_catchup <= thold_catchup;
                return (ok ? "OK" : "") + string_format(" (%zu drafts, %zu drafted, %zu accepted, %zu draft tokens differ from the reference, catch-up NMSE %.2e)",
                        r.drafts.size(), r.n_drafted, r.n_accepted, n_mismatch, nmse_catchup);
            });
        }
    }

    // two sequences in one batch draft as each alone
    report("two sequences in one batch (CPU)", [&]() -> std::string {
        llama_model_ptr model_tgt = get_model(gguf_trunk.get(), nullptr, seed, stdev, {});
        llama_context_ptr ctx_tgt = get_mtp_ctx(model_tgt.get(), 0, 64, 2, LLAMA_CONTEXT_TYPE_DEFAULT);
        auto fm = load(path_mtp, {});
        llama_context_ptr ctx_dft = get_mtp_ctx(fm.second.get(), 0, 64, 2);
        GGML_ASSERT(ctx_tgt && ctx_dft);
        const std::vector<llama_token> p[2] = {
            std::vector<llama_token>(tokens.begin(),      tokens.begin() + 20),
            std::vector<llama_token>(tokens.begin() + 20, tokens.begin() + 47),
        };
        // the drafts of the sequences in seqs, the prompts of all of them in one batch
        auto get_drafts = [&](const std::vector<llama_seq_id> & seqs) {
            llama_memory_clear(llama_get_memory(ctx_tgt.get()), true);
            llama_memory_clear(llama_get_memory(ctx_dft.get()), true);
            common_params_speculative sp;
            sp.types          = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
            sp.draft.n_max    = n_max;
            sp.draft.ctx_tgt  = ctx_tgt.get();
            sp.draft.ctx_dft  = ctx_dft.get();
            common_speculative_ptr spec(common_speculative_init(sp, 2));
            common_batch batch(ctx_tgt.get());
            for (llama_seq_id s : seqs) {
                for (size_t i = 0; i + 1 < p[s].size(); i++) {
                    batch.add(p[s][i], i, s, false);
                }
            }
            if (llama_process(ctx_tgt.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) || !common_speculative_process(spec.get(), batch)) {
                throw std::runtime_error("failed to process the prompts");
            }
            std::vector<llama_tokens> prompt_tgt(2), res(2);
            for (llama_seq_id s : seqs) {
                prompt_tgt[s].assign(p[s].begin(), p[s].end() - 1);
                common_speculative_get_draft_params(spec.get(), s) = {
                    /* .drafting = */ true,
                    /* .n_max    = */ n_max,
                    /* .pos0     = */ (llama_pos) p[s].size() - 1,
                    /* .id_last  = */ p[s].back(),
                    /* .prompt   = */ &prompt_tgt[s],
                    /* .result   = */ &res[s],
                };
            }
            common_speculative_draft(spec.get());
            return res;
        };
        const auto both = get_drafts({ 0, 1 });
        const auto a    = get_drafts({ 0 });
        const auto b    = get_drafts({ 1 });
        const bool ok = both[0] == a[0] && both[1] == b[1] && (int32_t) a[0].size() == n_max && (int32_t) b[1].size() == n_max;
        return (ok ? "OK" : "") + string_format(" (draft lengths %zu, %zu)", a[0].size(), b[1].size());
    });

    std::filesystem::remove(path_full);
    std::filesystem::remove(path_mtp);
    return all_ok ? 0 : 1;
}

// LongHaul over RPC: an RPC server on a thread of this process (127.0.0.1 only) exposes the GPU
// a file the server has a copy of is read by the server, a file whose copy differs is sent from the client; the logits must match either way
static int test_longhaul_rpc(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (gpu == nullptr || reg == nullptr) {
        LOG("LongHaul RPC: SKIP (%s)\n", gpu == nullptr ? "no GPU" : "no RPC backend");
        return 0;
    }
    auto start_server_fn  = (decltype(ggml_backend_rpc_start_server) *)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    auto set_model_dir_fn = (decltype(ggml_backend_rpc_server_set_model_dir) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_server_set_model_dir");
    auto add_server_fn    = (decltype(ggml_backend_rpc_add_server) *)           ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    GGML_ASSERT(start_server_fn && set_model_dir_fn && add_server_fn);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    const uint32_t n_expert      = 16;
    const uint32_t n_expert_used = 2;
    const longhaul_variant base  = { "", false, false, false };

    std::random_device rd;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("test-llama-archs-rpc-" + std::to_string(rd()));
    const std::filesystem::path dir_client = dir / "client";
    const std::filesystem::path dir_server = dir / "server";
    std::filesystem::create_directories(dir_client);
    std::filesystem::create_directories(dir_server);

    // per arch: file "a" with an exact copy on the server, file "b" (another name in the metadata) whose server copy has one changed byte
    // the weights come from a pool keyed on the tensor names, so both files have the same weights
    struct rpc_file {
        llm_arch    arch;
        std::string path;
        bool        server_copy; // the server has the same file
    };
    std::vector<rpc_file> files;
    for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        // "b" first: the logits read by the server must match the logits sent from the client bit for bit
        for (const bool server_copy : { false, true }) {
            const std::string name = std::string(llama_arch_name(arch)) + (server_copy ? "-a" : "-b") + ".gguf";
            const std::string path = (dir_client / name).string();

            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0);
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(), n_expert);
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), n_expert_used);
            gguf_set_val_str(gguf_ctx.get(), "general.name", name.c_str());
            const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
            const std::string path_saved = get_tmp_gguf_path();
            {
                llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
                llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path_saved.c_str());
            }
            write_longhaul_variant(path_saved, path, arch, base, n_layer);
            std::filesystem::remove(path_saved);

            const std::filesystem::path path_server = dir_server / name;
            std::filesystem::copy_file(path, path_server);
            if (!server_copy) {
                // the last byte is in a block of the fingerprint
                std::fstream f(path_server, std::ios::binary | std::ios::in | std::ios::out);
                f.seekg(-1, std::ios::end);
                const char c = (char) (f.get() ^ 0xff);
                f.seekp(-1, std::ios::end);
                f.put(c);
            }
            files.push_back({ arch, path, server_copy });
        }
    }
    if (files.empty()) {
        std::filesystem::remove_all(dir);
        return 0;
    }

    GGML_ASSERT(set_model_dir_fn(dir_server.string().c_str(), 2) == files.size());
    const std::string endpoint = "127.0.0.1:" + std::to_string(40000 + rd() % 20000);
    std::thread([start_server_fn, endpoint, gpu]() mutable {
        start_server_fn(endpoint.c_str(), nullptr, 4, 1, &gpu);
    }).detach();
    ggml_backend_reg_t reg_server = nullptr;
    for (int i = 0; i < 400 && reg_server == nullptr; i++) {
        reg_server = add_server_fn(endpoint.c_str());
        if (reg_server == nullptr) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    if (reg_server == nullptr) {
        LOG("LongHaul RPC: FAIL (the RPC server on %s did not start)\n", endpoint.c_str());
        std::filesystem::remove_all(dir);
        return 1;
    }
    ggml_backend_dev_t rpc = ggml_backend_reg_dev_get(reg_server, 0);

    bool all_ok = true;
    std::map<std::pair<llm_arch, size_t>, std::vector<float>> logits_sent;
    for (const rpc_file & rf : files) {
        const std::string label = std::string(llama_arch_name(rf.arch)) + (rf.server_copy ? ", server copy" : ", changed server copy");

        // the reference: the experts in the mapped file, on the local GPU
        std::vector<float> logits_ref;
        {
            FILE * file = fopen(rf.path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            auto model_and_ctx = get_model_and_ctx(nullptr, file, seed, stdev, { gpu });
            logits_ref = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
            fclose(file);
        }

        uint32_t n_expert_file = 0;
        const std::vector<expert_group> groups = get_expert_groups(rf.path, rf.arch, n_expert_file);
        const size_t alignment = std::max(ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(rpc)), ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu)));
        const size_t size_5 = get_cache_size(groups, n_expert, n_expert_used, alignment, 5);

        struct rpc_case {
            const char *                    name;
            std::vector<ggml_backend_dev_t> devs;
            std::vector<float>              ts;
            size_t                          size;
            llama_split_mode                split_mode = LLAMA_SPLIT_MODE_LAYER;
            int32_t                         main_gpu   = 0;
        };
        const rpc_case cases[] = {
            { "RPC, 5 slots",            { rpc },      {},           size_5           },
            { "RPC, 512 MiB",            { rpc },      {},           512ull*1024*1024 },
            { "RPC + GPU 1/3, 5 slots",  { rpc, gpu }, { 1.0f, 3.0f }, 4*size_5       },
            // the expert split: the RPC device computes 60% of the selected experts
            { "expert split 60/40, layers on GPU", { rpc, gpu }, { 3.0f, 2.0f }, 4*size_5, LLAMA_SPLIT_MODE_EXPERT, 1 },
            { "expert split 60/40, layers on RPC", { rpc, gpu }, { 3.0f, 2.0f }, 4*size_5, LLAMA_SPLIT_MODE_EXPERT, 0 },
        };
        for (size_t ic = 0; ic < sizeof(cases)/sizeof(cases[0]); ic++) {
            const rpc_case & rc = cases[ic];
            std::string log;
            ggml_log_callback log_cb;
            void * log_ud;
            llama_log_get(&log_cb, &log_ud);
            llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);
            bool ok = true;
            std::string detail;
            try {
                auto model_and_ctx = get_model_and_ctx(nullptr, nullptr, seed, stdev, rc.devs, rc.split_mode, nullptr, rc.size,
                    { rf.path }, rc.ts.empty() ? nullptr : rc.ts.data(), rc.main_gpu);
                const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                const double nmse_val = nmse(logits_ref, logits);
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail = buf;
                ok = nmse_val <= 1e-4;
                if (!rf.server_copy) {
                    logits_sent[{ rf.arch, ic }] = logits;
                } else if (logits != logits_sent[{ rf.arch, ic }]) {
                    ok = false;
                    detail += ", differs from the experts sent from the client";
                }
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            llama_log_set(log_cb, log_ud);

            // with the expert split both devices compute some of the selected experts (the router of the test model picks the same
            // two experts for every token, which 60/40 gives to different devices)
            if (rc.split_mode == LLAMA_SPLIT_MODE_EXPERT) {
                const std::vector<double> measured = get_measured_shares(log);
                if (measured.size() != 2 || measured[0] <= 0.0 || measured[1] <= 0.0) {
                    ok = false;
                    detail += ", " + std::to_string(measured.size()) + " devices computed experts, expected 2";
                }
            }

            // the server reads the experts only from an exact copy
            const bool read_by_server = log.find("read by the server") != std::string::npos;
            const bool sent           = log.find("has no copy of") != std::string::npos;
            if (read_by_server != rf.server_copy || sent == rf.server_copy) {
                ok = false;
                detail += rf.server_copy ? ", not read by the server" : ", not sent from the client";
            }
            LOG("LongHaul %s, %s: %s (%s)\n", label.c_str(), rc.name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }
    }

    std::filesystem::remove_all(dir);
    return all_ok ? 0 : 1;
}

// --kv-remote: an RPC server on a thread of this process (127.0.0.1 only) holds the KV cache of the full-attention layers,
// runs their attention and tokenizes; the weights stay on the local GPU. The logits must match the local GPU, the server must hold
// only K and V caches and no weights but the attention-only ones, and llama_tokenize must give the tokens of the local tokenizer
static int test_kv_remote_rpc(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (gpu == nullptr || reg == nullptr) {
        LOG("KV remote RPC: SKIP (%s)\n", gpu == nullptr ? "no GPU" : "no RPC backend");
        return 0;
    }
    // the server on a second GPU if there is one, as on a second laptop
    ggml_backend_dev_t gpu2 = get_gpu(nullptr, gpu);
    if (gpu2 == nullptr) {
        gpu2 = gpu;
    }
    auto start_server_fn  = (decltype(ggml_backend_rpc_start_server) *)         ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    auto set_model_dir_fn = (decltype(ggml_backend_rpc_server_set_model_dir) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_server_set_model_dir");
    auto add_server_fn    = (decltype(ggml_backend_rpc_add_server) *)           ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    GGML_ASSERT(start_server_fn && set_model_dir_fn && add_server_fn);

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    const longhaul_variant base = { "", false, false, false };

    std::random_device rd;
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("test-llama-archs-kvr-" + std::to_string(rd()));
    const std::filesystem::path dir_client = dir / "client";
    const std::filesystem::path dir_server = dir / "server";
    std::filesystem::create_directories(dir_client);
    std::filesystem::create_directories(dir_server);

    // per arch a file with an exact copy on the server; the Inkling 2 files keep their experts on disk (LongHaul)
    struct kvr_file {
        llm_arch    arch;
        std::string path;
        bool        longhaul;
    };
    std::vector<kvr_file> files;
    const std::pair<llm_arch, bool> archs[] = {
        { LLM_ARCH_INKLING2, true }, { LLM_ARCH_INKLING2_LOOP, true }, { LLM_ARCH_QWEN35, false }, { LLM_ARCH_QWEN35MOE, true }, { LLM_ARCH_BAILINGMOE2, true }, { LLM_ARCH_BAILINGMOE3, true },
    };
    for (const auto & am : archs) {
        if (!arch_matches(arch_filter, am.first)) {
            continue;
        }
        const bool longhaul = am.first == LLM_ARCH_INKLING2 || am.first == LLM_ARCH_INKLING2_LOOP;
        const std::string name = std::string(llama_arch_name(am.first)) + ".gguf";
        const std::string path = (dir_client / name).string();
        gguf_context_ptr gguf_ctx = get_gguf_ctx(am.first, am.second, 0);
        if (longhaul) {
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(am.first, LLM_KV_EXPERT_COUNT).c_str(), 16);
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(am.first, LLM_KV_EXPERT_USED_COUNT).c_str(), 2);
        }
        const std::string path_saved = longhaul ? get_tmp_gguf_path() : path;
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path_saved.c_str());
        }
        if (longhaul) {
            const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(am.first, LLM_KV_BLOCK_COUNT).c_str()));
            write_longhaul_variant(path_saved, path, am.first, base, n_layer);
            std::filesystem::remove(path_saved);
        }
        std::filesystem::copy_file(path, dir_server / name);
        files.push_back({ am.first, path, longhaul });
    }
    if (files.empty()) {
        std::filesystem::remove_all(dir);
        return 0;
    }
    // a client file that differs from every server file in one byte (in a block of the fingerprint): the server has no copy
    // of it, so it cannot tokenize for it and the load fails
    const std::string path_changed = (dir_client / "changed.gguf").string();
    {
        std::filesystem::copy_file(files[0].path, path_changed);
        std::fstream f(path_changed, std::ios::binary | std::ios::in | std::ios::out);
        f.seekg(-1, std::ios::end);
        const char c = (char) (f.get() ^ 0xff);
        f.seekp(-1, std::ios::end);
        f.put(c);
    }

    GGML_ASSERT(set_model_dir_fn(dir_server.string().c_str(), 2) == files.size());
    if (!llama_rpc_server_enable_tokenizer()) {
        LOG("KV remote RPC: FAIL (no server tokenizer)\n");
        std::filesystem::remove_all(dir);
        return 1;
    }
    const std::string endpoint = "127.0.0.1:" + std::to_string(40000 + rd() % 20000);
    std::thread([start_server_fn, endpoint, gpu2]() mutable {
        start_server_fn(endpoint.c_str(), nullptr, 4, 1, &gpu2);
    }).detach();
    ggml_backend_reg_t reg_server = nullptr;
    for (int i = 0; i < 400 && reg_server == nullptr; i++) {
        reg_server = add_server_fn(endpoint.c_str());
        if (reg_server == nullptr) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
    if (reg_server == nullptr) {
        LOG("KV remote RPC: FAIL (the RPC server on %s did not start)\n", endpoint.c_str());
        std::filesystem::remove_all(dir);
        return 1;
    }
    ggml_backend_dev_t rpc = ggml_backend_reg_dev_get(reg_server, 0);

    // the device of each attention node (soft max or flash attention) and of each Inkling 2 bias (kq_b), counted by the eval callback
    struct attn_count {
        ggml_backend_dev_t rpc;
        size_t attn_remote = 0;
        size_t attn_local  = 0;
        size_t kq_b_remote = 0;
        size_t kq_b_local  = 0;
    };
    attn_count counts = { rpc };
    auto count_cb = [](struct ggml_tensor * t, bool ask, void * user_data) {
        if (!ask) {
            return true;
        }
        attn_count * c = (attn_count *) user_data;
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        const bool remote = base->buffer && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(base->buffer)) == c->rpc;
        const std::string name = t->name;
        if (t->op == GGML_OP_FLASH_ATTN_EXT || (t->op == GGML_OP_SOFT_MAX && name.rfind("kq_soft_max", 0) == 0)) {
            (remote ? c->attn_remote : c->attn_local)++;
        }
        if (name.rfind("kq_b-", 0) == 0) {
            (remote ? c->kq_b_remote : c->kq_b_local)++;
        }
        // false: no sync after the node, the counts need none
        return false;
    };

    // the KV cache on the RPC device (the first of the devices), the layers on the GPU
    auto load = [&](const std::string & path, bool kv_remote, size_t cache_size) {
        llama_model_params mparams = llama_model_default_params();
        mparams.progress_callback = silent_model_load_progress;
        std::vector<ggml_backend_dev_t> devs = kv_remote ? std::vector<ggml_backend_dev_t>{ rpc, gpu, nullptr } : std::vector<ggml_backend_dev_t>{ gpu, nullptr };
        mparams.devices = devs.data();
        if (kv_remote) {
            mparams.kv_gpu             = 0;
            mparams.tokenize_on_kv_gpu = true;
        }
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        if (!model) {
            throw std::runtime_error("failed to load the model");
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = 0;
        cparams.n_threads       = 4;
        cparams.n_threads_batch = 4;
        cparams.n_ubatch        = 64;
        cparams.longhaul_cache_size = cache_size;
        cparams.swa_full = false; // as the tools have it
        if (kv_remote) {
            cparams.cb_eval           = count_cb;
            cparams.cb_eval_user_data = &counts;
        }
        llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
        if (!lctx) {
            throw std::runtime_error("failed to create the context");
        }
        return std::make_pair(std::move(model), std::move(lctx));
    };
    auto dev_of = [](const ggml_tensor * t) -> ggml_backend_dev_t {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        return base->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(base->buffer)) : nullptr;
    };

    bool all_ok = true;
    for (const kvr_file & kf : files) {
        const std::string label = std::string(llama_arch_name(kf.arch)) + (kf.longhaul ? " (LongHaul)" : "");
        bool ok = true;
        std::string detail;
        try {
            // the reference: everything on the local GPU, the experts in the mapped file
            std::vector<float> ref_batch;
            std::vector<float> ref_steps;
            std::vector<llama_token> ref_tok;
            const std::string text = "Hello tok_5 world, 0123456789 tok_17 \xc3\xa9t\xc3\xa9";
            {
                auto mc = load(kf.path, false, 0);
                ref_batch = get_logits(mc.first.get(), mc.second.get(), tokens);
                ref_steps = get_logits_steps(mc.first.get(), mc.second.get(), tokens, 20);
                ref_tok.resize(256);
                const int32_t n = llama_tokenize(llama_model_get_vocab(mc.first.get()), text.data(), (int32_t) text.size(), ref_tok.data(), (int32_t) ref_tok.size(), true, true);
                GGML_ASSERT(n > 1);
                ref_tok.resize(n);
            }

            counts = { rpc };
            auto mc = load(kf.path, true, kf.longhaul ? 512ull*1024*1024 : 0);
            const std::vector<float> got_batch = get_logits(mc.first.get(), mc.second.get(), tokens);
            const double nmse_batch = nmse(ref_batch, got_batch);
            const std::vector<float> got_steps = get_logits_steps(mc.first.get(), mc.second.get(), tokens, 20);
            const double nmse_steps = nmse(ref_steps, got_steps);
            char buf[96];
            snprintf(buf, sizeof(buf), "NMSE %.2e batch, %.2e steps", nmse_batch, nmse_steps);
            detail = buf;
            // the same GPU kernels on the same data, only the device of the attention differs
            ok = nmse_batch <= 1e-6 && nmse_steps <= 1e-6;

            // the server holds K and V caches only, and the GPU the rest of the memory
            size_t n_remote = 0;
            size_t n_local  = 0;
            size_t k_remote = 0; // K caches, one per attention layer
            size_t k_local  = 0;
            for (const ggml_tensor * t : llama_memory_get_tensors(llama_get_memory(mc.second.get()))) {
                const ggml_tensor * base = t->view_src ? t->view_src : t;
                const std::string name = base->name;
                const bool is_k = name.rfind("cache_", 0) == 0 && name.find("k_l") != std::string::npos;
                if (dev_of(t) == rpc) {
                    n_remote++;
                    k_remote += is_k;
                    if (name.rfind("cache_", 0) != 0 || (!is_k && name.find("v_l") == std::string::npos)) {
                        ok = false;
                        detail += ", " + name + " is on the server";
                    }
                } else {
                    n_local++;
                    k_local += is_k;
                }
            }

            // every graph runs each attention layer once: the attention of a layer runs where its K cache is
            if (counts.attn_remote == 0 || counts.attn_remote*(k_remote + k_local) != (counts.attn_remote + counts.attn_local)*k_remote) {
                ok = false;
                detail += ", " + std::to_string(counts.attn_remote) + " attention nodes on the server and " + std::to_string(counts.attn_local) +
                    " local for " + std::to_string(k_remote) + " remote and " + std::to_string(k_local) + " local K caches";
            }
            // the Inkling 2 bias is n_kv x n_tokens x n_head, it is built where the attention runs
            if (counts.kq_b_remote != (kf.arch == LLM_ARCH_INKLING2 || kf.arch == LLM_ARCH_INKLING2_LOOP ? counts.attn_remote : 0) ||
                    counts.kq_b_local != (kf.arch == LLM_ARCH_INKLING2 || kf.arch == LLM_ARCH_INKLING2_LOOP ? counts.attn_local : 0)) {
                ok = false;
                detail += ", " + std::to_string(counts.kq_b_remote) + " Inkling 2 biases on the server and " + std::to_string(counts.kq_b_local) + " local";
            }
            if (n_remote == 0) {
                ok = false;
                detail += ", no KV cache on the server";
            }
            detail += ", " + std::to_string(n_remote) + " cache tensors on the server, " + std::to_string(n_local) + " local";

            // no weights on the server but the relative-position bias of the Inkling 2 attention, which is small
            size_t model_rpc = 0;
            size_t model_gpu = 0;
            for (const auto & [buft, mb] : llama_get_memory_breakdown(mc.second.get())) {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
                (dev == rpc ? model_rpc : model_gpu) += mb.model;
            }
            const bool inkling = kf.arch == LLM_ARCH_INKLING2 || kf.arch == LLM_ARCH_INKLING2_LOOP;
            if (inkling ? model_rpc*20 > model_gpu : model_rpc != 0) {
                ok = false;
                detail += ", " + std::to_string(model_rpc) + " bytes of weights on the server";
            }

            // llama_tokenize runs on the server and gives the local tokens, also when the buffer is too small
            const llama_vocab * vocab = llama_model_get_vocab(mc.first.get());
            std::vector<llama_token> got_tok(256);
            const int32_t n = llama_tokenize(vocab, text.data(), (int32_t) text.size(), got_tok.data(), (int32_t) got_tok.size(), true, true);
            got_tok.resize(std::max(0, n));
            const int32_t n_small = llama_tokenize(vocab, text.data(), (int32_t) text.size(), got_tok.data(), 1, true, true);
            if (got_tok != ref_tok || n_small != -(int32_t) ref_tok.size()) {
                ok = false;
                detail += ", the remote tokens differ";
            }
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("KV remote RPC %s: %s (%s)\n", label.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // a server whose copy of the file differs cannot tokenize for it: the load fails
    {
        ggml_log_callback log_cb;
        void * log_ud;
        llama_log_get(&log_cb, &log_ud);
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        bool failed = false;
        try {
            load(path_changed, true, 512ull*1024*1024);
        } catch (const std::exception &) {
            failed = true;
        }
        llama_log_set(log_cb, log_ud);
        LOG("KV remote RPC, changed server copy: %s\n", failed ? "OK (the load failed)" : "FAIL (the load did not fail)");
        all_ok = all_ok && failed;
    }

    // --fit with the KV cache on the server: the layers cannot move, so only the context changes; the context memory grows on the
    // server and stays the same on the GPU (recurrent state and sliding-window caches), the fit finds the context of the targets
    for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_QWEN35 }) {
        if (!arch_matches(arch_filter, arch)) {
            continue;
        }
        constexpr uint32_t n_ctx_train = 262144;
        constexpr uint32_t n_ctx_min   = 4096;
        const ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_INKLING2, 0);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(), n_ctx_train);
        const std::string path = (dir_client / (std::string("fit-") + llama_arch_name(arch) + ".gguf")).string();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }
        const std::vector<std::string> paths = { path };
        std::vector<ggml_backend_dev_t> devs_param = { rpc, gpu, nullptr };
        llama_model_params mparams = llama_model_default_params();
        mparams.devices = devs_param.data();
        mparams.kv_gpu  = 0;
        mparams.progress_callback = silent_model_load_progress;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_seq_max = 1;
        cparams.swa_full  = false; // as the tools have it: the sliding-window caches stay small
        auto measure = [&](uint32_t n_ctx) {
            llama_context_params cp = cparams;
            cp.n_ctx = n_ctx;
            std::vector<ggml_backend_dev_t> devs;
            uint32_t ngl = 0, nct = 0, nex = 0;
            common_device_memory_data_vec dmds = common_get_device_memory_data(paths, &mparams, &cp, devs, ngl, nct, nex, log_level);
            if (devs.size() != 2 || devs[0] != rpc || devs[1] != gpu) {
                throw std::runtime_error("the measurement is not per device");
            }
            return dmds;
        };
        bool ok = true;
        std::string detail;
        try {
            const common_device_memory_data_vec dmd_max = measure(n_ctx_train);
            const common_device_memory_data_vec dmd_q   = measure(n_ctx_train/4);
            if (dmd_max[0].model != 0 && arch != LLM_ARCH_INKLING2) {
                throw std::runtime_error(string_format("%zu model bytes on the server", dmd_max[0].model));
            }
            if (!(dmd_max[0].context > dmd_q[0].context) || dmd_max[1].context != dmd_q[1].context) {
                throw std::runtime_error(string_format("context on the server %zu -> %zu, on the GPU %zu -> %zu bytes",
                    dmd_q[0].context, dmd_max[0].context, dmd_q[1].context, dmd_max[1].context));
            }
            // targets that leave room for exactly a quarter of the trained context
            std::vector<size_t> margins(llama_max_devices(), 0);
            for (size_t j = 0; j < 2; j++) {
                margins[j] = size_t(int64_t(dmd_q[j].free) - int64_t(dmd_q[j].model + dmd_q[j].context + dmd_q[j].compute));
            }
            std::vector<float> ts(llama_max_devices(), 0.0f);
            std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides());
            llama_context_params cp = cparams;
            cp.n_ctx = 0;
            llama_model_params mp = mparams;
            const common_params_fit_status status = common_fit_params(paths, &mp, &cp, ts.data(), tbo.data(), margins.data(), n_ctx_min, nullptr, log_level);
            if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS || cp.n_ctx > n_ctx_train/4 + 256 || cp.n_ctx < n_ctx_train/4 - n_ctx_train/16) {
                throw std::runtime_error(string_format("fit gave status %d and a context of %u, expected about %u", status, cp.n_ctx, n_ctx_train/4));
            }
            if (mp.kv_gpu != 0 || mp.n_gpu_layers != mparams.n_gpu_layers || std::any_of(ts.begin(), ts.end(), [](float x) { return x != 0.0f; }) || tbo[0].pattern != nullptr) {
                throw std::runtime_error("fit moved layers or weights");
            }
            detail = string_format("context %u of %u for a quarter of the room, KV on the server %zu MiB at the full context",
                cp.n_ctx, n_ctx_train, size_t(dmd_max[0].context/(1024*1024)));
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("KV remote RPC fit %s: %s (%s)\n", llama_arch_name(arch), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // --kv-remote as the tools read it: the device of the remote by its address, and the conflicts
    {
        auto parse = [&](std::vector<std::string> args, common_params & params) {
            args.insert(args.begin(), { "test", "-m", "unused.gguf", "--rpc", endpoint });
            std::vector<char *> argv;
            for (std::string & a : args) {
                argv.push_back(a.data());
            }
            ggml_log_callback log_cb;
            void * log_ud;
            llama_log_get(&log_cb, &log_ud);
            llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
            const bool res = common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON);
            llama_log_set(log_cb, log_ud);
            return res;
        };
        common_params params;
        bool ok = parse({ "--kv-remote", endpoint }, params) && params.kv_gpu >= 0 &&
            (size_t) params.kv_gpu < params.devices.size() && params.devices[params.kv_gpu] == rpc;
        const llama_model_params mparams = common_model_params_to_llama(params);
        ok = ok && mparams.kv_gpu == params.kv_gpu && mparams.tokenize_on_kv_gpu;
        for (const auto & bad : std::vector<std::vector<std::string>>{
                { "--kv-remote", endpoint, "-sm", "tensor" },
                { "--kv-remote", endpoint, "-nkvo" },
                { "--kv-remote", ggml_backend_dev_name(gpu) },
            }) {
            common_params params_bad;
            if (parse(bad, params_bad)) {
                ok = false;
                LOG("KV remote RPC arguments: accepted %s %s\n", bad[0].c_str(), bad.back().c_str());
            }
        }
        LOG("KV remote RPC arguments: %s\n", ok ? "OK" : "FAIL");
        all_ok = all_ok && ok;
    }

    std::filesystem::remove_all(dir);
    return all_ok ? 0 : 1;
}

// tensor parallelism over two RPC servers on threads of this process (127.0.0.1)
// the all-reduce runs between the two servers, the logits must match the local GPU
static int test_tensor_rpc(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend, const char * argv0) {
    std::vector<std::pair<llm_arch, bool>> archs; // arch, moe
    for (const auto & am : { std::make_pair(LLM_ARCH_QWEN35, false), std::make_pair(LLM_ARCH_QWEN35MOE, true),
                             std::make_pair(LLM_ARCH_INKLING2, true), std::make_pair(LLM_ARCH_INKLING2_LOOP, true) }) {
        if (arch_matches(arch_filter, am.first)) {
            archs.push_back(am);
        }
    }
    if (archs.empty()) {
        return 0;
    }
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("RPC");
    if (gpu == nullptr || reg == nullptr) {
        LOG("Tensor RPC: SKIP (%s)\n", gpu == nullptr ? "no GPU" : "no RPC backend");
        return 0;
    }
    // one GPU per server: with the async all-reduce each GPU waits for the other rank, and two
    // servers on one Metal device share one queue (GGML_METAL_DEVICES=2 gives two)
    ggml_backend_dev_t gpu2 = target_backend == nullptr ? get_gpu(nullptr, gpu) : nullptr;
    if (gpu2 == nullptr) {
        gpu2 = gpu;
        setenv("GGML_RPC_COMM_SYNC", "1", 1);
        LOG("Tensor RPC: one GPU, the servers use the blocking all-reduce\n");
    }
    auto start_server_fn = (decltype(ggml_backend_rpc_start_server) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_start_server");
    auto add_server_fn   = (decltype(ggml_backend_rpc_add_server) *)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_add_server");
    GGML_ASSERT(start_server_fn && add_server_fn);

    // two servers on ports p and p+1, rank 0 listens for rank 1 on p+1000
    std::random_device rd;
    const int port0 = 40000 + (int) (rd() % 18000);
    std::vector<ggml_backend_dev_t> rpcs;
    for (int i = 0; i < 2; i++) {
        const std::string endpoint = "127.0.0.1:" + std::to_string(port0 + i);
        ggml_backend_dev_t dev = i == 0 ? gpu : gpu2;
        std::thread([start_server_fn, endpoint, dev]() mutable {
            start_server_fn(endpoint.c_str(), nullptr, 4, 1, &dev);
        }).detach();
        ggml_backend_reg_t reg_server = nullptr;
        for (int j = 0; j < 400 && reg_server == nullptr; j++) {
            reg_server = add_server_fn(endpoint.c_str());
            if (reg_server == nullptr) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        }
        if (reg_server == nullptr) {
            LOG("Tensor RPC: FAIL (the RPC server on %s did not start)\n", endpoint.c_str());
            return 1;
        }
        rpcs.push_back(ggml_backend_reg_dev_get(reg_server, 0));
    }

    // the servers log from their own threads; errors also go to the previous log, they explain an abort
    struct log_capture {
        std::mutex        mutex;
        std::string       text;
        ggml_log_callback cb_old = nullptr;
        void *            ud_old = nullptr;
    };

    // --tp-host: rank 0 as a server thread of this process on the first GPU (as llama-cli starts it), the second server as rank 1;
    // needs two GPUs, as --tp-host serves the first one, which must not be the GPU of rank 1
    std::vector<ggml_backend_dev_t> tp_devs;
    if (gpu2 != gpu) {
        const std::string tp_host = "127.0.0.1:" + std::to_string(port0 + 2);
        const std::string remote  = "127.0.0.1:" + std::to_string(port0 + 1);
        std::vector<std::string> args = { "test", "-m", "unused.gguf", "-sm", "tensor", "--tp-host", tp_host, "--rpc", remote };
        std::vector<char *> argv;
        for (std::string & a : args) {
            argv.push_back(a.data());
        }
        common_params params;
        if (!common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_COMMON)) {
            LOG("Tensor RPC --tp-host: FAIL (the arguments were rejected)\n");
            return 1;
        }
        for (ggml_backend_dev_t dev : params.devices) {
            if (dev != nullptr) {
                tp_devs.push_back(dev);
            }
        }
        // rank 0 is the new server, rank 1 the one given with --rpc
        if (tp_devs.size() != 2 || std::string(ggml_backend_dev_description(tp_devs[0])) != tp_host ||
                std::string(ggml_backend_dev_description(tp_devs[1])) != remote) {
            LOG("Tensor RPC --tp-host: FAIL (unexpected devices)\n");
            return 1;
        }
    }

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    bool all_ok = true;
    for (const auto & am : archs) {
        // an expert FFN of 512, so that each server computes a slice of every expert, also with 3:1 (384/128);
        // a server with no rows of a tensor would send its sum through this process
        gguf_context_ptr gguf_ctx = get_gguf_ctx(am.first, am.second, 0, 512);
        std::vector<float> logits_ref;
        {
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            logits_ref = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
        }
        auto run_case = [&](const char * name, const std::vector<ggml_backend_dev_t> & devs, const std::vector<float> & ts) {
            log_capture log;
            ggml_log_callback log_cb;
            void * log_ud;
            llama_log_get(&log_cb, &log_ud);
            log.cb_old = log_cb;
            log.ud_old = log_ud;
            llama_log_set([](ggml_log_level level, const char * text, void * ud) {
                log_capture * lc = (log_capture *) ud;
                std::lock_guard<std::mutex> lock(lc->mutex);
                lc->text.append(text);
                if (level == GGML_LOG_LEVEL_ERROR && lc->cb_old != nullptr) {
                    lc->cb_old(level, text, lc->ud_old);
                }
            }, &log);
            bool ok = true;
            std::string detail;
            try {
                auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, devs, LLAMA_SPLIT_MODE_TENSOR,
                    nullptr, 0, {}, ts.empty() ? nullptr : ts.data());
                const std::vector<float> logits = get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
                const double nmse_val = nmse(logits_ref, logits);
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail = buf;
                // the same GPU kernels as the reference: right sums give at most ~2e-8 here (bf16 on the wire for the prompt);
                // without the peer's partial it is 2.5e-6 or more (inkling2, whose experts add little to the logits)
                ok = nmse_val <= 1e-7;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            llama_log_set(log_cb, log_ud);

            // the sums must go between the servers, not through this process
            std::lock_guard<std::mutex> lock(log.mutex);
            if (log.text.find("pairwise communicator initialized") == std::string::npos) {
                ok = false;
                detail += ", the servers did not connect to each other";
            }
            // with a GPU per server, the GPUs must not stop for the sums
            if (gpu2 != gpu && log.text.find("pairwise communicator (async,") == std::string::npos) {
                ok = false;
                detail += ", the servers did not use the async all-reduce";
            }
            if (log.text.find("using the fallback") != std::string::npos) {
                ok = false;
                detail += ", some sums went through this process";
            }
            LOG("Tensor RPC %s, 2 ranks %s: %s (%s)\n", llama_arch_name(am.first), name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        };
        run_case("1:1", rpcs, {});
        run_case("3:1", rpcs, { 3.0f, 1.0f });
        if (!tp_devs.empty()) {
            run_case("--tp-host", tp_devs, {});
        }
    }

#ifndef _WIN32
    // ranks that pick different experts must stop the run and name the layer: a child process where rank 1
    // changes the hash of its ids (the hook does nothing else); the client aborts once a server stops
    const bool has_moe = std::any_of(archs.begin(), archs.end(), [](const auto & am) { return am.first == LLM_ARCH_QWEN35MOE; });
    if (has_moe && std::getenv("GGML_RPC_COMM_TEST_IDS_FLIP") == nullptr) {
        const std::string cmd = std::string("GGML_RPC_COMM_TEST_IDS_FLIP=1 GGML_RPC_COMM_TIMEOUT_MS=5000 '") + argv0 +
            "' --rpc -a '^qwen35moe$' 2>&1";
        std::string out;
        int status = -1;
        if (FILE * p = popen(cmd.c_str(), "r")) {
            char line[4096];
            while (fgets(line, sizeof(line), p) != nullptr) {
                out += line;
            }
            status = pclose(p);
        }
        const bool message = out.find("picked different experts in ffn_moe_topk-") != std::string::npos;
        const bool ok = status != 0 && message;
        LOG("Tensor RPC qwen35moe, different expert ids: %s (child status %d%s)\n", ok ? "OK" : "FAIL", status,
            message ? "" : ", no mismatch message");
        all_ok = all_ok && ok;
    }
#endif
    return all_ok ? 0 : 1;
}

// each all-reduce costs a round trip between the laptops: with -sm tensor a layer must sync twice with split attention
// (the shared experts go into the sum of the routed experts) and once with --tp-attn mirror
static int test_tensor_syncs(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    std::vector<std::pair<llm_arch, bool>> archs; // arch, moe
    for (const auto & am : { std::make_pair(LLM_ARCH_QWEN35, false), std::make_pair(LLM_ARCH_QWEN35MOE, true),
                             std::make_pair(LLM_ARCH_INKLING2, true), std::make_pair(LLM_ARCH_INKLING2_LOOP, true) }) {
        if (arch_matches(arch_filter, am.first)) {
            archs.push_back(am);
        }
    }
    if (archs.empty()) {
        return 0;
    }
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    ggml_backend_dev_t gpu2 = target_backend == nullptr ? get_gpu(nullptr, gpu) : nullptr;
    if (gpu == nullptr || gpu2 == nullptr) {
        LOG("Tensor syncs: SKIP (needs two GPUs, GGML_METAL_DEVICES=2 gives two)\n");
        return 0;
    }

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);
    bool all_ok = true;
    for (const auto & am : archs) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(am.first, am.second, 0, 256);
        // inkling2 always mirrors attention; it pads the vocab and cuts the logits, so its output is mirrored too
        const bool is_inkling  = am.first == LLM_ARCH_INKLING2 || am.first == LLM_ARCH_INKLING2_LOOP;
        const bool splits_attn = llama_arch_sm_tensor_splits_attn(am.first);
        for (const llama_tp_attn tp_attn : { LLAMA_TP_ATTN_SPLIT, LLAMA_TP_ATTN_MIRROR }) {
            const bool attn_split = splits_attn && tp_attn == LLAMA_TP_ATTN_SPLIT;
            uint32_t n_layer = 0; // the layer passes, with the loop of inkling2_loop unrolled
            size_t   expected = 0;

            std::string log;
            ggml_log_callback log_cb;
            void * log_ud;
            llama_log_get(&log_cb, &log_ud);
            llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);
            bool ok = true;
            std::string detail;
            try {
                auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu, gpu2 }, LLAMA_SPLIT_MODE_TENSOR,
                    nullptr, 0, {}, nullptr, 0, nullptr, tp_attn);
                n_layer  = (uint32_t) llama_model_n_layer(model_and_ctx.first.get());
                expected = (attn_split ? 2 : 1) * (size_t) n_layer;
                get_logits(model_and_ctx.first.get(), model_and_ctx.second.get(), tokens);
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            llama_log_set(log_cb, log_ud);

            // the meta backend logs the count each time it changes
            std::vector<size_t> counts;
            const std::string key = " sub-graphs, ";
            for (size_t pos = log.find(key); pos != std::string::npos; pos = log.find(key, pos + 1)) {
                counts.push_back(std::stoul(log.substr(pos + key.size())));
            }
            if (ok && counts.empty()) {
                ok = false;
                detail = "the meta backend logged no all-reduce count";
            }
            for (const size_t n : counts) {
                if (n != expected) {
                    ok = false;
                    detail = "a graph has " + std::to_string(n) + " all-reduces";
                    break;
                }
            }
            // the load log gives the share of each class after rounding
            const size_t pos_split = log.find("tensor split: ");
            const std::string split_line = pos_split == std::string::npos ? "" : log.substr(pos_split, log.find('\n', pos_split) - pos_split);
            const std::string attn_expected = attn_split ? "attention 50/50" : "attention mirrored";
            const std::string out_expected  = is_inkling ? "output mirrored" : "output 50/50";
            // the dense FFN of 384 rounds to 128/256 in both layers, as each layer type rotates the rounding on its own
            if (ok && (split_line.find(am.second ? "experts 50/50" : "experts ") == std::string::npos ||
                    split_line.find(attn_expected) == std::string::npos || split_line.find(out_expected) == std::string::npos ||
                    (am.first == LLM_ARCH_QWEN35MOE && split_line.find("shared experts 50/50") == std::string::npos))) {
                ok = false;
                detail = "unexpected shares: '" + split_line + "'";
            }
            LOG("Tensor syncs %s, --tp-attn %s: %s (%zu all-reduces for %u layer passes%s%s)\n", llama_arch_name(am.first),
                tp_attn == LLAMA_TP_ATTN_SPLIT ? "split" : "mirror", ok ? "OK" : "FAIL", expected, n_layer,
                detail.empty() ? "" : ", ", detail.c_str());
            all_ok = all_ok && ok;
        }
    }
    return all_ok ? 0 : 1;
}

// --fit with -sm tensor: each device is measured with its own share, and only the context size changes
static int test_tensor_fit(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    std::vector<llm_arch> archs;
    for (const llm_arch arch : { LLM_ARCH_QWEN35MOE, LLM_ARCH_INKLING2 }) {
        if (arch_matches(arch_filter, arch)) {
            archs.push_back(arch);
        }
    }
    if (archs.empty()) {
        return 0;
    }
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    ggml_backend_dev_t gpu2 = target_backend == nullptr ? get_gpu(nullptr, gpu) : nullptr;
    if (gpu == nullptr || gpu2 == nullptr) {
        LOG("Tensor fit: SKIP (needs two GPUs, GGML_METAL_DEVICES=2 gives two)\n");
        return 0;
    }
    constexpr int64_t MiB         = 1024*1024;
    constexpr uint32_t n_ctx_train = 262144;
    constexpr uint32_t n_ctx_min   = 4096;
    const ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;

    bool all_ok = true;
    for (const llm_arch arch : archs) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 0, 256);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(), n_ctx_train);
        const std::string path = get_tmp_gguf_path();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }
        const std::vector<std::string> paths = { path };

        std::vector<int64_t> ctx_split; // context memory per device with split attention
        for (const llama_tp_attn tp_attn : { LLAMA_TP_ATTN_SPLIT, LLAMA_TP_ATTN_MIRROR }) {
            const char * mode = tp_attn == LLAMA_TP_ATTN_SPLIT ? "split" : "mirror";
            std::vector<ggml_backend_dev_t> devs_param = { gpu, gpu2, nullptr };
            llama_model_params mparams = llama_model_default_params();
            mparams.devices    = devs_param.data();
            mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            mparams.tp_attn    = tp_attn;
            mparams.progress_callback = silent_model_load_progress;
            llama_context_params cparams = llama_context_default_params();
            cparams.n_seq_max = 1;

            auto measure = [&](uint32_t n_ctx) {
                llama_context_params cp = cparams;
                cp.n_ctx = n_ctx;
                std::vector<ggml_backend_dev_t> devs;
                uint32_t ngl = 0, nct = 0, nex = 0;
                common_device_memory_data_vec dmds = common_get_device_memory_data(paths, &mparams, &cp, devs, ngl, nct, nex, log_level);
                if (devs.size() != 2 || devs[0] != gpu || devs[1] != gpu2) {
                    throw std::runtime_error("the measurement is not per device");
                }
                return dmds;
            };
            auto used = [](const common_device_memory_data & d) { return int64_t(d.model + d.context + d.compute); };

            bool ok = true;
            std::string detail;
            try {
                const common_device_memory_data_vec dmd_max = measure(n_ctx_train);
                const common_device_memory_data_vec dmd_q   = measure(n_ctx_train/4);

                // each device holds only its share of the split weights, less than the whole model (one GPU plus the host)
                common_device_memory_data_vec dmd_one;
                {
                    std::vector<ggml_backend_dev_t> devs_one = { gpu, nullptr };
                    llama_model_params mp = llama_model_default_params();
                    mp.devices = devs_one.data();
                    mp.progress_callback = silent_model_load_progress;
                    llama_context_params cp = cparams;
                    cp.n_ctx = n_ctx_train;
                    std::vector<ggml_backend_dev_t> devs;
                    uint32_t ngl = 0, nct = 0, nex = 0;
                    dmd_one = common_get_device_memory_data(paths, &mp, &cp, devs, ngl, nct, nex, log_level);
                }
                const size_t model_whole = dmd_one[0].model + dmd_one.back().model;
                for (size_t j = 0; j < 2; j++) {
                    if (!(dmd_max[j].model > 0 && dmd_max[j].model < model_whole)) {
                        throw std::runtime_error(string_format("device %zu holds %zu of %zu model bytes", j, dmd_max[j].model, model_whole));
                    }
                }
                // mirrored attention keeps the whole KV cache on each device, split attention half of it
                if (tp_attn == LLAMA_TP_ATTN_SPLIT) {
                    ctx_split = { int64_t(dmd_max[0].context), int64_t(dmd_max[1].context) };
                } else if (arch == LLM_ARCH_QWEN35MOE) {
                    for (size_t j = 0; j < 2; j++) {
                        if (int64_t(dmd_max[j].context) <= ctx_split[j]) {
                            throw std::runtime_error(string_format("mirror context %zu <= split context %" PRId64, dmd_max[j].context, ctx_split[j]));
                        }
                    }
                }

                // targets that leave room for exactly a quarter of the trained context on each device
                std::vector<size_t> margins(llama_max_devices(), 0);
                for (size_t j = 0; j < 2; j++) {
                    margins[j] = size_t(dmd_q[j].free - used(dmd_q[j]));
                }
                std::vector<float> ts(llama_max_devices(), 0.0f);
                std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides());
                llama_context_params cp = cparams;
                cp.n_ctx = 0;
                llama_model_params mp = mparams;
                const common_params_fit_status status = common_fit_params(paths, &mp, &cp, ts.data(), tbo.data(), margins.data(), n_ctx_min, nullptr, log_level);
                if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS || cp.n_ctx > n_ctx_train/4 + 256 || cp.n_ctx < n_ctx_train/4 - n_ctx_train/16) {
                    throw std::runtime_error(string_format("fit gave status %d and a context of %u, expected about %u", status, cp.n_ctx, n_ctx_train/4));
                }
                const uint32_t n_ctx_fit = cp.n_ctx;

                // no room at all: fails, with the context at the minimum
                for (size_t j = 0; j < 2; j++) {
                    margins[j] = size_t(dmd_q[j].free);
                }
                cp.n_ctx = 0;
                mp = mparams;
                const common_params_fit_status status_none = common_fit_params(paths, &mp, &cp, ts.data(), tbo.data(), margins.data(), n_ctx_min, nullptr, log_level);
                if (status_none != COMMON_PARAMS_FIT_STATUS_FAILURE || cp.n_ctx != n_ctx_min) {
                    throw std::runtime_error(string_format("without room fit gave status %d and a context of %u", status_none, cp.n_ctx));
                }

                // the estimate without allocating matches the memory of a loaded model on each device
                cp = cparams;
                cp.n_ctx = n_ctx_min;
                const std::vector<common_memory_breakdown_row> rows_est = common_fit_measure(paths, &mparams, &cp, nullptr, nullptr, log_level);
                llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
                llama_context_ptr lctx(model ? llama_init_from_model(model.get(), cp) : nullptr);
                if (!lctx) {
                    throw std::runtime_error("failed to load the model");
                }
                const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(lctx.get());
                double worst = 0.0;
                for (size_t j = 0; j < 2; j++) {
                    if (rows[j].kind != common_memory_breakdown_row::DEVICE || rows_est[j].kind != common_memory_breakdown_row::DEVICE) {
                        throw std::runtime_error("the breakdown has no row per device");
                    }
                    const std::pair<size_t, size_t> pairs[3] = {
                        { rows[j].model, rows_est[j].model }, { rows[j].context, rows_est[j].context }, { rows[j].compute, rows_est[j].compute } };
                    for (const auto & [real, est] : pairs) {
                        const double err = std::fabs(double(real) - double(est)) / std::max<double>(double(real), MiB);
                        worst = std::max(worst, err);
                    }
                }
                if (worst > 0.02) {
                    throw std::runtime_error(string_format("the estimate is %.1f%% off a loaded model", 100.0*worst));
                }
                detail = string_format("context %u of %u for a quarter of the room, model/device %zu/%zu MiB, estimate within %.2f%%",
                    n_ctx_fit, n_ctx_train, size_t(dmd_max[0].model/MiB), size_t(dmd_max[1].model/MiB), 100.0*worst);
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            LOG("Tensor fit %s %s: %s (%s)\n", llama_arch_name(arch), mode, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }
        std::filesystem::remove(path);
    }
    return all_ok ? 0 : 1;
}

// LongHaul over two GPUs, measured without allocating: --fit lowers the context until each device fits, not only their sum,
// and with -sm none the cache size per device follows main_gpu
static int test_longhaul_fit(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_QWEN35MOE;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    ggml_backend_dev_t gpu2 = target_backend == nullptr ? get_gpu(nullptr, gpu) : nullptr;
    if (gpu == nullptr || gpu2 == nullptr) {
        LOG("LongHaul fit: SKIP (needs two GPUs, GGML_METAL_DEVICES=2 gives two)\n");
        return 0;
    }
    constexpr size_t   MiB         = 1024*1024;
    constexpr uint32_t n_ctx_train = 262144;
    constexpr uint32_t n_ctx_min   = 4096;
    const ggml_log_level log_level = GGML_LOG_LEVEL_ERROR;

    // enough layers for a full attention layer, and so a KV cache, on each GPU
    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true, 8);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(), n_ctx_train);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(), 16);
    const std::string path = get_tmp_gguf_path();
    {
        llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
    }
    const std::vector<std::string> paths = { path };

    std::vector<ggml_backend_dev_t> devs_param = { gpu, gpu2, nullptr };
    std::vector<float> ts(llama_max_devices(), 0.0f);
    ts[0] = 1.0f;
    ts[1] = 1.0f;
    llama_model_params mparams = llama_model_default_params();
    mparams.devices      = devs_param.data();
    mparams.tensor_split = ts.data();
    mparams.progress_callback = silent_model_load_progress;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_seq_max = 1;
    cparams.longhaul_cache_size = 64*MiB;

    auto measure = [&](const llama_model_params & mp, const llama_context_params & cparams_base, uint32_t n_ctx) {
        llama_context_params cp = cparams_base;
        cp.n_ctx = n_ctx;
        std::vector<ggml_backend_dev_t> devs;
        uint32_t ngl = 0, nct = 0, nex = 0;
        return common_get_device_memory_data(paths, &mp, &cp, devs, ngl, nct, nex, log_level);
    };
    auto used = [](const common_device_memory_data & d) { return d.model + d.context + d.compute; };

    bool all_ok = true;
    for (size_t j_short = 0; j_short < 2; j_short++) {
        bool ok = true;
        std::string detail;
        try {
            const common_device_memory_data_vec dmd_max = measure(mparams, cparams, n_ctx_train);
            const common_device_memory_data_vec dmd_q   = measure(mparams, cparams, n_ctx_train/4);
            if (used(dmd_max[j_short]) <= used(dmd_q[j_short])) {
                throw std::runtime_error(string_format("the memory of device %zu does not depend on the context", j_short));
            }
            // one device has room for a quarter of the trained context, the other one for much more than all of it
            std::vector<size_t> margins(llama_max_devices(), 0);
            margins[j_short] = dmd_q[j_short].free - used(dmd_q[j_short]);

            std::vector<llama_model_tensor_buft_override> tbo(llama_max_tensor_buft_overrides());
            std::vector<float> ts_fit(llama_max_devices(), 0.0f);
            llama_model_params   mp = mparams;
            llama_context_params cp = cparams;
            cp.n_ctx = 0;
            const common_params_fit_status status = common_fit_params(paths, &mp, &cp, ts_fit.data(), tbo.data(), margins.data(), n_ctx_min, nullptr, log_level);
            if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS || cp.n_ctx > n_ctx_train/4 + 256 || cp.n_ctx < n_ctx_train/4 - n_ctx_train/16) {
                throw std::runtime_error(string_format("fit gave status %d and a context of %u, expected about %u", status, cp.n_ctx, n_ctx_train/4));
            }
            detail = string_format("context %u of %u", cp.n_ctx, n_ctx_train);
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("LongHaul fit, device %zu is short: %s (%s)\n", j_short, ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }

    // the sizes are in the order of the devices given to the model, which keeps only main_gpu
    for (int32_t main_gpu = 0; main_gpu < 2; main_gpu++) {
        bool ok = true;
        std::string detail;
        try {
            llama_model_params mp = mparams;
            mp.split_mode = LLAMA_SPLIT_MODE_NONE;
            mp.main_gpu   = main_gpu;

            // the smaller size of the two is the one of main_gpu, both hold less than all experts
            std::vector<size_t> sizes(llama_max_devices(), 0);
            sizes[main_gpu]     = 8*MiB;
            sizes[1 - main_gpu] = 16*MiB;
            llama_context_params cp = cparams;
            cp.longhaul_cache_sizes = sizes.data();
            const size_t context_sizes = measure(mp, cp, n_ctx_min)[0].context;

            // the same cache as a total
            cp.longhaul_cache_sizes = nullptr;
            cp.longhaul_cache_size  = 8*MiB;
            const size_t context_ref = measure(mp, cp, n_ctx_min)[0].context;
            cp.longhaul_cache_size  = 16*MiB;
            const size_t context_other = measure(mp, cp, n_ctx_min)[0].context;
            if (context_ref == context_other) {
                throw std::runtime_error("the memory does not depend on the cache size");
            }
            if (context_sizes != context_ref) {
                throw std::runtime_error(string_format("%zu bytes, expected %zu", context_sizes, context_ref));
            }
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("LongHaul cache size per device, -sm none -mg %d: %s%s%s\n", main_gpu, ok ? "OK" : "FAIL", detail.empty() ? "" : ", ", detail.c_str());
        all_ok = all_ok && ok;
    }

    std::filesystem::remove(path);
    return all_ok ? 0 : 1;
}

// a DSpark draft reads the inputs of some target layers: from host copies, or from a device buffer of the target;
// with a tensor split target both must work (the draft on its own GPU falls back to the host copies)
static int test_tensor_layer_inp(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    std::vector<llm_arch> archs;
    for (const llm_arch arch : { LLM_ARCH_QWEN35, LLM_ARCH_QWEN35MOE }) { // the archs that record layer inputs
        if (arch_matches(arch_filter, arch)) {
            archs.push_back(arch);
        }
    }
    if (archs.empty()) {
        return 0;
    }
    ggml_backend_dev_t gpu  = get_gpu(target_backend, nullptr);
    ggml_backend_dev_t gpu2 = target_backend == nullptr ? get_gpu(nullptr, gpu) : nullptr;
    if (gpu == nullptr || gpu2 == nullptr) {
        LOG("Tensor layer inputs: SKIP (needs two GPUs, GGML_METAL_DEVICES=2 gives two)\n");
        return 0;
    }

    const std::vector<llama_token> tokens = get_tokens(64, 128, seed);
    const uint32_t lids[] = { 0, 1 };
    bool all_ok = true;
    for (const llm_arch arch : archs) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, arch == LLM_ARCH_QWEN35MOE, 0, 256);
        // returns the logits, and the layer inputs from the host copies unless dev
        auto run = [&](const std::vector<ggml_backend_dev_t> & devs, llama_split_mode split_mode, bool dev,
                std::vector<std::vector<float>> & inps) {
            auto model_and_ctx = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, devs, split_mode);
            llama_context * lctx = model_and_ctx.second.get();
            for (const uint32_t lid : lids) {
                llama_set_embeddings_layer_inp(lctx, lid, true);
            }
            if (dev) {
                llama_set_embeddings_layer_inp_dev(lctx, true);
            }
            std::vector<float> logits = get_logits(model_and_ctx.first.get(), lctx, tokens);
            inps.clear();
            if (!dev) {
                const size_t n = (size_t) llama_model_n_embd(model_and_ctx.first.get())*tokens.size();
                for (const uint32_t lid : lids) {
                    const float * inp = llama_get_embeddings_layer_inp(lctx, lid);
                    if (inp == nullptr) {
                        throw std::runtime_error("layer input " + std::to_string(lid) + " not extracted");
                    }
                    inps.emplace_back(inp, inp + n);
                }
            }
            return logits;
        };
        bool ok = true;
        std::string detail;
        try {
            std::vector<std::vector<float>> inps_ref;
            std::vector<std::vector<float>> inps_meta;
            std::vector<std::vector<float>> inps_dev;
            const std::vector<float> logits_ref  = run({ gpu },       LLAMA_SPLIT_MODE_LAYER,  false, inps_ref);
            const std::vector<float> logits_meta = run({ gpu, gpu2 }, LLAMA_SPLIT_MODE_TENSOR, false, inps_meta);
            const std::vector<float> logits_dev  = run({ gpu, gpu2 }, LLAMA_SPLIT_MODE_TENSOR, true,  inps_dev);
            double worst = std::max(nmse(logits_ref, logits_meta), nmse(logits_ref, logits_dev));
            for (size_t k = 0; k < inps_ref.size(); k++) {
                worst = std::max(worst, nmse(inps_ref[k], inps_meta[k]));
            }
            char buf[48];
            snprintf(buf, sizeof(buf), "worst NMSE %.2e", worst);
            detail = buf;
            ok = worst <= 1e-6;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("Tensor layer inputs %s: %s (%s)\n", llama_arch_name(arch), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }
    return all_ok ? 0 : 1;
}

// Ling 2 ropes half of each head with rotate_half (NEOX)
// Ling 3 rotates adjacent pairs: a bailingmoe3 model ropes with NORM (one position per token) even with the mrope sections of the VL files
static int test_rope_type(const std::string & arch_filter, const size_t seed, const float stdev) {
    struct rope_case {
        llm_arch        arch;
        llama_rope_type type;
    };
    const rope_case cases[] = {
        { LLM_ARCH_BAILINGMOE2, LLAMA_ROPE_TYPE_NEOX },
        { LLM_ARCH_BAILINGMOE3, LLAMA_ROPE_TYPE_NORM },
    };
    bool all_ok = true;
    for (const rope_case & rc : cases) {
        if (!arch_matches(arch_filter, rc.arch)) {
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(rc.arch, true);
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
        const bool ok = llama_model_rope_type(model.get()) == rc.type;
        LOG("Rope type %s: %s\n", llama_arch_name(rc.arch), ok ? "OK" : "FAIL");
        all_ok = all_ok && ok;
    }
    return all_ok ? 0 : 1;
}

struct kv_shift_move {
    llama_pos p0;
    llama_pos p1;
    llama_pos delta;
};

static void decode_range(llama_context * lctx, const llama_token * tokens, uint32_t n_tokens, llama_pos pos0, llama_seq_id seq_id, bool output) {
    common_batch batch(lctx);
    for (uint32_t i = 0; i < n_tokens; i++) {
        batch.add(tokens[i], pos0 + i, seq_id, output || i == n_tokens - 1);
    }
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        throw std::runtime_error("failed to decode batch");
    }
}

// the raw attention scores of each layer are linear in K, unlike the logits they do not depend on how sharp the attention is
struct kq_capture {
    bool active = false;
    std::vector<std::pair<std::string, std::vector<float>>> data;
};

// the scores are compared cell by cell, so the cells of the probe must match: prefix and probe fit in the SWA window,
// otherwise the probe can reuse a masked SWA cell in one run and not in the other
static bool kq_capture_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    kq_capture * cap = (kq_capture *) user_data;
    const char * name = ggml_get_name(t);
    const bool want = cap->active && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
        (strncmp(name, "kq-", 3) == 0 || strncmp(name, "indexer_kq-", 11) == 0 || strncmp(name, "indexer_score-", 14) == 0);
    if (ask) {
        return want;
    }
    if (want) {
        std::vector<float> buf(ggml_nelements(t));
        ggml_backend_tensor_get(t, buf.data(), 0, ggml_nbytes(t));
        auto it = std::find_if(cap->data.begin(), cap->data.end(), [&](const auto & e) { return e.first == name; });
        if (it == cap->data.end()) {
            cap->data.emplace_back(name, std::move(buf));
        } else {
            it->second = std::move(buf);
        }
    }
    return true;
}

struct kq_diff {
    double      worst = 0.0;
    std::string first_bad; // first tensor above the threshold, later layers can inherit its error through Q
    std::string bad;       // all tensors above the threshold, with their nmse
};

static kq_diff compare_kq(const std::vector<std::pair<std::string, std::vector<float>>> & ref,
                          const std::vector<std::pair<std::string, std::vector<float>>> & cur, double thold) {
    if (ref.size() != cur.size()) {
        throw std::runtime_error("kq tensor count mismatch");
    }
    kq_diff res;
    for (size_t i = 0; i < ref.size(); i++) {
        if (ref[i].first != cur[i].first || ref[i].second.size() != cur[i].second.size()) {
            throw std::runtime_error("kq tensor mismatch: " + ref[i].first);
        }
        double mse_a_b = 0.0;
        double mse_a_0 = 0.0;
        for (size_t j = 0; j < ref[i].second.size(); j++) {
            const double a = ref[i].second[j];
            const double b = cur[i].second[j];
            // masked rows may hold -inf in both
            if (!std::isfinite(a) && a == b) {
                continue;
            }
            mse_a_b += (a - b)*(a - b);
            mse_a_0 += a*a;
        }
        const double val = mse_a_b == 0.0 ? 0.0 : mse_a_0 == 0.0 ? INFINITY : mse_a_b/mse_a_0;
        res.worst = std::max(res.worst, std::isnan(val) ? INFINITY : val);
        if (!(val <= thold)) {
            if (res.first_bad.empty()) {
                res.first_bad = ref[i].first;
            }
            char buf[64];
            snprintf(buf, sizeof(buf), " %s=%.1e", ref[i].first.c_str(), val);
            res.bad += buf;
        }
    }
    return res;
}

// decodes the prefix at pos_prefix, applies each step of moves with its own K-shift and returns the logits of the probe at pos_probe
static std::vector<float> get_logits_kv_shift(
        llama_model * model, llama_context * lctx, kq_capture & cap, const std::vector<llama_token> & prefix, const std::vector<llama_token> & probe,
        llama_pos pos_prefix, const std::vector<std::vector<kv_shift_move>> & steps, llama_pos pos_probe) {
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_memory_t mem = llama_get_memory(lctx);

    cap.data.clear();
    llama_memory_clear(mem, true);
    decode_range(lctx, prefix.data(), prefix.size(), pos_prefix, 0, false);

    for (size_t i = 0; i < steps.size(); i++) {
        for (const kv_shift_move & mv : steps[i]) {
            llama_memory_seq_add(mem, 0, mv.p0, mv.p1, mv.delta);
        }
        // there is no public API to apply a pending shift, a decode of a throwaway token in seq 1 does it
        if (i + 1 < steps.size()) {
            decode_range(lctx, probe.data(), 1, 0, 1, false);
            llama_memory_seq_rm(mem, 1, -1, -1);
        }
    }

    cap.active = true;
    decode_range(lctx, probe.data(), probe.size(), pos_probe, 0, true);
    cap.active = false;

    std::vector<float> ret;
    ret.reserve(probe.size()*n_vocab);
    for (uint32_t i = 0; i < probe.size(); i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return ret;
}

// a K-shift is correct if decoding at [d, d+n) and shifting by -d gives the same probe logits as decoding at [0, n)
static int test_kv_shift(const std::string & arch_filter, const size_t seed, const float stdev, const int verbosity) {
    struct user_data_t {
        struct {
            ggml_log_callback callback;
            void * user_data;
        } log_old;

        int verbosity;

        user_data_t(int verbosity) : verbosity(verbosity) {
            llama_log_get(&log_old.callback, &log_old.user_data);
        }
    };
    user_data_t ud(verbosity);

    llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
        const user_data_t * ud = (const user_data_t *) user_data;
        int verbosity = common_log_get_verbosity(level);
        if (verbosity <= ud->verbosity) {
            ud->log_old.callback(level, text, ud->log_old.user_data);
        }
    }, &ud);

    // n_prefix + n_probe stays below the fixture SWA window (n_ctx/8 = 32)
    const uint32_t  n_prefix = 20;
    const uint32_t  n_probe  = 8;
    const llama_pos d        = 64;
    const llama_pos gap      = 4;

    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> prefix(tokens.begin(), tokens.begin() + n_prefix);
    const std::vector<llama_token> probe (tokens.begin() + n_prefix, tokens.end());

    const std::vector<std::vector<kv_shift_move>> steps_shift  = { { { d, d + (llama_pos) n_prefix, -d } } };
    const std::vector<std::vector<kv_shift_move>> steps_shift2 = { { { d, d + (llama_pos) n_prefix, -d/2 } }, { { d/2, d/2 + (llama_pos) n_prefix, -d/2 } } };
    // control: the second half of the prefix ends up gap positions too far, which tells if the probe is sensitive to K positions at all
    const std::vector<std::vector<kv_shift_move>> steps_ctrl   = { {
        { d,                           d + (llama_pos) n_prefix/2, -d       },
        { d + (llama_pos) n_prefix/2,  d + (llama_pos) n_prefix,   -d + gap },
    } };

    size_t max_arch_name_length = 0;
    for (const llm_arch & arch : llama_arch_all()) {
        max_arch_name_length = std::max(max_arch_name_length, strlen(llama_arch_name(arch)));
    }
    const std::string template_row = "|%" + std::to_string(max_arch_name_length) + "s|%6s|%10s|%10s|%10s|%10s|%s\n";

    size_t n_tests  = 0;
    size_t n_failed = 0;
    common_log_flush(common_log_main());
    LOG(template_row.c_str(), "Model arch.", "Config", "Shift kq", "Shift2 kq", "Logits", "Control kq", "Status");

    for (const llm_arch & arch : llama_arch_all()) {
        if (arch == LLM_ARCH_UNKNOWN || !arch_matches(arch_filter, arch) || !arch_supported(arch)) {
            continue;
        }
        if (arch == LLM_ARCH_DFLASH) {
            continue;
        }
        for (bool moe : {false, true}) {
            if (moe && !moe_implemented(arch)) {
                continue;
            }
            if (!moe && moe_mandatory(arch)) {
                continue;
            }
            const char * config_name = moe ? "MoE" : "Dense";

            const double thold = 1e-6;

            // at least 4 layers, so that "every 4th layer" patterns (NoPE, full attention) are covered
            const uint32_t n_layer_min = 4;
            gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, moe, n_layer_min);
            // different bases, so that a shift using the wrong one is caught
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE).c_str(),     20000.0f);
            gguf_set_val_f32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_FREQ_BASE_SWA).c_str(), 10000.0f);
            if (arch == LLM_ARCH_BAILINGMOE3) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), "bailingmoe3.kda.safe_gate") >= 0);
            }

            llama_model_ptr model;
            try {
                model = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            } catch (const std::exception & err) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;31mERROR\033[0m (model load)");
                n_tests++;
                n_failed++;
                continue;
            }
            // absolute position embeddings are not translation invariant, the comparison does not hold
            if (llama_model_rope_type(model.get()) == LLAMA_ROPE_TYPE_NONE) {
                LOG(template_row.c_str(), llama_arch_name(arch), config_name, "", "", "", "", "\033[1;33mSKIP\033[0m (no rope)");
                continue;
            }

            LOG("|%*s|%6s|", (int) max_arch_name_length, llama_arch_name(arch), config_name);
            fflush(stdout);

            llama_context_params ctx_params = llama_context_default_params();
            ctx_params.n_ctx           = 0;
            ctx_params.n_threads       = 4;
            ctx_params.n_threads_batch = 4;
            ctx_params.n_seq_max       = 2;
            ctx_params.kv_unified      = true;
            ctx_params.type_k          = GGML_TYPE_F32;
            ctx_params.type_v          = GGML_TYPE_F32;
            ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
            // differs from the SWA default, so that a shift using the wrong scale is caught
            ctx_params.rope_scaling_type = LLAMA_ROPE_SCALING_TYPE_LINEAR;
            ctx_params.rope_freq_scale   = 0.5f;
            kq_capture cap;
            ctx_params.cb_eval           = kq_capture_cb;
            ctx_params.cb_eval_user_data = &cap;

            ud.verbosity = LOG_LEVEL_OUTPUT;
            llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
            ud.verbosity = verbosity;
            if (!lctx) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (context)\n", "", "", "", "");
                continue;
            }
            llama_memory_t mem = llama_get_memory(lctx.get());
            if (mem == nullptr || !llama_memory_can_shift(mem)) {
                LOG("%10s|%10s|%10s|%10s|\033[1;33mSKIP\033[0m (no shift)\n", "", "", "", "");
                continue;
            }

            std::string status;
            char shift_str[16]  = "";
            char shift2_str[16] = "";
            char logits_str[16] = "";
            char ctrl_str[16]   = "";
            n_tests++;
            try {
                const std::vector<float> logits_ref = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, 0, {}, n_prefix);
                const auto kq_ref = cap.data;
                if (verbosity >= LOG_LEVEL_INFO) {
                    for (const auto & e : kq_ref) {
                        LOG("[%s: %zu] ", e.first.c_str(), e.second.size());
                    }
                }
                const std::vector<float> logits_shift = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift, n_prefix);
                const kq_diff diff_shift = compare_kq(kq_ref, cap.data, thold);
                get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_shift2, n_prefix);
                const kq_diff diff_shift2 = compare_kq(kq_ref, cap.data, thold);
                const std::vector<float> logits_ctrl = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix, probe, d, steps_ctrl, n_prefix + gap);
                const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, thold);

                const double nmse_logits = nmse(logits_ref, logits_shift);
                snprintf(shift_str,  sizeof(shift_str),  "%.2e", diff_shift.worst);
                snprintf(shift2_str, sizeof(shift2_str), "%.2e", diff_shift2.worst);
                snprintf(logits_str, sizeof(logits_str), "%.2e", nmse_logits);
                snprintf(ctrl_str,   sizeof(ctrl_str),   "%.2e", diff_ctrl.worst);

                if (kq_ref.empty()) {
                    status = "\033[1;33mSKIP\033[0m (no kq captured)";
                } else if (!diff_shift.first_bad.empty() || !diff_shift2.first_bad.empty()) {
                    n_failed++;
                    status = "\033[1;31mFAIL\033[0m" + (diff_shift.bad.empty() ? " x2:" + diff_shift2.bad : diff_shift.bad);
                } else if (!(diff_ctrl.worst > 10*thold)) {
                    status = "\033[1;33mOK\033[0m (low sensitivity)";
                } else {
                    status = "\033[1;32mOK\033[0m";
                }
            } catch (const std::exception & err) {
                n_failed++;
                status = std::string("\033[1;31mERROR\033[0m (") + err.what() + ")";
            }
            LOG("%10s|%10s|%10s|%10s|%s\n", shift_str, shift2_str, logits_str, ctrl_str, status.c_str());
        }
    }

    if (n_tests == 0) {
        LOG("Summary: no tests executed\n");
    } else if (n_failed == 0) {
        LOG("Summary: all %zu test(s) passed\n", n_tests);
    } else {
        LOG("Summary: %zu test(s) executed, %zu failed\n", n_tests, n_failed);
    }

    llama_log_set(ud.log_old.callback, ud.log_old.user_data);
    return n_failed == 0 ? 0 : 1;
}

// a context as get_model_and_ctx makes it, with the type of the KV cache and the sequences given; nullptr if it fails
static llama_context_ptr get_ctx(llama_model * model, const size_t longhaul_cache_size, const ggml_type type_kv, const uint32_t n_seq_max, const bool kv_unified) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx               = 0;
    ctx_params.n_threads           = 4;
    ctx_params.n_threads_batch     = 4;
    ctx_params.n_ubatch            = 64;
    ctx_params.type_k              = type_kv;
    ctx_params.type_v              = type_kv;
    ctx_params.n_seq_max           = n_seq_max;
    ctx_params.kv_unified          = kv_unified;
    ctx_params.longhaul_cache_size = longhaul_cache_size;
    return llama_context_ptr(llama_init_from_model(model, ctx_params));
}

// runs fn with the llama log written to a string instead of the terminal, returns the log
static std::string capture_log(const std::function<void()> & fn) {
    std::string log;
    ggml_log_callback log_cb;
    void * log_ud;
    llama_log_get(&log_cb, &log_ud);
    llama_log_set([](ggml_log_level, const char * text, void * ud) { ((std::string *) ud)->append(text); }, &log);
    try {
        fn();
    } catch (...) {
        llama_log_set(log_cb, log_ud);
        throw;
    }
    llama_log_set(log_cb, log_ud);
    return log;
}

// LongHaul with kolibri1: a dense lead layer, separate gate, up and down experts, a shared expert and the sparse attention of Kolibri-1.1
// a prompt of 400 tokens, then steps of 1 to 3 tokens, select top-k keys from the pool of blocks; the logits must match the in-memory model
static int test_longhaul_kolibri1(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_KOLIBRI1;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);

    // 400 > N_SINK + N_RECENT + top_k = 152, and 400 cells > the 32 cells of the pool, so both selections run
    const uint32_t n_prompt = 400;
    const uint32_t n_ctx    = 512;
    const std::vector<llama_token> tokens = get_tokens(n_prompt + 20, 128, seed);
    // more experts than used per token, so that the small caches evict
    const uint32_t n_expert      = 16;
    const uint32_t n_expert_used = 2;

    struct variant {
        ggml_type type_exps; // GGML_TYPE_COUNT: the default F32 experts
        bool      mixed;     // the last layer keeps F32 experts, a group of its own in the cache
        bool      sparse;    // false: Kolibri-1, no indexer keys
        ggml_type type_kv;
    };
    const std::vector<variant> variants = {
        { GGML_TYPE_COUNT, false, true,  GGML_TYPE_F16  },
        { GGML_TYPE_Q8_0,  true,  true,  GGML_TYPE_F16  },
        { GGML_TYPE_NVFP4, true,  true,  GGML_TYPE_F16  },
        { GGML_TYPE_COUNT, false, true,  GGML_TYPE_Q8_0 },
        { GGML_TYPE_COUNT, false, false, GGML_TYPE_F16  },
    };

    bool all_ok = true;
    for (const variant & v : variants) {
        std::string name = std::string(llama_arch_name(arch)) + (v.sparse ? "" : " Kolibri-1");
        if (v.type_exps != GGML_TYPE_COUNT) {
            name += std::string(" ") + ggml_type_name(v.type_exps);
        }
        if (v.mixed) {
            name += " + F32";
        }
        if (v.type_kv != GGML_TYPE_F16) {
            name += std::string(", KV ") + ggml_type_name(v.type_kv);
        }
        if (gpu == nullptr) {
            LOG("LongHaul %s: SKIP (no GPU)\n", name.c_str());
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(),     n_ctx);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(),      n_expert);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), n_expert_used);
        if (!v.sparse) {
            for (const llm_kv kv : { LLM_KV_ATTENTION_INDEXER_TOP_K, LLM_KV_ATTENTION_INDEXER_TYPES, LLM_KV_ATTENTION_KV_SOURCE_MAP,
                    LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE, LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS }) {
                GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), llama_arch_kv_name(arch, kv).c_str()) >= 0);
            }
        }

        const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
        const uint32_t n_dense = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_LEADING_DENSE_BLOCK_COUNT).c_str()));

        if (v.type_exps != GGML_TYPE_COUNT) {
            // quantized experts need rows that are a multiple of the block size
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), 64);
            for (uint32_t il = n_dense; il < n_layer; il++) {
                if (v.mixed && il == n_layer - 1) {
                    continue;
                }
                for (const char * e : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
                    ggml_tensor t;
                    memset(&t, 0, sizeof(ggml_tensor));
                    t.type = v.type_exps;
                    ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, e);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                }
            }
        }

        const std::string path = get_tmp_gguf_path();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }

        uint32_t n_expert_file = 0;
        const std::vector<expert_group> groups = get_expert_groups(path, arch, n_expert_file);
        GGML_ASSERT(n_expert_file == n_expert);
        GGML_ASSERT(groups.size() == (v.mixed ? 2u : 1u));
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu));
        auto cache_size = [&](int32_t n_slots) { return get_cache_size(groups, n_expert, n_expert_used, alignment, n_slots); };
        auto reserve    = [&](uint32_t n_ubatch) { return get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch); };

        std::vector<float> logits_ref;
        try {
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            llama_context_ptr lctx = get_ctx(model.get(), 0, v.type_kv, 1, false);
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            logits_ref = get_logits(model.get(), lctx.get(), tokens);
        } catch (const std::exception & err) {
            LOG("LongHaul %s, reference: FAIL (%s)\n", name.c_str(), err.what());
            all_ok = false;
            std::filesystem::remove(path);
            continue;
        }

        // the smallest cache cuts the ubatch to 1 token, 5 slots to 2 tokens, 512 MiB holds all experts
        struct cache_case {
            const char * name;
            size_t       size;
        };
        std::vector<cache_case> cases = {
            { "reserve(1)", reserve(1)       },
            { "5 slots",    cache_size(5)    },
            { "512 MiB",    512ull*1024*1024 },
        };
        if (v.type_kv != GGML_TYPE_F16 || !v.sparse) {
            cases = { { "5 slots", cache_size(5) } };
        }
        for (const cache_case & cc : cases) {
            const uint32_t n_ubatch_exp = get_expected_ubatch(groups, n_expert, n_expert_used, alignment, cc.size);
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool ok = true;
            std::string detail;
            try {
                llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                llama_context_ptr lctx = get_ctx(model.get(), cc.size, v.type_kv, 1, false);
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                const uint32_t n_ubatch = llama_n_ubatch(lctx.get());
                if (n_ubatch != n_ubatch_exp) {
                    ok = false;
                    detail = "n_ubatch = " + std::to_string(n_ubatch) + ", expected " + std::to_string(n_ubatch_exp);
                }
                const std::vector<float> logits = get_logits(model.get(), lctx.get(), tokens);
                // also the steps after the prompt
                const double nmse_val = std::max(nmse(logits_ref, logits),
                    nmse(logits_ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt)));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail += detail.empty() ? buf : std::string(", ") + buf;
                ok = ok && nmse_val <= 1e-4;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            LOG("LongHaul %s, cache %s: %s (%s)\n", name.c_str(), cc.name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (v.mixed && v.type_exps == GGML_TYPE_Q8_0) {
            // below the reserve of one token, the error names the smallest cache
            bool failed = false;
            const std::string log = capture_log([&]() {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                try {
                    llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                    failed = get_ctx(model.get(), reserve(1) - 1, v.type_kv, 1, false) == nullptr;
                } catch (const std::exception &) {
                    failed = true;
                }
                fclose(file);
            });
            char min_str[64];
            snprintf(min_str, sizeof(min_str), "use at least %.0f MiB", std::ceil(reserve(1)/1024.0/1024.0));
            const bool ok = failed && log.find(min_str) != std::string::npos;
            LOG("LongHaul %s, cache below reserve(1): %s\n", name.c_str(), ok ? "OK" : "FAIL (no error or no minimum)");
            all_ok = all_ok && ok;
        }

        if (v.sparse && !v.mixed && v.type_kv == GGML_TYPE_F16) {
            // the sparse attention reads one KV stream: several sequences need a unified KV cache
            bool failed = false;
            bool unified_ok = false;
            const std::string log = capture_log([&]() {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                fclose(file);
                failed     = get_ctx(model.get(), cache_size(5), v.type_kv, 2, false) == nullptr;
                unified_ok = get_ctx(model.get(), cache_size(5), v.type_kv, 2, true)  != nullptr;
            });
            const bool ok = failed && unified_ok && log.find("--kv-unified") != std::string::npos;
            LOG("LongHaul %s, 2 sequences without and with a unified KV cache: %s\n", name.c_str(), ok ? "OK" : "FAIL");
            all_ok = all_ok && ok;
        }

        std::filesystem::remove(path);
    }
    return all_ok ? 0 : 1;
}

// LongHaul with flint: a dense lead layer, a shared expert, full attention layers without RoPE, sliding layers with sinks
// and the amax scaling of the down projection; a prompt of 400 tokens (window 32), then steps of 1 to 3 tokens
// the logits must match the in-memory model
static int test_longhaul_flint(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_FLINT;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);

    const uint32_t n_prompt = 400;
    const uint32_t n_ctx    = 512;
    const std::vector<llama_token> tokens = get_tokens(n_prompt + 20, 128, seed);
    // more experts than used per token, so that the small caches evict
    const uint32_t n_expert      = 16;
    const uint32_t n_expert_used = 2;

    struct variant {
        ggml_type type_exps; // GGML_TYPE_COUNT: the default F32 experts
        bool      mixed;     // the last layer keeps F32 experts, a group of its own in the cache
        ggml_type type_kv;
    };
    const std::vector<variant> variants = {
        { GGML_TYPE_COUNT, false, GGML_TYPE_F16  },
        { GGML_TYPE_Q8_0,  true,  GGML_TYPE_F16  },
        { GGML_TYPE_NVFP4, true,  GGML_TYPE_F16  },
        { GGML_TYPE_COUNT, false, GGML_TYPE_Q8_0 },
    };

    bool all_ok = true;
    for (const variant & v : variants) {
        // with stdev 0.1 the inputs of the down projection stay far below 1024 and the amax scale is 1
        // NVFP4 keeps the scale of 1: with the experts dominating the logits its NMSE reaches 3e-5
        g_up_exps_scale = v.type_exps == GGML_TYPE_NVFP4 ? 1.0f : 1e5f;
        std::string name = llama_arch_name(arch);
        if (v.type_exps != GGML_TYPE_COUNT) {
            name += std::string(" ") + ggml_type_name(v.type_exps);
        }
        if (v.mixed) {
            name += " + F32";
        }
        if (v.type_kv != GGML_TYPE_F16) {
            name += std::string(", KV ") + ggml_type_name(v.type_kv);
        }
        if (gpu == nullptr) {
            LOG("LongHaul %s: SKIP (no GPU)\n", name.c_str());
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(),     n_ctx);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(),      n_expert);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(), n_expert_used);

        const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
        const uint32_t n_dense = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_LEADING_DENSE_BLOCK_COUNT).c_str()));

        if (v.type_exps != GGML_TYPE_COUNT) {
            // quantized experts need rows that are a multiple of the block size
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), 64);
            for (uint32_t il = n_dense; il < n_layer; il++) {
                if (v.mixed && il == n_layer - 1) {
                    continue;
                }
                for (const char * e : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
                    ggml_tensor t;
                    memset(&t, 0, sizeof(ggml_tensor));
                    t.type = v.type_exps;
                    ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, e);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                }
            }
        }

        const std::string path = get_tmp_gguf_path();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }

        uint32_t n_expert_file = 0;
        const std::vector<expert_group> groups = get_expert_groups(path, arch, n_expert_file);
        GGML_ASSERT(n_expert_file == n_expert);
        GGML_ASSERT(groups.size() == (v.mixed ? 2u : 1u));
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu));
        auto cache_size = [&](int32_t n_slots) { return get_cache_size(groups, n_expert, n_expert_used, alignment, n_slots); };
        auto reserve    = [&](uint32_t n_ubatch) { return get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch); };

        std::vector<float> logits_ref;
        try {
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            llama_context_ptr lctx = get_ctx(model.get(), 0, v.type_kv, 1, false);
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            logits_ref = get_logits(model.get(), lctx.get(), tokens);
        } catch (const std::exception & err) {
            LOG("LongHaul %s, reference: FAIL (%s)\n", name.c_str(), err.what());
            all_ok = false;
            std::filesystem::remove(path);
            continue;
        }

        // the smallest cache cuts the ubatch to 1 token, 5 slots to 2 tokens, 512 MiB holds all experts
        // amax off: LLAMA_MOE_AMAX_SKIP, the scale is a power of two, so the logits must not change
        struct cache_case {
            const char * name;
            size_t       size;
            bool         amax_skip;
        };
        std::vector<cache_case> cases = {
            { "reserve(1)",          reserve(1),       false },
            { "5 slots",             cache_size(5),    false },
            { "512 MiB",             512ull*1024*1024, false },
            { "5 slots, amax off",   cache_size(5),    true  },
        };
        if (v.type_kv != GGML_TYPE_F16) {
            cases = { { "5 slots", cache_size(5), false } };
        } else if (v.type_exps != GGML_TYPE_COUNT) {
            cases.pop_back();
        }
        for (const cache_case & cc : cases) {
            const uint32_t n_ubatch_exp = get_expected_ubatch(groups, n_expert, n_expert_used, alignment, cc.size);
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool ok = true;
            std::string detail;
            if (cc.amax_skip) {
                set_env("LLAMA_MOE_AMAX_SKIP", "1");
            }
            try {
                llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                llama_context_ptr lctx = get_ctx(model.get(), cc.size, v.type_kv, 1, false);
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                const uint32_t n_ubatch = llama_n_ubatch(lctx.get());
                if (n_ubatch != n_ubatch_exp) {
                    ok = false;
                    detail = "n_ubatch = " + std::to_string(n_ubatch) + ", expected " + std::to_string(n_ubatch_exp);
                }
                const std::vector<float> logits = get_logits(model.get(), lctx.get(), tokens);
                // also the steps after the prompt
                const double nmse_val = std::max(nmse(logits_ref, logits),
                    nmse(logits_ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt)));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail += detail.empty() ? buf : std::string(", ") + buf;
                ok = ok && nmse_val <= 1e-4;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            set_env("LLAMA_MOE_AMAX_SKIP", nullptr);
            fclose(file);
            LOG("LongHaul %s, cache %s: %s (%s)\n", name.c_str(), cc.name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (v.mixed && v.type_exps == GGML_TYPE_Q8_0) {
            // below the reserve of one token, the error names the smallest cache
            bool failed = false;
            const std::string log = capture_log([&]() {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                try {
                    llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                    failed = get_ctx(model.get(), reserve(1) - 1, v.type_kv, 1, false) == nullptr;
                } catch (const std::exception &) {
                    failed = true;
                }
                fclose(file);
            });
            char min_str[64];
            snprintf(min_str, sizeof(min_str), "use at least %.0f MiB", std::ceil(reserve(1)/1024.0/1024.0));
            const bool ok = failed && log.find(min_str) != std::string::npos;
            LOG("LongHaul %s, cache below reserve(1): %s\n", name.c_str(), ok ? "OK" : "FAIL (no error or no minimum)");
            all_ok = all_ok && ok;
        }

        std::filesystem::remove(path);
    }
    g_up_exps_scale = 1.0f;
    return all_ok ? 0 : 1;
}

// the flint pre-tokenizer splits words at case changes, and its turn tokens end the generation, as the eog_token_ids of the files
// a BPE vocab with the merge "t U": the qwen2 pre-tokenizer keeps "getUser" in one word and merges it, flint splits it before "U"
static int test_vocab_flint(const std::string & arch_filter) {
    const llm_arch arch = LLM_ARCH_FLINT;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    const std::vector<std::string> specials = { "<|end_of_text|>", "<|user|>", "<|observation|>", "<|developer|>", "<|assistant|>", "<|system|>" };
    const std::vector<std::string> normal   = { "g", "e", "t", "U", "s", "r", "tU", "\u010a" }; // U+010A: the byte-level newline
    std::vector<std::string> tokens = specials;
    tokens.insert(tokens.end(), normal.begin(), normal.end());
    std::vector<int32_t> types(specials.size(), LLAMA_TOKEN_TYPE_CONTROL);
    types.resize(tokens.size(), LLAMA_TOKEN_TYPE_NORMAL);
    const llama_token id_tU = std::find(tokens.begin(), tokens.end(), "tU") - tokens.begin();

    struct result {
        std::vector<llama_token> ids;
        std::vector<bool>        eog;
    };
    auto load = [&](const char * pre) {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        gguf_context * ctx = gguf_ctx.get();
        GGML_ASSERT(gguf_remove_key(ctx, "tokenizer.ggml.scores") >= 0);
        gguf_set_val_u32(ctx, llama_arch_kv_name(arch, LLM_KV_VOCAB_SIZE).c_str(), tokens.size());
        gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
        gguf_set_val_str(ctx, "tokenizer.ggml.pre", pre);
        std::vector<const char *> strs;
        for (const std::string & t : tokens) {
            strs.push_back(t.c_str());
        }
        gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", strs.data(), strs.size());
        gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
        const char * merges[] = { "t U" };
        gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
        gguf_set_val_u32(ctx, "tokenizer.ggml.bos_token_id", 0);
        gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", 0);
        gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);

        const std::string path = get_tmp_gguf_path();
        GGML_ASSERT(gguf_write_to_file(ctx, path.c_str(), true));
        llama_model_params params = llama_model_default_params();
        params.vocab_only = true;
        llama_model_ptr model(llama_model_load_from_file(path.c_str(), params));
        std::filesystem::remove(path);
        if (!model) {
            throw std::runtime_error(std::string("failed to load the vocab with pre-tokenizer ") + pre);
        }
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        result res;
        const std::string text = "getUser";
        res.ids.resize(text.size());
        const int32_t n = llama_tokenize(vocab, text.c_str(), text.size(), res.ids.data(), res.ids.size(), false, false);
        GGML_ASSERT(n > 0);
        res.ids.resize(n);
        for (llama_token id = 0; id < (llama_token) specials.size(); id++) {
            res.eog.push_back(llama_vocab_is_eog(vocab, id));
        }
        return res;
    };

    bool ok = true;
    std::string detail;
    try {
        const result flint = load("flint");
        const result qwen2 = load("qwen2");
        // <|end_of_text|>, <|user|>, <|observation|>, <|developer|>; not <|assistant|> nor <|system|>
        const std::vector<bool> eog_flint = { true, true, true, true, false, false };
        const std::vector<bool> eog_qwen2 = { true, false, false, false, false, false };
        if (flint.eog != eog_flint || qwen2.eog != eog_qwen2) {
            ok = false;
            detail += " wrong EOG tokens;";
        }
        const bool merged_flint = std::find(flint.ids.begin(), flint.ids.end(), id_tU) != flint.ids.end();
        const bool merged_qwen2 = std::find(qwen2.ids.begin(), qwen2.ids.end(), id_tU) != qwen2.ids.end();
        if (merged_flint || !merged_qwen2 || flint.ids.size() != 7) {
            ok = false;
            detail += " no case split;";
        }
    } catch (const std::exception & err) {
        ok = false;
        detail = err.what();
    }
    LOG("Vocab flint: %s%s\n", ok ? "OK" : "FAIL", detail.c_str());
    return ok ? 0 : 1;
}

// the state of a sequence of kolibri1, with layers that read the K/V of another layer, restored in a new context
// must give the same logits as the context that decoded the prefix; the prefix is long enough for the pool of blocks
static int test_state_kolibri1(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_KOLIBRI1;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    const uint32_t n_prefix = 200;
    const uint32_t n_probe  = 16;
    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    if (ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr)) {
        configs.push_back({ ggml_backend_dev_name(gpu), { gpu } });
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);

    bool all_ok = true;
    for (const auto & [dev_name, devs] : configs) {
        bool ok = true;
        std::string detail;
        try {
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            auto probe_logits = [&](llama_context * lctx) {
                decode_range(lctx, tokens.data() + n_prefix, n_probe, n_prefix, 0, true);
                std::vector<float> ret;
                for (uint32_t i = 0; i < n_probe; i++) {
                    const float * logits_ith = llama_get_logits_ith(lctx, i);
                    ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                }
                return ret;
            };

            llama_context_ptr lctx = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
            llama_context_ptr lctx2 = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
            if (!lctx || !lctx2) {
                throw std::runtime_error("failed to create llama context");
            }
            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
            std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
            if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                throw std::runtime_error("failed to save the sequence state");
            }
            const std::vector<float> logits_ref = probe_logits(lctx.get());

            if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                throw std::runtime_error("failed to restore the sequence state");
            }
            const double nmse_val = nmse(logits_ref, probe_logits(lctx2.get()));
            char buf[32];
            snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
            detail = buf;
            ok = nmse_val <= 1e-10;
        } catch (const std::exception & err) {
            ok = false;
            detail = err.what();
        }
        LOG("State save/load kolibri1 (%s): %s (%s)\n", dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    }
    return all_ok ? 0 : 1;
}

// glm5-next: the k-pool indexer keeps pooled keys across batches, the sequence edits must keep them in step with the cells
// each case must give the logits of a context that decoded the prefix in one go; a top-k of 4 pools makes the selection matter
// the prefix of 203 tokens ends in a partial pool
static int test_state_glm5_next(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_GLM5_NEXT;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    const uint32_t n_prefix = 203;
    const uint32_t n_probe  = 16;
    const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
    const std::vector<llama_token> other  = get_tokens(n_prefix, 128, seed + 1);

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    if (ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr)) {
        configs.push_back({ ggml_backend_dev_name(gpu), { gpu } });
    }

    gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 16);

    bool all_ok = true;
    for (const auto & [dev_name, devs] : configs) {
        llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        auto probe_logits = [&](llama_context * lctx, llama_seq_id seq_id) {
            decode_range(lctx, tokens.data() + n_prefix, n_probe, n_prefix, seq_id, true);
            std::vector<float> ret;
            for (uint32_t i = 0; i < n_probe; i++) {
                const float * logits_ith = llama_get_logits_ith(lctx, i);
                ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
            }
            return ret;
        };
        auto new_ctx = [&](uint32_t n_seq_max, bool kv_unified) {
            llama_context_ptr lctx = get_ctx(model.get(), 0, GGML_TYPE_F16, n_seq_max, kv_unified);
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            return lctx;
        };
        // the reference for a context shape: the prefix and the probe in seq 0
        auto reference = [&](uint32_t n_seq_max, bool kv_unified) {
            llama_context_ptr lctx = new_ctx(n_seq_max, kv_unified);
            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
            return probe_logits(lctx.get(), 0);
        };

        struct state_case {
            std::string                                       name;
            std::function<double(const std::vector<float> &)> run; // returns the NMSE against the reference
            uint32_t                                          n_seq_max;
            bool                                              kv_unified;
        };
        std::vector<state_case> cases;

        // the state of the sequence restored in a new context
        cases.push_back({ "save/load", [&](const std::vector<float> & ref) {
            llama_context_ptr lctx  = new_ctx(1, false);
            llama_context_ptr lctx2 = new_ctx(1, false);
            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
            std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
            if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                throw std::runtime_error("failed to save the sequence state");
            }
            if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                throw std::runtime_error("failed to restore the sequence state");
            }
            return nmse(ref, probe_logits(lctx2.get(), 0));
        }, 1, false });

        // the recurrent state cannot roll back, so a removal inside a pool is refused and changes nothing
        cases.push_back({ "seq_rm inside a pool", [&](const std::vector<float> & ref) {
            llama_context_ptr lctx = new_ctx(1, false);
            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
            if (llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, 101, -1)) {
                throw std::runtime_error("seq_rm inside the sequence was not refused");
            }
            return nmse(ref, probe_logits(lctx.get(), 0));
        }, 1, false });

        // all pools of a cleared sequence are stale, the new prefix pools from scratch
        cases.push_back({ "seq_rm all, new prefix", [&](const std::vector<float> & ref) {
            llama_context_ptr lctx = new_ctx(1, false);
            decode_range(lctx.get(), other.data(), n_prefix, 0, 0, false);
            if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, -1, -1)) {
                throw std::runtime_error("failed to clear the sequence");
            }
            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
            return nmse(ref, probe_logits(lctx.get(), 0));
        }, 1, false });

        // a copy gets the pools of its source: the probe in the copy, then in the source, both match
        for (const bool kv_unified : { false, true }) {
            cases.push_back({ std::string("seq_cp") + (kv_unified ? ", unified" : ""), [&, kv_unified](const std::vector<float> & ref) {
                llama_context_ptr lctx = new_ctx(2, kv_unified);
                decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
                llama_memory_seq_cp(llama_get_memory(lctx.get()), 0, 1, -1, -1);
                const double nmse_cp = nmse(ref, probe_logits(lctx.get(), 1));
                return std::max(nmse_cp, nmse(ref, probe_logits(lctx.get(), 0)));
            }, 2, kv_unified });
        }

        for (const state_case & sc : cases) {
            bool ok = true;
            std::string detail;
            try {
                const double nmse_val = sc.run(reference(sc.n_seq_max, sc.kv_unified));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail = buf;
                ok = nmse_val <= 1e-10;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            LOG("State glm5-next %s (%s): %s (%s)\n", sc.name.c_str(), dev_name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }
    }
    return all_ok ? 0 : 1;
}

// text, an image of n_img_x*n_img_y embeddings, text, in one batch with M-RoPE positions as mtmd gives them:
// every image row has the same t position, so the SWA cache cannot free a cell while the image is decoded
// without mixed: text, image and text in batches of their own, one position per row
// returns the llama_process error, ret gets the logits of every entry
static int32_t get_logits_image(llama_context * lctx, const std::vector<llama_token> & tokens, uint32_t n_text,
        uint32_t n_img_x, uint32_t n_img_y, const std::vector<float> & embd, bool mixed, std::vector<float> & ret) {
    const llama_model * model = llama_get_model(lctx);
    const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const uint32_t n_embd  = llama_model_n_embd_inp(model);
    const uint32_t n_img   = n_img_x*n_img_y;
    GGML_ASSERT(tokens.size() >= 2*n_text && embd.size() >= (size_t) n_img*n_embd);

    llama_memory_clear(llama_get_memory(lctx), true);
    if (!mixed) {
        ret.clear();
        const uint32_t n_all = 2*n_text + n_img;
        for (uint32_t i0 = 0; i0 < n_all; ) {
            const bool     image = i0 == n_text;
            const uint32_t n     = image ? n_img : n_text;
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
            for (uint32_t i = 0; i < n; i++) {
                const int32_t idx = image
                    ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) i*n_embd, 1, n_embd })
                    : llama_batch_ext_add_token(batch.get(), 0, tokens[i0 == 0 ? i : n_text + i]);
                GGML_ASSERT(idx >= 0);
                const llama_pos pos = i0 + i;
                llama_batch_ext_set_pos(batch.get(), idx, &pos);
                llama_batch_ext_set_output_logits(batch.get(), idx, true);
            }
            const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (err != 0) {
                return err;
            }
            for (uint32_t i = 0; i < n; i++) {
                const float * logits_ith = llama_get_logits_ith(lctx, i);
                ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
            }
            i0 += n;
        }
        return 0;
    }

    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx));
    auto add = [&](int32_t idx, llama_pos t, llama_pos y, llama_pos x) {
        GGML_ASSERT(idx >= 0);
        const llama_pos pos[4] = { t, y, x, 0 };
        llama_batch_ext_set_pos(batch.get(), idx, pos);
        llama_batch_ext_set_output_logits(batch.get(), idx, true);
    };
    for (uint32_t i = 0; i < n_text; i++) {
        add(llama_batch_ext_add_token(batch.get(), 0, tokens[i]), i, i, i);
    }
    for (uint32_t i = 0; i < n_img; i++) {
        const llama_pos y = n_text + i/n_img_x;
        const llama_pos x = n_text + i%n_img_x;
        add(llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) i*n_embd, 1, n_embd }), n_text, y, x);
    }
    const llama_pos pos_next = n_text + std::max(n_img_x, n_img_y);
    for (uint32_t i = 0; i < n_text; i++) {
        const llama_pos p = pos_next + i;
        add(llama_batch_ext_add_token(batch.get(), 0, tokens[n_text + i]), p, p, p);
    }
    const int32_t err = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (err != 0) {
        return err;
    }
    ret.clear();
    for (uint32_t i = 0; i < 2*n_text + n_img; i++) {
        const float * logits_ith = llama_get_logits_ith(lctx, i);
        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
    }
    return 0;
}

// LongHaul with an Engram model:
// - hy_v4_flash: a dense lead layer, latent routed experts, a shared expert and the pooled indexer
// - deepseek41: every layer is MoE, compressed KV rows shared between the layers and a two level indexer
// a prompt of 400 tokens, then steps of 1 to 3 tokens; the logits must match the in-memory model
// every pool or row is selected: with random weights many of them score exactly 0, and the GPU kernels for other ubatch sizes
// break these ties in another order (test_hy_v4_flash and test_deepseek41 check a small top-k on the CPU)
static int test_longhaul_engram(const llm_arch arch, const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    // a second GPU, for the layer split and the expert split (GGML_METAL_DEVICES=2 emulates one)
    ggml_backend_dev_t gpu2 = get_gpu(nullptr, gpu);

    const uint32_t n_prompt = 400;
    const uint32_t n_ctx    = 512;
    const std::vector<llama_token> tokens = get_tokens(n_prompt + 20, 128, seed);
    // more experts than used per token, so that the small caches evict
    const uint32_t n_expert      = 16;
    const uint32_t n_expert_used = 2;

    struct variant {
        ggml_type type_exps; // GGML_TYPE_COUNT: the default F32 experts
        bool      mixed;     // the last layer keeps F32 experts, a group of its own in the cache
    };
    const std::vector<variant> variants = {
        { GGML_TYPE_COUNT, false },
        { GGML_TYPE_Q8_0,  true  },
    };

    bool all_ok = true;
    for (const variant & v : variants) {
        std::string name = llama_arch_name(arch);
        if (v.type_exps != GGML_TYPE_COUNT) {
            name += std::string(" ") + ggml_type_name(v.type_exps);
        }
        if (v.mixed) {
            name += " + F32";
        }
        if (gpu == nullptr) {
            LOG("LongHaul %s: SKIP (no GPU)\n", name.c_str());
            continue;
        }
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_CONTEXT_LENGTH).c_str(),         n_ctx);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_COUNT).c_str(),           n_expert);
        gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_USED_COUNT).c_str(),      n_expert_used);

        const uint32_t n_layer = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_BLOCK_COUNT).c_str()));
        // deepseek41 ignores the dense lead count of the fixture
        const uint32_t n_dense = arch == LLM_ARCH_DEEPSEEK41 ? 0 :
            gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_LEADING_DENSE_BLOCK_COUNT).c_str()));

        if (v.type_exps != GGML_TYPE_COUNT) {
            // quantized experts need rows that are a multiple of the block size
            gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EXPERT_FEED_FORWARD_LENGTH).c_str(), 64);
            for (uint32_t il = n_dense; il < n_layer; il++) {
                if (v.mixed && il == n_layer - 1) {
                    continue;
                }
                for (const char * e : { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" }) {
                    ggml_tensor t;
                    memset(&t, 0, sizeof(ggml_tensor));
                    t.type = v.type_exps;
                    ggml_format_name(&t, "blk.%" PRIu32 ".%s.weight", il, e);
                    gguf_add_tensor(gguf_ctx.get(), &t);
                }
            }
        }

        const std::string path = get_tmp_gguf_path();
        {
            llama_model_ptr model_cpu = get_model(gguf_ctx.get(), nullptr, seed, stdev, {});
            llama_model_save_with_meta(model_cpu.get(), gguf_ctx.get(), path.c_str());
        }

        uint32_t n_expert_file = 0;
        const std::vector<expert_group> groups = get_expert_groups(path, arch, n_expert_file);
        GGML_ASSERT(n_expert_file == n_expert);
        GGML_ASSERT(groups.size() == (v.mixed ? 2u : 1u));
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(gpu));
        auto cache_size = [&](int32_t n_slots) { return get_cache_size(groups, n_expert, n_expert_used, alignment, n_slots); };
        auto reserve    = [&](uint32_t n_ubatch) { return get_reserve(groups, n_expert, n_expert_used, alignment, n_ubatch); };

        std::vector<float> logits_ref;
        try {
            llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            llama_context_ptr lctx = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            logits_ref = get_logits(model.get(), lctx.get(), tokens);
        } catch (const std::exception & err) {
            LOG("LongHaul %s, reference: FAIL (%s)\n", name.c_str(), err.what());
            all_ok = false;
            std::filesystem::remove(path);
            continue;
        }

        // the smallest cache cuts the ubatch to 1 token, 5 slots to 2 tokens, 512 MiB holds all experts
        struct cache_case {
            const char * name;
            size_t       size;
        };
        const std::vector<cache_case> cases = {
            { "reserve(1)", reserve(1)       },
            { "5 slots",    cache_size(5)    },
            { "512 MiB",    512ull*1024*1024 },
        };
        for (const cache_case & cc : cases) {
            const uint32_t n_ubatch_exp = get_expected_ubatch(groups, n_expert, n_expert_used, alignment, cc.size);
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            bool ok = true;
            std::string detail;
            try {
                llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                // the routed experts are LongHaul tensors
                if (!llama_model_has_longhaul(model.get())) {
                    ok = false;
                    detail = "no LongHaul tensors";
                }
                llama_context_ptr lctx = get_ctx(model.get(), cc.size, GGML_TYPE_F16, 1, false);
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                const uint32_t n_ubatch = llama_n_ubatch(lctx.get());
                if (n_ubatch != n_ubatch_exp) {
                    ok = false;
                    detail += (detail.empty() ? "" : ", ") + std::string("n_ubatch = ") + std::to_string(n_ubatch) + ", expected " + std::to_string(n_ubatch_exp);
                }
                const std::vector<float> logits = get_logits(model.get(), lctx.get(), tokens);
                // also the steps after the prompt
                const double nmse_val = std::max(nmse(logits_ref, logits),
                    nmse(logits_ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt)));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail += detail.empty() ? buf : std::string(", ") + buf;
                ok = ok && nmse_val <= 1e-4;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            LOG("LongHaul %s, cache %s: %s (%s)\n", name.c_str(), cc.name, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (gpu2 != nullptr) {
            all_ok = test_longhaul_two_gpus(name, path, seed, stdev, gpu, gpu2, v.mixed ? reserve(2) : cache_size(5), tokens, logits_ref) && all_ok;
            all_ok = test_longhaul_expert_split(name, path, seed, stdev, gpu, gpu2, v.mixed ? reserve(2) : cache_size(5), reserve(1), tokens, logits_ref) && all_ok;
        }

        if (!v.mixed) {
            // placement: the Engram table stays in a CPU buffer (rows are read from the file on use), not on the GPU
            // the real table (33 GiB) is lazy in the default mode (above 4 GiB), the tiny one here needs the "on" mode
            struct engram_place {
                int  n_get_rows = 0;
                bool all_cpu    = true;
            } place;
            auto place_cb = [](ggml_tensor * t, bool ask, void * user_data) -> bool {
                engram_place * p = (engram_place *) user_data;
                if (ask && t->op == GGML_OP_GET_ROWS && strncmp(t->src[0]->name, "per_layer_token_embd", 20) == 0) {
                    const ggml_tensor * base = t->src[0]->view_src ? t->src[0]->view_src : t->src[0];
                    const ggml_backend_dev_t dev = base->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(base->buffer)) : nullptr;
                    p->n_get_rows++;
                    // the mapped file buffer (CPU_Mapped) has no device
                    p->all_cpu = p->all_cpu && base->buffer != nullptr && ggml_backend_buffer_is_host(base->buffer) &&
                        (dev == nullptr || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU);
                }
                return false;
            };
            bool ok = true;
            std::string detail;
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            try {
                llama_model_params mparams = llama_model_default_params();
                ggml_backend_dev_t devs[2] = { gpu, nullptr };
                mparams.devices           = devs;
                mparams.progress_callback = silent_model_load_progress;
                mparams.lazy_mode         = LLAMA_LAZY_MODE_ON;
                llama_model_ptr model(llama_model_load_from_file_ptr(file, mparams));
                if (!model) {
                    throw std::runtime_error("failed to load the model");
                }
                llama_context_params cparams = llama_context_default_params();
                cparams.n_ctx               = 0;
                cparams.n_threads           = 4;
                cparams.n_threads_batch     = 4;
                cparams.n_ubatch            = 64;
                cparams.longhaul_cache_size = 512ull*1024*1024;
                cparams.cb_eval             = place_cb;
                cparams.cb_eval_user_data   = &place;
                llama_context_ptr lctx(llama_init_from_model(model.get(), cparams));
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                place = {};
                decode_range(lctx.get(), tokens.data(), 16, 0, 0, false);
                ok = place.n_get_rows > 0 && place.all_cpu;
                detail = std::to_string(place.n_get_rows) + " Engram row reads, " + (place.all_cpu ? "all in a CPU buffer" : "not all in a CPU buffer");
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            LOG("LongHaul %s, Engram table placement: %s (%s)\n", name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (!v.mixed) {
            // a Q8_0 KV cache: the MLA rows and the indexer rows are cached at the KV type, the smallest cache against the in-memory model
            bool ok = true;
            std::string detail;
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            try {
                llama_model_ptr model_ref = get_model(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
                llama_model_ptr model     = get_model(nullptr, file, seed, stdev, { gpu });
                llama_context_ptr lctx_ref = get_ctx(model_ref.get(), 0,          GGML_TYPE_Q8_0, 1, false);
                llama_context_ptr lctx     = get_ctx(model.get(),     reserve(1), GGML_TYPE_Q8_0, 1, false);
                if (!lctx_ref || !lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                const std::vector<float> ref = get_logits(model_ref.get(), lctx_ref.get(), tokens);
                const double nmse_val = std::max(nmse(ref, get_logits(model.get(), lctx.get(), tokens)),
                    nmse(ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt)));
                char buf[32];
                snprintf(buf, sizeof(buf), "NMSE %.2e", nmse_val);
                detail = buf;
                ok = nmse_val <= 1e-4;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            LOG("LongHaul %s, Q8_0 KV cache: %s (%s)\n", name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (!v.mixed) {
            // an image of 300 rows needs 300 SWA cells: the SWA cache is sized with the requested n_ubatch (512),
            // before LongHaul reduces it to 1 token, so the image fits (a size from 1 token would give 256 cells)
            // a requested n_ubatch of 64 gives 256 cells: decode returns 1, mtmd_helper_decode_image_chunk names the -ub that fits
            // the SWA cache is window-sized, as with the common params (llama_context_default_params uses a full-size one)
            // deepseek41 gives every row its own position, so there an image fits with any n_ubatch
            const bool any_ubatch = arch == LLM_ARCH_DEEPSEEK41;
            const bool mixed      = llama_arch_supports_mixed_batch(arch);
            auto get_ctx_swa = [](llama_model * model, size_t longhaul_cache_size, uint32_t n_ubatch) {
                llama_context_params ctx_params = llama_context_default_params();
                ctx_params.n_ctx               = 0;
                ctx_params.n_threads           = 4;
                ctx_params.n_threads_batch     = 4;
                ctx_params.n_ubatch            = n_ubatch;
                ctx_params.swa_full            = false;
                ctx_params.longhaul_cache_size = longhaul_cache_size;
                return llama_context_ptr(llama_init_from_model(model, ctx_params));
            };
            const uint32_t n_text = 10, n_img_x = 20, n_img_y = 15;
            const uint32_t n_embd = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_EMBEDDING_LENGTH).c_str()));
            std::vector<float> embd((size_t) n_img_x*n_img_y*n_embd);
            std::mt19937 gen(seed);
            std::normal_distribution<float> dist(0.0f, 1.0f);
            for (float & e : embd) {
                e = dist(gen);
            }
            bool ok = true;
            std::string detail;
            FILE * file = fopen(path.c_str(), "rb");
            GGML_ASSERT(file != nullptr);
            try {
                llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                llama_context_ptr lctx_ref = get_ctx_swa(model.get(), 512ull*1024*1024, 512);
                llama_context_ptr lctx     = get_ctx_swa(model.get(), reserve(1),        512);
                if (!lctx_ref || !lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                std::vector<float> ref;
                std::vector<float> out;
                const int32_t err_ref = get_logits_image(lctx_ref.get(), tokens, n_text, n_img_x, n_img_y, embd, mixed, ref);
                const int32_t err     = get_logits_image(lctx.get(),     tokens, n_text, n_img_x, n_img_y, embd, mixed, out);
                llama_context_ptr lctx_small = get_ctx_swa(model.get(), reserve(1), 64);
                if (!lctx_small) {
                    throw std::runtime_error("failed to create llama context");
                }
                std::vector<float> out_small;
                const int32_t err_small = get_logits_image(lctx_small.get(), tokens, n_text, n_img_x, n_img_y, embd, mixed, out_small);
                if (err_ref != 0 || err != 0) {
                    ok = false;
                    detail = "decode error " + std::to_string(err_ref) + "/" + std::to_string(err);
                } else if (err_small != (any_ubatch ? 0 : 1)) {
                    ok = false;
                    detail = "-ub 64: decode returned " + std::to_string(err_small) + ", expected " + (any_ubatch ? "0" : "1");
                } else {
                    const double nmse_val = any_ubatch ? std::max(nmse(ref, out), nmse(ref, out_small)) : nmse(ref, out);
                    char buf[64];
                    snprintf(buf, sizeof(buf), "n_ubatch %u, NMSE %.2e", llama_n_ubatch(lctx.get()), nmse_val);
                    detail = buf;
                    ok = llama_n_ubatch(lctx.get()) == 1 && nmse_val <= 1e-4;
                }
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            fclose(file);
            LOG("LongHaul %s, image of %u rows: %s (%s)\n", name.c_str(), n_img_x*n_img_y, ok ? "OK" : "FAIL", detail.c_str());
            all_ok = all_ok && ok;
        }

        if (v.mixed) {
            // below the reserve of one token, the error names the smallest cache
            bool failed = false;
            const std::string log = capture_log([&]() {
                FILE * file = fopen(path.c_str(), "rb");
                GGML_ASSERT(file != nullptr);
                try {
                    llama_model_ptr model = get_model(nullptr, file, seed, stdev, { gpu });
                    failed = get_ctx(model.get(), reserve(1) - 1, GGML_TYPE_F16, 1, false) == nullptr;
                } catch (const std::exception &) {
                    failed = true;
                }
                fclose(file);
            });
            char min_str[64];
            snprintf(min_str, sizeof(min_str), "use at least %.0f MiB", std::ceil(reserve(1)/1024.0/1024.0));
            const bool ok = failed && log.find(min_str) != std::string::npos;
            LOG("LongHaul %s, cache below reserve(1): %s\n", name.c_str(), ok ? "OK" : "FAIL (no error or no minimum)");
            all_ok = all_ok && ok;
        }

        std::filesystem::remove(path);
    }
    return all_ok ? 0 : 1;
}

// hy_v4_flash, without LongHaul:
// - a file without rope sections gets the checkpoint's sections: M-RoPE, the same logits
// - a file without Engram runs, CPU and GPU agree
// - chunked decode gives the logits of one batch: the pools are rebuilt for every ubatch
// - the state of a sequence that ends in the middle of a pool, restored in a new context
// - seq_rm in the middle of a pool, then decode again
// - 2 sequences without --kv-unified (forced on with a warning) give the logits of a unified cache
// the CPU runs these with a small top-k, so that the selection drops pools; the GPU selects every pool:
// with random weights many pools score exactly 0, and the GPU kernels for other ubatch sizes break these ties in another order
static int test_hy_v4_flash(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_HY_V4_FLASH;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    if (gpu != nullptr) {
        configs.push_back({ ggml_backend_dev_name(gpu), { gpu } });
    }

    bool all_ok = true;
    auto report = [&](const std::string & name, bool ok, const std::string & detail) {
        LOG("hy_v4_flash %s: %s (%s)\n", name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    };
    auto nmse_str = [](double v) {
        char buf[32];
        snprintf(buf, sizeof(buf), "NMSE %.2e", v);
        return std::string(buf);
    };

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    // no rope sections: the default turns on M-RoPE, and text gives the same logits
    try {
        gguf_context_ptr gguf_ref = get_gguf_ctx(arch, true);
        gguf_context_ptr gguf_def = get_gguf_ctx(arch, true);
        GGML_ASSERT(gguf_remove_key(gguf_def.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_DIMENSION_SECTIONS).c_str()) >= 0);
        auto ref = get_model_and_ctx(gguf_ref.get(), nullptr, seed, stdev, {});
        auto def = get_model_and_ctx(gguf_def.get(), nullptr, seed, stdev, {});
        const bool mrope = llama_model_rope_type(def.first.get()) == LLAMA_ROPE_TYPE_IMROPE;
        const double v = nmse(get_logits(ref.first.get(), ref.second.get(), tokens), get_logits(def.first.get(), def.second.get(), tokens));
        report("no rope sections", mrope && v <= 1e-10, std::string(mrope ? "IMROPE" : "not IMROPE") + ", " + nmse_str(v));
    } catch (const std::exception & err) {
        report("no rope sections", false, err.what());
    }

    // no Engram
    try {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        for (const llm_kv kv : { LLM_KV_PLE_LAYERS, LLM_KV_PLE_NGRAM_SIZE, LLM_KV_PLE_HEADS_PER_NGRAM, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,
                LLM_KV_PLE_LAYER_MULTIPLIERS, LLM_KV_PLE_HEAD_OFFSETS, LLM_KV_PLE_HEAD_VOCAB_SIZES,
                LLM_KV_ENGRAM_PAD_TOKEN_ID, LLM_KV_ENGRAM_TOKEN_MAP }) {
            GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), llama_arch_kv_name(arch, kv).c_str()) >= 0);
        }
        auto cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        const std::vector<float> logits_cpu = get_logits(cpu.first.get(), cpu.second.get(), tokens);
        if (gpu != nullptr) {
            auto dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            const double v = nmse(logits_cpu, get_logits(dev.first.get(), dev.second.get(), tokens));
            report("no Engram, CPU vs GPU", v <= 1e-4, nmse_str(v));
        } else {
            report("no Engram", true, "CPU only");
        }
    } catch (const std::exception & err) {
        report("no Engram", false, err.what());
    }

    // 1 history pool and the tail pool of each token, so that the selection drops most cells
    gguf_context_ptr gguf_top_k = get_gguf_ctx(arch, true);
    gguf_set_val_u32(gguf_top_k.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
    gguf_context_ptr gguf_all = get_gguf_ctx(arch, true);

    const uint32_t n_prefix = 102; // 102 % 4 != 0: the prefix ends in the middle of a pool
    const uint32_t n_probe  = 16;
    const std::vector<llama_token> tokens_long = get_tokens(n_prefix + n_probe + 40, 128, seed + 1);

    for (const auto & [dev_name_base, devs] : configs) {
        const bool cpu = devs.empty();
        const std::string dev_name = dev_name_base + (cpu ? ", top-k 8" : ", all pools");
        try {
            llama_model_ptr model = get_model(cpu ? gguf_top_k.get() : gguf_all.get(), nullptr, seed, stdev, devs);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
            auto probe_logits = [&](llama_context * lctx, llama_pos pos0) {
                decode_range(lctx, tokens_long.data() + pos0, n_probe, pos0, 0, true);
                std::vector<float> ret;
                for (uint32_t i = 0; i < n_probe; i++) {
                    const float * logits_ith = llama_get_logits_ith(lctx, i);
                    ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                }
                return ret;
            };

            // chunked decode vs one batch
            {
                llama_context_ptr lctx = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                const std::vector<float> ref = get_logits(model.get(), lctx.get(), tokens_long);
                const double v = nmse(ref, get_logits_steps(model.get(), lctx.get(), tokens_long, n_prefix));
                report("steps vs one batch (" + dev_name + ")", v <= 1e-4, nmse_str(v));
            }

            // state save/load of a sequence that ends in the middle of a pool
            {
                llama_context_ptr lctx  = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
                llama_context_ptr lctx2 = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
                if (!lctx || !lctx2) {
                    throw std::runtime_error("failed to create llama context");
                }
                decode_range(lctx.get(), tokens_long.data(), n_prefix, 0, 0, false);
                std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
                if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("failed to save the sequence state");
                }
                const std::vector<float> ref = probe_logits(lctx.get(), n_prefix);
                if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("failed to restore the sequence state");
                }
                const double v = nmse(ref, probe_logits(lctx2.get(), n_prefix));
                report("state save/load (" + dev_name + ")", v <= 1e-10, nmse_str(v));
            }

            // seq_rm in the middle of a pool: decode past the cut, remove the tail, decode the probe again
            {
                llama_context_ptr lctx_ref = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
                llama_context_ptr lctx     = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
                if (!lctx_ref || !lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                decode_range(lctx_ref.get(), tokens_long.data(), n_prefix, 0, 0, false);
                const std::vector<float> ref = probe_logits(lctx_ref.get(), n_prefix);

                decode_range(lctx.get(), tokens_long.data(), n_prefix + 30, 0, 0, false);
                if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_prefix, -1)) {
                    throw std::runtime_error("failed to remove the tail");
                }
                const double v = nmse(ref, probe_logits(lctx.get(), n_prefix));
                report("seq_rm in a pool (" + dev_name + ")", v <= 1e-4, nmse_str(v));
            }

            // 2 sequences: without --kv-unified the context forces it on, with a warning
            {
                llama_context_ptr lctx_u;
                const std::string log = capture_log([&]() {
                    lctx_u = get_ctx(model.get(), 0, GGML_TYPE_F16, 2, false);
                });
                llama_context_ptr lctx_ref = get_ctx(model.get(), 0, GGML_TYPE_F16, 2, true);
                if (!lctx_u || !lctx_ref) {
                    throw std::runtime_error("failed to create llama context");
                }
                auto two_seqs = [&](llama_context * lctx) {
                    common_batch batch(lctx);
                    for (uint32_t i = 0; i < 64; i++) {
                        batch.add(tokens_long[i],      i, 0, true);
                        batch.add(tokens_long[64 + i], i, 1, true);
                    }
                    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                        throw std::runtime_error("failed to decode batch");
                    }
                    std::vector<float> ret;
                    for (uint32_t i = 0; i < 128; i++) {
                        const float * logits_ith = llama_get_logits_ith(lctx, i);
                        ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                    }
                    return ret;
                };
                const bool warned = log.find("needs a unified KV cache") != std::string::npos;
                const double v = nmse(two_seqs(lctx_ref.get()), two_seqs(lctx_u.get()));
                report("2 sequences without --kv-unified (" + dev_name + ")", warned && v <= 1e-10,
                        std::string(warned ? "warned" : "no warning") + ", " + nmse_str(v));
            }
        } catch (const std::exception & err) {
            report(dev_name, false, err.what());
        }
    }

    return all_ok ? 0 : 1;
}

// a context for the KV cache tests: the types of the full and the sliding-window cache, and the flash attention mode
static llama_context_ptr get_ctx_kv(llama_model * model, ggml_type type_k, ggml_type type_v, ggml_type type_k_swa, ggml_type type_v_swa,
        llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO, kq_capture * cap = nullptr) {
    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx           = 0;
    ctx_params.n_threads       = 4;
    ctx_params.n_threads_batch = 4;
    ctx_params.n_ubatch        = 64;
    ctx_params.type_k          = type_k;
    ctx_params.type_v          = type_v;
    ctx_params.type_k_swa      = type_k_swa;
    ctx_params.type_v_swa      = type_v_swa;
    ctx_params.flash_attn_type = flash_attn;
    if (cap) {
        ctx_params.cb_eval           = kq_capture_cb;
        ctx_params.cb_eval_user_data = cap;
    }
    return llama_context_ptr(llama_init_from_model(model, ctx_params));
}

// deepseek41, without LongHaul:
// - files with bad compression, source layer or Engram metadata are refused
// - a file without Engram and without candidate blocks runs
// - image positions (embedding input) skip Engram and use their own router bias
// - chunked decode gives the logits of one batch: compressed rows, compressor state and n-gram history across ubatches
// - flash attention off (no fused indexer) gives the same logits
// - the state of a sequence that ends in the middle of a ratio 2 group, restored in a new context
// - a partial checkpoint restored after another tail, as the prompt cache of the server does
// - rollback into the middle of a group with n_rs_seq snapshots
// - 2 sequences in one batch, with split and unified KV cache, give the logits of each sequence alone
// - quantized caches, and TurboQuant types fall back to q8_0
// the CPU runs these with a small top-k, so that the selection drops rows; the GPU selects every row, see test_hy_v4_flash
static int test_deepseek41(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const llm_arch arch = LLM_ARCH_DEEPSEEK41;
    if (!arch_matches(arch_filter, arch)) {
        return 0;
    }

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr);
    if (gpu != nullptr) {
        configs.push_back({ ggml_backend_dev_name(gpu), { gpu } });
    }

    bool all_ok = true;
    auto report = [&](const std::string & name, bool ok, const std::string & detail) {
        LOG("deepseek41 %s: %s (%s)\n", name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    };
    auto nmse_str = [](double v) {
        char buf[32];
        snprintf(buf, sizeof(buf), "NMSE %.2e", v);
        return std::string(buf);
    };
    auto key = [&](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    auto set_u32s = [&](gguf_context * ctx, llm_kv kv, const std::vector<uint32_t> & v) {
        gguf_set_arr_data(ctx, key(kv).c_str(), GGUF_TYPE_UINT32, v.data(), v.size());
    };
    auto set_u64s = [&](gguf_context * ctx, llm_kv kv, const std::vector<uint64_t> & v) {
        gguf_set_arr_data(ctx, key(kv).c_str(), GGUF_TYPE_UINT64, v.data(), v.size());
    };
    auto remove_engram = [&](gguf_context * ctx) {
        for (const llm_kv kv : { LLM_KV_PLE_LAYERS, LLM_KV_PLE_NGRAM_SIZE, LLM_KV_PLE_HEADS_PER_NGRAM, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,
                LLM_KV_PLE_LAYER_MULTIPLIERS, LLM_KV_PLE_HEAD_OFFSETS, LLM_KV_PLE_HEAD_VOCAB_SIZES,
                LLM_KV_ENGRAM_PAD_TOKEN_ID, LLM_KV_ENGRAM_TOKEN_MAP }) {
            GGML_ASSERT(gguf_remove_key(ctx, key(kv).c_str()) >= 0);
        }
    };

    const std::vector<llama_token> tokens = get_tokens(128, 128, seed);

    // bad metadata
    {
        struct bad_case {
            const char * name;
            const char * error;
            std::function<void(gguf_context *)> edit;
        };
        const std::vector<bad_case> cases = {
            { "short compress_ratios",  "shorter than block_count", [&](gguf_context * c) { set_u32s(c, LLM_KV_ATTENTION_COMPRESS_RATIOS, { 0, 0, 2 }); } },
            { "compress ratio 3",       "without a matching",       [&](gguf_context * c) { set_u32s(c, LLM_KV_ATTENTION_COMPRESS_RATIOS, { 0, 0, 3, 3, 1, 1 }); } },
            { "no KV source",           "without a matching",       [&](gguf_context * c) { set_u32s(c, LLM_KV_ATTENTION_KV_SOURCE_LAYERS, { 4 }); } },
            { "KV source out of range", "out of range",             [&](gguf_context * c) { set_u32s(c, LLM_KV_ATTENTION_KV_SOURCE_LAYERS, { 2, 4, 600 }); } },
            { "candidate source",       "candidate source layer",   [&](gguf_context * c) { gguf_set_val_i32(c, key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER).c_str(), 3); } },
            { "candidate block size 0", "candidate block size",     [&](gguf_context * c) { gguf_set_val_u32(c, key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE).c_str(), 0); } },
            { "output groups",          "output groups",            [&](gguf_context * c) { gguf_set_val_u32(c, key(LLM_KV_ATTENTION_OUTPUT_GROUP_COUNT).c_str(), 0); } },
            { "hash routed layers",     "hash routed layers",       [&](gguf_context * c) { gguf_set_val_u32(c, key(LLM_KV_HASH_LAYER_COUNT).c_str(), 1); } },
            { "engram bucket count 0",  "bucket range",             [&](gguf_context * c) { set_u64s(c, LLM_KV_PLE_HEAD_VOCAB_SIZES, { 101, 103, 0, 109, 113, 127, 131, 137 }); } },
            { "engram multipliers",     "metadata is inconsistent", [&](gguf_context * c) { set_u64s(c, LLM_KV_PLE_LAYER_MULTIPLIERS, { 3, 5, 7 }); } },
        };
        for (const bad_case & bc : cases) {
            gguf_context_ptr gguf_bad = get_gguf_ctx(arch, true);
            bc.edit(gguf_bad.get());
            bool loaded = false;
            const std::string log = capture_log([&]() {
                try {
                    loaded = get_model(gguf_bad.get(), nullptr, seed, stdev, {}) != nullptr;
                } catch (const std::exception &) {
                    loaded = false;
                }
            });
            const bool named = log.find(bc.error) != std::string::npos;
            report(std::string("refused: ") + bc.name, !loaded && named, loaded ? "loaded" : named ? "refused" : "refused with another error");
        }
    }

    // no Engram, no candidate blocks
    try {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        remove_engram(gguf_ctx.get());
        for (const llm_kv kv : { LLM_KV_ATTENTION_INDEXER_CANDIDATE_SOURCE_LAYER, LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS,
                LLM_KV_ATTENTION_INDEXER_CANDIDATE_BLOCK_SIZE }) {
            GGML_ASSERT(gguf_remove_key(gguf_ctx.get(), key(kv).c_str()) >= 0);
        }
        auto cpu = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, {});
        const std::vector<float> logits_cpu = get_logits(cpu.first.get(), cpu.second.get(), tokens);
        if (gpu != nullptr) {
            auto dev = get_model_and_ctx(gguf_ctx.get(), nullptr, seed, stdev, { gpu });
            const double v = nmse(logits_cpu, get_logits(dev.first.get(), dev.second.get(), tokens));
            report("no Engram, CPU vs GPU", v <= 1e-4, nmse_str(v));
        } else {
            report("no Engram", true, "CPU only");
        }
    } catch (const std::exception & err) {
        report("no Engram", false, err.what());
    }

    // image positions: with the text router bias they give the logits of the same tokens, with their own bias they do not
    // the random experts add little to the logits, so the difference is small, but far above the noise of a repeated run (0)
    try {
        gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
        remove_engram(gguf_ctx.get());
        gguf_set_val_u32(gguf_ctx.get(), key(LLM_KV_EXPERT_COUNT).c_str(), 16);
        // keep the tensors by name, to change the biases between the runs
        struct capture_params {
            tensor_data_params params;
            std::map<std::string, ggml_tensor *> tensors;
        };
        capture_params capture = { { seed, stdev }, {} };
        llama_model_params model_params = llama_model_default_params();
        std::vector<ggml_backend_dev_t> no_devs = { nullptr };
        model_params.devices = no_devs.data();
        llama_model_ptr model(llama_model_init_from_user(gguf_ctx.get(), [](ggml_tensor * t, void * ud) {
            auto * c = (capture_params *) ud;
            set_tensor_data(t, &c->params);
            c->tensors[ggml_get_name(t)] = t;
        }, &capture, model_params));
        if (!model) {
            throw std::runtime_error("failed to create llama model");
        }
        const uint32_t n_layer = llama_model_n_layer(model.get());
        const uint32_t n_embd  = llama_model_n_embd(model.get());
        const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

        const uint32_t n_img = 40;
        const ggml_tensor * tok_embd = capture.tensors.at("token_embd.weight");
        GGML_ASSERT(tok_embd->type == GGML_TYPE_F32);
        std::vector<float> embd((size_t) n_img*n_embd);
        for (uint32_t i = 0; i < n_img; i++) {
            ggml_backend_tensor_get(tok_embd, embd.data() + (size_t) i*n_embd, tokens[i]*tok_embd->nb[1], n_embd*sizeof(float));
        }
        auto set_bias_vl = [&](bool same) {
            for (uint32_t il = 0; il < n_layer; il++) {
                const std::string prefix = "blk." + std::to_string(il) + ".";
                const ggml_tensor * text = capture.tensors.at(prefix + "exp_probs_b.bias");
                ggml_tensor       * vl   = capture.tensors.at(prefix + "exp_probs_b_vl.bias");
                std::vector<float> bias(ggml_nelements(text));
                ggml_backend_tensor_get(text, bias.data(), 0, ggml_nbytes(text));
                if (!same) {
                    // always route to the first experts, the text bias of set_tensor_data prefers the last ones
                    for (size_t e = 0; e < bias.size(); e++) {
                        bias[e] = -100.0f*e;
                    }
                }
                ggml_backend_tensor_set(vl, bias.data(), 0, ggml_nbytes(vl));
            }
        };
        auto run = [&](bool image) {
            llama_context_ptr lctx = get_ctx(model.get(), 0, GGML_TYPE_F16, 1, false);
            if (!lctx) {
                throw std::runtime_error("failed to create llama context");
            }
            llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
            for (uint32_t i = 0; i < n_img; i++) {
                const int32_t idx = image
                    ? llama_batch_ext_add_embd(batch.get(), 0, { embd.data() + (size_t) i*n_embd, 1, n_embd })
                    : llama_batch_ext_add_token(batch.get(), 0, tokens[i]);
                GGML_ASSERT(idx >= 0);
                const llama_pos pos = i;
                llama_batch_ext_set_pos(batch.get(), idx, &pos);
                llama_batch_ext_set_output_logits(batch.get(), idx, true);
            }
            if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("failed to decode batch");
            }
            std::vector<float> logits;
            for (uint32_t i = 0; i < n_img; i++) {
                const float * logits_ith = llama_get_logits_ith(lctx.get(), i);
                logits.insert(logits.end(), logits_ith, logits_ith + n_vocab);
            }
            return logits;
        };
        set_bias_vl(true);
        const std::vector<float> ref = run(false);
        const double v_same = nmse(ref, run(true));
        set_bias_vl(false);
        const double v_text = nmse(ref, run(false));
        const double v_diff = nmse(ref, run(true));
        report("image router bias", v_same <= 1e-12 && v_text <= 1e-12 && v_diff > 1e-8,
                "same bias " + nmse_str(v_same) + ", text " + nmse_str(v_text) + ", other bias " + nmse_str(v_diff));
    } catch (const std::exception & err) {
        report("image router bias", false, err.what());
    }

    // 8 of the compressed rows and 6 candidate blocks of 4, so that both selections drop rows
    gguf_context_ptr gguf_top_k = get_gguf_ctx(arch, true);
    gguf_set_val_u32(gguf_top_k.get(), key(LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 8);
    gguf_set_val_u32(gguf_top_k.get(), key(LLM_KV_ATTENTION_INDEXER_CANDIDATE_TOP_K_BLOCKS).c_str(), 6);
    gguf_context_ptr gguf_all = get_gguf_ctx(arch, true);

    const uint32_t n_prefix = 101; // odd: the prefix ends in the middle of a ratio 2 group
    const uint32_t n_probe  = 16;
    const std::vector<llama_token> tokens_long = get_tokens(n_prefix + n_probe + 40, 128, seed + 1);

    for (const auto & [dev_name_base, devs] : configs) {
        const bool cpu = devs.empty();
        const std::string dev_name = dev_name_base + (cpu ? ", top-k 8" : ", all rows");
        try {
            llama_model_ptr model = get_model(cpu ? gguf_top_k.get() : gguf_all.get(), nullptr, seed, stdev, devs);
            const uint32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));

            struct ctx_opts {
                uint32_t  n_seq_max  = 1;
                uint32_t  n_rs_seq   = 0;
                bool      kv_unified = false;
                ggml_type type_k     = GGML_TYPE_F16;
                llama_flash_attn_type flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;
            };
            auto make_ctx = [&](const ctx_opts & opts) {
                llama_context_params params = llama_context_default_params();
                params.n_ctx           = 256*opts.n_seq_max;
                params.n_threads       = 4;
                params.n_threads_batch = 4;
                params.n_ubatch        = 64;
                params.n_seq_max       = opts.n_seq_max;
                params.n_rs_seq        = opts.n_rs_seq;
                params.kv_unified      = opts.kv_unified;
                params.type_k          = opts.type_k;
                params.flash_attn_type = opts.flash_attn;
                llama_context_ptr lctx(llama_init_from_model(model.get(), params));
                if (!lctx) {
                    throw std::runtime_error("failed to create llama context");
                }
                return lctx;
            };
            auto probe_logits = [&](llama_context * lctx, llama_pos pos0) {
                decode_range(lctx, tokens_long.data() + pos0, n_probe, pos0, 0, true);
                std::vector<float> ret;
                for (uint32_t i = 0; i < n_probe; i++) {
                    const float * logits_ith = llama_get_logits_ith(lctx, i);
                    ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                }
                return ret;
            };

            const std::vector<float> ref_long = get_logits(model.get(), make_ctx({}).get(), tokens_long);

            // chunked decode vs one batch
            {
                const double v = nmse(ref_long, get_logits_steps(model.get(), make_ctx({}).get(), tokens_long, n_prefix));
                report("steps vs one batch (" + dev_name + ")", v <= 1e-4, nmse_str(v));
            }

            // flash attention off: F32 masks, no fused indexer and dense attention over all rows
            {
                ctx_opts opts;
                opts.flash_attn = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                llama_context_ptr lctx = make_ctx(opts);
                const double v  = nmse(ref_long, get_logits(model.get(), lctx.get(), tokens_long));
                const double v1 = nmse(ref_long, get_logits_steps(model.get(), lctx.get(), tokens_long, n_prefix));
                report("flash attention off (" + dev_name + ")", v <= 1e-4 && v1 <= 1e-4, nmse_str(v) + ", steps " + nmse_str(v1));
            }

            // state save/load of a sequence that ends in the middle of a group
            {
                llama_context_ptr lctx  = make_ctx({});
                llama_context_ptr lctx2 = make_ctx({});
                decode_range(lctx.get(), tokens_long.data(), n_prefix, 0, 0, false);
                std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
                if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("failed to save the sequence state");
                }
                const std::vector<float> ref = probe_logits(lctx.get(), n_prefix);
                if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                    throw std::runtime_error("failed to restore the sequence state");
                }
                const double v = nmse(ref, probe_logits(lctx2.get(), n_prefix));
                report("state save/load (" + dev_name + ")", v <= 1e-10, nmse_str(v));
            }

            // prompt cache of the server: a checkpoint, another tail that wraps the window, back to the checkpoint, then a new tail
            for (const uint32_t n_ckpt : { n_prefix, n_prefix - 1 }) {
                const llama_state_seq_flags flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                llama_context_ptr lctx_ref = make_ctx({});
                llama_context_ptr lctx     = make_ctx({});
                decode_range(lctx_ref.get(), tokens_long.data(), n_ckpt, 0, 0, false);
                const std::vector<float> ref = probe_logits(lctx_ref.get(), n_ckpt);

                decode_range(lctx.get(), tokens_long.data(), n_ckpt, 0, 0, false);
                std::vector<uint8_t> ckpt(llama_state_seq_get_size_ext(lctx.get(), 0, flags));
                if (llama_state_seq_get_data_ext(lctx.get(), ckpt.data(), ckpt.size(), 0, flags) != ckpt.size()) {
                    throw std::runtime_error("failed to save the checkpoint");
                }
                double v = 0.0;
                for (uint32_t round = 0; round < 3; round++) {
                    const uint32_t n_tail = 50 + 25*round;
                    const std::vector<llama_token> tail = get_tokens(n_tail, 128, seed + 3 + round);
                    for (uint32_t i = 0; i < n_tail; i += 25) {
                        decode_range(lctx.get(), tail.data() + i, 25, n_ckpt + i, 0, false);
                    }
                    if (llama_state_seq_set_data_ext(lctx.get(), ckpt.data(), ckpt.size(), 0, flags) != ckpt.size()) {
                        throw std::runtime_error("failed to restore the checkpoint");
                    }
                    if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_ckpt, -1)) {
                        throw std::runtime_error("failed to remove the old tail");
                    }
                    v = std::max(v, nmse(ref, probe_logits(lctx.get(), n_ckpt)));
                    // back to the checkpoint, the next round starts from it
                    if (llama_state_seq_set_data_ext(lctx.get(), ckpt.data(), ckpt.size(), 0, flags) != ckpt.size() ||
                        !llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_ckpt, -1)) {
                        throw std::runtime_error("failed to restore the checkpoint");
                    }
                }
                report("checkpoint at " + std::to_string(n_ckpt) + " (" + dev_name + ")", v <= 1e-10, nmse_str(v));
            }

            // rollback of 1 to 5 draft tokens, to even and odd positions
            for (const uint32_t n_back : { 1u, 2u, 5u }) {
                ctx_opts opts;
                opts.n_rs_seq = 8;
                llama_context_ptr lctx_ref = make_ctx(opts);
                llama_context_ptr lctx     = make_ctx(opts);
                decode_range(lctx_ref.get(), tokens_long.data(), n_prefix, 0, 0, false);
                const std::vector<float> ref = probe_logits(lctx_ref.get(), n_prefix);

                // the rejected tokens are not the ones decoded after the rollback
                const std::vector<llama_token> draft = get_tokens(n_back, 128, seed + 2);
                decode_range(lctx.get(), tokens_long.data(), n_prefix, 0, 0, false);
                decode_range(lctx.get(), draft.data(), n_back, n_prefix, 0, false);
                if (!llama_memory_seq_rm(llama_get_memory(lctx.get()), 0, n_prefix, -1)) {
                    throw std::runtime_error("failed to roll back");
                }
                const double v = nmse(ref, probe_logits(lctx.get(), n_prefix));
                report("rollback of " + std::to_string(n_back) + " (" + dev_name + ")", v <= 1e-4, nmse_str(v));
            }

            // 2 sequences of other tokens in one batch
            for (const bool unified : { false, true }) {
                ctx_opts opts;
                opts.n_seq_max  = 2;
                opts.kv_unified = unified;
                llama_context_ptr lctx = make_ctx(opts);
                const uint32_t n = 60;
                common_batch batch(lctx.get());
                for (uint32_t i = 0; i < n; i++) {
                    batch.add(tokens_long[i],     i, 0, true);
                    batch.add(tokens_long[n + i], i, 1, true);
                }
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                    throw std::runtime_error("failed to decode batch");
                }
                std::vector<float> both[2];
                for (uint32_t i = 0; i < 2*n; i++) {
                    const float * logits_ith = llama_get_logits_ith(lctx.get(), i);
                    both[i % 2].insert(both[i % 2].end(), logits_ith, logits_ith + n_vocab);
                }
                double v = 0.0;
                for (uint32_t s = 0; s < 2; s++) {
                    const std::vector<llama_token> seq(tokens_long.begin() + s*n, tokens_long.begin() + (s + 1)*n);
                    v = std::max(v, nmse(get_logits(model.get(), make_ctx({}).get(), seq), both[s]));
                }
                report(std::string("2 sequences, ") + (unified ? "unified" : "split") + " KV (" + dev_name + ")", v <= 1e-4, nmse_str(v));
            }
        } catch (const std::exception & err) {
            report(dev_name, false, err.what());
        }

        // quantized caches: every row is selected, the quantized index K would change the selection
        try {
            llama_model_ptr model = get_model(gguf_all.get(), nullptr, seed, stdev, devs);
            const ggml_type DEF = GGML_TYPE_COUNT;
            auto run = [&](ggml_type type_k, std::string & log) {
                llama_context_ptr lctx;
                log = capture_log([&]() { lctx = get_ctx_kv(model.get(), type_k, GGML_TYPE_F16, DEF, DEF); });
                if (!lctx) {
                    throw std::runtime_error(std::string("failed to create a context with K type ") + ggml_type_name(type_k));
                }
                return get_logits_steps(model.get(), lctx.get(), tokens_long, n_prefix);
            };
            std::string log;
            const std::vector<float> ref = run(GGML_TYPE_F16, log);
            const std::vector<float> q8  = run(GGML_TYPE_Q8_0, log);
            const double v_q8 = nmse(ref, q8);
            const double v_q4 = nmse(ref, run(GGML_TYPE_Q4_0, log));
            report("KV q8_0 (" + dev_name_base + ")", v_q8 > 0.0 && v_q8 <= 1e-4, nmse_str(v_q8));
            report("KV q4_0 (" + dev_name_base + ")", v_q4 > v_q8 && v_q4 <= 3e-2, nmse_str(v_q4));

            const double v_tbq = nmse(q8, run(GGML_TYPE_TBQ3_0, log));
            const bool warned = log.find("q8_0") != std::string::npos;
            report("KV tbq3_0 is q8_0 (" + dev_name_base + ")", v_tbq <= 1e-10 && warned, nmse_str(v_tbq) + (warned ? ", warned" : ", no warning"));
        } catch (const std::exception & err) {
            report("KV types (" + dev_name_base + ")", false, err.what());
        }
    }

    return all_ok ? 0 : 1;
}

// llama_rot_inv(llama_rot_fwd(x)) must give x back, with and without the random signs, for n = 32 and 128; returns the worst NMSE
static double rot_roundtrip_nmse(ggml_backend_dev_t dev, size_t seed) {
    double worst = 0.0;
    for (const int64_t n : { 32, 128 }) {
        const int64_t n_x = 3*n; // a row of 3 heads
        const int64_t n_r = 5;

        std::mt19937 rng(seed + (size_t) n);
        std::normal_distribution<float> dist(0.0f, 1.0f);
        std::vector<float> x(n_x*n_r), mat(n*n), sign(n);
        for (float & v : x) {
            v = dist(rng);
        }
        for (int64_t i = 0; i < n; i++) {
            for (int64_t j = 0; j < n; j++) {
                mat[i*n + j] = (__builtin_popcountll(i & j) % 2 ? -1.0f : 1.0f) / std::sqrt((float) n);
            }
            sign[i] = rng() % 2 ? -1.0f : 1.0f;
        }

        ggml_init_params params = { 64*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        ggml_tensor * t_x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_x, n_r);
        ggml_tensor * t_mat  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
        ggml_tensor * t_sign = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);

        auto roundtrip = [&](bool use_sign) {
            llama_rot rot;
            rot.mat  = t_mat;
            rot.sign = use_sign ? t_sign : nullptr;
            return llama_rot_inv(ctx.get(), llama_rot_fwd(ctx.get(), t_x, rot), rot);
        };
        ggml_tensor * out_sign  = roundtrip(true);
        ggml_tensor * out_plain = roundtrip(false);
        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out_sign);
        ggml_build_forward_expand(gf, out_plain);

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
        ggml_backend_tensor_set(t_x,    x.data(),    0, ggml_nbytes(t_x));
        ggml_backend_tensor_set(t_mat,  mat.data(),  0, ggml_nbytes(t_mat));
        ggml_backend_tensor_set(t_sign, sign.data(), 0, ggml_nbytes(t_sign));
        if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to compute the rotation graph");
        }

        for (ggml_tensor * out : { out_sign, out_plain }) {
            std::vector<float> y(n_x*n_r);
            ggml_backend_tensor_get(out, y.data(), 0, ggml_nbytes(out));
            worst = std::max(worst, nmse(x, y));
        }
    }
    return worst;
}

// KV cache types on inkling2 and inkling2_loop with 128-wide heads, so that the cache rotation (and the TBQ signs) applies:
// the logits of a prompt longer than n_ubatch (non-vec flash attention) and of 1-3 token steps (vec flash attention)
// must stay within a per-type NMSE of the F16 cache; a TBQ cache must survive a state save/load,
// and must be refused where the rotation cannot be built; a K-shift of a TBQ cache must rotate back and forth with the signs
static int test_kv_types(const std::string & arch_filter, const size_t seed, const float stdev, const char * target_backend) {
    const bool run_inkling = arch_matches(arch_filter, LLM_ARCH_INKLING2) || arch_matches(arch_filter, LLM_ARCH_INKLING2_LOOP);
    const bool run_kshift  = arch_matches(arch_filter, LLM_ARCH_BAILINGMOE2);
    const bool run_mla     = arch_matches(arch_filter, LLM_ARCH_BAILINGMOE3) ||
                             arch_matches(arch_filter, LLM_ARCH_GLM5_NEXT)   ||
                             arch_matches(arch_filter, LLM_ARCH_HY_V4_FLASH) ||
                             arch_matches(arch_filter, LLM_ARCH_QWEN4EXP);
    if (!run_inkling && !run_kshift && !run_mla) {
        return 0;
    }

    std::vector<std::pair<std::string, std::vector<ggml_backend_dev_t>>> configs = { { "CPU", {} } };
    if (ggml_backend_dev_t gpu = get_gpu(target_backend, nullptr)) {
        configs.push_back({ ggml_backend_dev_name(gpu), { gpu } });
    }

    const ggml_type F16 = GGML_TYPE_F16;
    const ggml_type DEF = GGML_TYPE_COUNT; // the sliding-window cache takes the full cache types

    struct kv_variant {
        const char * name;
        ggml_type    type_k;
        ggml_type    type_v;
        ggml_type    type_k_swa;
        ggml_type    type_v_swa;
        double       nmse_max; // about 2x the worst of 8 seeds on both archs, CPU and Metal
    };
    const std::vector<kv_variant> variants = {
        { "q8_0",                  GGML_TYPE_Q8_0,   GGML_TYPE_Q8_0,   DEF,            DEF,            1e-4 },
        { "q4_0",                  GGML_TYPE_Q4_0,   GGML_TYPE_Q4_0,   DEF,            DEF,            3e-2 },
        { "iq4_nl",                GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, DEF,            DEF,            3e-2 },
        { "tbq3_0",                GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF,            DEF,            1e-1 },
        { "tbq2_0",                GGML_TYPE_TBQ2_0, GGML_TYPE_TBQ2_0, DEF,            DEF,            4e-1 },
        { "tbq3_0, SWA q8_0",      GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1e-2 },
    };

    bool all_ok = true;
    auto report = [&](const std::string & name, bool ok, const std::string & detail) {
        LOG("KV types %s: %s (%s)\n", name.c_str(), ok ? "OK" : "FAIL", detail.c_str());
        all_ok = all_ok && ok;
    };
    auto nmse_str = [](double v) {
        char buf[32];
        snprintf(buf, sizeof(buf), "NMSE %.2e", v);
        return std::string(buf);
    };

    for (const auto & [dev_name, devs] : configs) {
        // the rotation must be its own inverse on this backend, with the fast Walsh-Hadamard path
        {
            ggml_backend_dev_t dev = devs.empty() ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU) : devs[0];
            bool ok = true;
            std::string detail;
            try {
                const double v = rot_roundtrip_nmse(dev, seed);
                detail = nmse_str(v);
                ok = v <= 1e-10;
            } catch (const std::exception & err) {
                ok = false;
                detail = err.what();
            }
            report(std::string("rotation round trip (") + dev_name + ")", ok, detail);
        }

        if (run_inkling) {
            for (const llm_arch arch : { LLM_ARCH_INKLING2, LLM_ARCH_INKLING2_LOOP }) {
                if (!arch_matches(arch_filter, arch)) {
                    continue;
                }
                const std::string prefix = std::string(llama_arch_name(arch)) + " (" + dev_name + ")";

                // a prompt over n_ubatch = 64 and past the window (n_ctx/8 = 32), then steps of 1 to 3 tokens
                const uint32_t n_prompt = 100;
                const std::vector<llama_token> tokens = get_tokens(n_prompt + 20, 128, seed);

                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
                gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KEY_LENGTH).c_str(),   128);
                gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_VALUE_LENGTH).c_str(), 128);

                try {
                    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);

                    llama_context_ptr lctx_ref = get_ctx_kv(model.get(), F16, F16, DEF, DEF);
                    if (!lctx_ref) {
                        throw std::runtime_error("failed to create the F16 context");
                    }
                    const std::vector<float> logits_ref = get_logits_steps(model.get(), lctx_ref.get(), tokens, n_prompt);

                    for (const kv_variant & v : variants) {
                        bool ok = true;
                        std::string detail;
                        try {
                            llama_context_ptr lctx;
                            const std::string log = capture_log([&]() {
                                lctx = get_ctx_kv(model.get(), v.type_k, v.type_v, v.type_k_swa, v.type_v_swa);
                            });
                            if (!lctx) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            const double nmse_val = nmse(logits_ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt));
                            detail = nmse_str(nmse_val) + ", max " + nmse_str(v.nmse_max).substr(5);
                            ok = nmse_val <= v.nmse_max;
                            if (!getenv("LLAMA_INDEXED_BIAS_DISABLE") &&
                                log.find("Flash Attention with indexed bias enabled") == std::string::npos) {
                                ok = false;
                                detail += ", indexed bias not enabled";
                            }
                        } catch (const std::exception & err) {
                            ok = false;
                            detail = err.what();
                        }
                        report(prefix + ", " + v.name, ok, detail);
                    }

                    // a saved TBQ cache restores bit for bit
                    {
                        bool ok = true;
                        std::string detail;
                        try {
                            const uint32_t n_prefix = 80;
                            const uint32_t n_probe  = 8;
                            const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                            auto probe_logits = [&](llama_context * lctx) {
                                decode_range(lctx, tokens.data() + n_prefix, n_probe, n_prefix, 0, true);
                                std::vector<float> ret;
                                for (uint32_t i = 0; i < n_probe; i++) {
                                    const float * logits_ith = llama_get_logits_ith(lctx, i);
                                    ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                                }
                                return ret;
                            };
                            const ggml_type T = GGML_TYPE_TBQ3_0;
                            llama_context_ptr lctx  = get_ctx_kv(model.get(), T, T, DEF, DEF);
                            llama_context_ptr lctx2 = get_ctx_kv(model.get(), T, T, DEF, DEF);
                            if (!lctx || !lctx2) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
                            std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
                            if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                                throw std::runtime_error("failed to save the sequence state");
                            }
                            const std::vector<float> logits_a = probe_logits(lctx.get());
                            if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                                throw std::runtime_error("failed to restore the sequence state");
                            }
                            const double nmse_val = nmse(logits_a, probe_logits(lctx2.get()));
                            detail = nmse_str(nmse_val);
                            ok = nmse_val <= 1e-10;
                        } catch (const std::exception & err) {
                            ok = false;
                            detail = err.what();
                        }
                        report(prefix + ", tbq3_0 state save/load", ok, detail);
                    }

                    // a quantized sliding-window V cache needs flash attention like the full one
                    {
                        bool failed = false;
                        capture_log([&]() {
                            failed = get_ctx_kv(model.get(), F16, F16, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, LLAMA_FLASH_ATTN_TYPE_DISABLED) == nullptr;
                        });
                        report(prefix + ", quantized SWA V without flash attention refused", failed, failed ? "refused" : "accepted");
                    }
                } catch (const std::exception & err) {
                    report(prefix, false, err.what());
                }

                // the fixture's 32-wide heads now use 32-wide FWHT rotation; turning rotation off still warns
                try {
                    gguf_context_ptr gguf_ctx32 = get_gguf_ctx(arch, true);
                    llama_model_ptr model = get_model(gguf_ctx32.get(), nullptr, seed, stdev, devs);
                    llama_context_ptr lctx_f16 = get_ctx_kv(model.get(), F16, F16, DEF, DEF);
                    if (!lctx_f16) {
                        throw std::runtime_error("failed to create the F16 context");
                    }
                    const std::vector<float> logits_32 = get_logits_steps(model.get(), lctx_f16.get(), tokens, n_prompt);

                    llama_context_ptr lctx_tbq;
                    const std::string log = capture_log([&]() {
                        lctx_tbq = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF);
                    });
                    if (!lctx_tbq) {
                        throw std::runtime_error("failed to create tbq3_0 context");
                    }
                    const bool has_rot32 = log.find("n_rot_k = 32, n_embd_head_k_all = 32") != std::string::npos;
                    const double nmse_32 = nmse(logits_32, get_logits_steps(model.get(), lctx_tbq.get(), tokens, n_prompt));
                    report(prefix + ", tbq3_0 with 32-wide heads", has_rot32 && nmse_32 <= 1.5e-1,
                            nmse_str(nmse_32) + (has_rot32 ? ", n_rot=32" : ", missing n_rot=32"));

                    llama_model_set_attn_rot(model.get(), false);
                    bool created = false;
                    const std::string log2 = capture_log([&]() {
                        created = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF) != nullptr;
                    });
                    const bool warned = log2.find("without attention rotation") != std::string::npos;
                    report(prefix + ", tbq3_0 with the rotation turned off warns", created && warned,
                            created ? (warned ? "warned" : "no warning") : "refused");
                } catch (const std::exception & err) {
                    report(prefix + ", 32-wide heads", false, err.what());
                }

                // unequal head sizes across SWA (96-wide -> n_rot=32) and full (128-wide -> n_rot=128/64) layers
                if (arch == LLM_ARCH_INKLING2) {
                    try {
                        gguf_context_ptr gguf_mix = get_gguf_ctx(arch, true);
                        gguf_set_val_u32(gguf_mix.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KEY_LENGTH).c_str(),       128);
                        gguf_set_val_u32(gguf_mix.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_VALUE_LENGTH).c_str(),     128);
                        gguf_set_val_u32(gguf_mix.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KEY_LENGTH_SWA).c_str(),   96);
                        gguf_set_val_u32(gguf_mix.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_VALUE_LENGTH_SWA).c_str(), 96);
                        llama_model_ptr model = get_model(gguf_mix.get(), nullptr, seed, stdev, devs);

                        llama_context_ptr lctx_f16 = get_ctx_kv(model.get(), F16, F16, DEF, DEF);
                        if (!lctx_f16) {
                            throw std::runtime_error("failed to create the F16 context");
                        }
                        const std::vector<float> logits_mix = get_logits_steps(model.get(), lctx_f16.get(), tokens, n_prompt);

                        llama_context_ptr lctx_tbq;
                        const std::string log = capture_log([&]() {
                            lctx_tbq = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF);
                        });
                        if (!lctx_tbq) {
                            throw std::runtime_error("failed to create tbq3_0 context");
                        }
                        const bool has_full = log.find("n_rot_k = 128, n_embd_head_k_all = 128") != std::string::npos;
                        const bool has_swa  = log.find("n_rot_k = 32, n_embd_head_k_all = 96")   != std::string::npos;
                        const double nmse_mix = nmse(logits_mix, get_logits_steps(model.get(), lctx_tbq.get(), tokens, n_prompt));
                        report(prefix + ", tbq3_0 with 128/96-wide heads", has_full && has_swa && nmse_mix <= 1.5e-1,
                                nmse_str(nmse_mix) + (has_full && has_swa ? ", n_rot=128/32" : ", missing n_rot"));

                        // non-TBQ quant types must keep master's % 64 rule (n_rot=0 on 96-wide SWA heads)
                        llama_context_ptr lctx_q8;
                        const std::string log_q8 = capture_log([&]() {
                            lctx_q8 = get_ctx_kv(model.get(), GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, DEF, DEF);
                        });
                        const bool q8_full = log_q8.find("n_rot_k = 128, n_embd_head_k_all = 128") != std::string::npos;
                        const bool q8_swa  = log_q8.find("n_rot_k = 0, n_embd_head_k_all = 96")    != std::string::npos;
                        report(prefix + ", q8_0 with 128/96-wide heads keeps % 64 rule", lctx_q8 && q8_full && q8_swa,
                                q8_full && q8_swa ? "n_rot=128/0" : "unexpected n_rot");
                    } catch (const std::exception & err) {
                        report(prefix + ", 128/96-wide heads", false, err.what());
                    }
                }
            }
        }

        // MLA (bailingmoe3, glm5-next, hy_v4_flash) and sparse GQA (qwen4exp) with TBQ/IQ4_NL:
        // tests MLA 64-wide rotation + pre-wv_b inverse rotation, Metal dk=512/576 vec FA (dense and sparse),
        // rotated TBQ indexer caches (and q8_0 fallback when indexer_head_size % 64 != 0), and MLA K-shift
        if (run_mla) {
            auto filter_idx_scores = [](const kq_capture & cap) {
                std::vector<std::pair<std::string, std::vector<float>>> out;
                for (const auto & e : cap.data) {
                    if (strncmp(e.first.c_str(), "indexer_score-", 14) == 0) {
                        out.push_back(e);
                    }
                }
                return out;
            };

            for (const llm_arch arch : { LLM_ARCH_BAILINGMOE3, LLM_ARCH_GLM5_NEXT, LLM_ARCH_HY_V4_FLASH, LLM_ARCH_QWEN4EXP }) {
                if (!arch_matches(arch_filter, arch)) {
                    continue;
                }
                const std::string prefix = std::string(llama_arch_name(arch)) + " (" + dev_name + ")";
                const bool has_indexer = arch != LLM_ARCH_BAILINGMOE3;
                const bool has_swa     = arch == LLM_ARCH_HY_V4_FLASH;

                const uint32_t n_prompt = 100;
                const std::vector<llama_token> tokens = get_tokens(n_prompt + 20, 128, seed);

                gguf_context_ptr gguf_ctx = get_gguf_ctx(arch, true);
                if (has_indexer) {
                    // keep n_kv_max <= 4096 so Metal runs the sparse FA path while still selecting every token in the 256-cell context
                    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 256);
                }
                if (arch == LLM_ARCH_HY_V4_FLASH) {
                    // match the real model's 128-wide indexer so rotated TBQ runs on the indexer cache
                    gguf_set_val_u32(gguf_ctx.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH).c_str(), 128);
                }

                try {
                    llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);

                    kq_capture cap_ref;
                    cap_ref.active = has_indexer;
                    llama_context_ptr lctx_ref = get_ctx_kv(model.get(), F16, F16, DEF, DEF, LLAMA_FLASH_ATTN_TYPE_AUTO, has_indexer ? &cap_ref : nullptr);
                    if (!lctx_ref) {
                        throw std::runtime_error("failed to create the F16 context");
                    }
                    const std::vector<float> logits_ref = get_logits_steps(model.get(), lctx_ref.get(), tokens, n_prompt);
                    const auto idx_ref = filter_idx_scores(cap_ref);
                    if (has_indexer && idx_ref.empty()) {
                        throw std::runtime_error("no indexer_score tensors captured");
                    }

                    std::vector<kv_variant> mla_variants = {
                        { "iq4_nl", GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, DEF, DEF, 3e-2   },
                        { "tbq3_0", GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF, 1.5e-1 },
                        { "tbq2_0", GGML_TYPE_TBQ2_0, GGML_TYPE_TBQ2_0, DEF, DEF, 7e-1   },
                    };
                    if (has_swa) {
                        mla_variants.push_back({ "tbq3_0, SWA q8_0", GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 1e-1 });
                    }

                    for (const kv_variant & v : mla_variants) {
                        bool ok = true;
                        std::string detail;
                        try {
                            kq_capture cap;
                            cap.active = has_indexer;
                            llama_context_ptr lctx;
                            const std::string log = capture_log([&]() {
                                lctx = get_ctx_kv(model.get(), v.type_k, v.type_v, v.type_k_swa, v.type_v_swa,
                                        LLAMA_FLASH_ATTN_TYPE_AUTO, has_indexer ? &cap : nullptr);
                            });
                            if (!lctx) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            const bool is_tbq = v.type_k == GGML_TYPE_TBQ3_0 || v.type_k == GGML_TYPE_TBQ2_0;
                            const bool warned = log.find("indexer key cache cannot use") != std::string::npos;
                            const double nmse_val = nmse(logits_ref, get_logits_steps(model.get(), lctx.get(), tokens, n_prompt));
                            detail = nmse_str(nmse_val) + ", max " + nmse_str(v.nmse_max).substr(5);
                            ok = nmse_val <= v.nmse_max;
                            if (has_indexer) {
                                const double idx_max = v.type_k == GGML_TYPE_TBQ2_0 ? 9e-1 : v.type_k == GGML_TYPE_TBQ3_0 ? 3e-1 : 7e-2;
                                const kq_diff idx_diff = compare_kq(idx_ref, filter_idx_scores(cap), idx_max);
                                detail += ", idx " + nmse_str(idx_diff.worst);
                                if (!(idx_diff.worst <= idx_max)) {
                                    ok = false;
                                }
                                if (is_tbq) {
                                    const int idx_row = arch == LLM_ARCH_GLM5_NEXT ? 384 : 256;
                                    const std::string want_rot = "n_rot_k = 64, n_embd_head_k_all = " + std::to_string(idx_row);
                                    if (warned) {
                                        ok = false;
                                        detail += ", unexpected indexer fallback warning";
                                    }
                                    if (log.find(want_rot) == std::string::npos) {
                                        ok = false;
                                        detail += ", missing indexer rotation";
                                    }
                                }
                            }
                        } catch (const std::exception & err) {
                            ok = false;
                            detail = err.what();
                        }
                        report(prefix + ", " + v.name, ok, detail);
                    }

                    // state save/load round trip on rotated TBQ cache (MLA and rotated indexer)
                    if (arch == LLM_ARCH_BAILINGMOE3 || arch == LLM_ARCH_QWEN4EXP) {
                        bool ok = true;
                        std::string detail;
                        try {
                            const uint32_t n_prefix = 80;
                            const uint32_t n_probe  = 8;
                            const uint32_t n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
                            auto probe_logits = [&](llama_context * lctx) {
                                decode_range(lctx, tokens.data() + n_prefix, n_probe, n_prefix, 0, true);
                                std::vector<float> ret;
                                for (uint32_t i = 0; i < n_probe; i++) {
                                    const float * logits_ith = llama_get_logits_ith(lctx, i);
                                    ret.insert(ret.end(), logits_ith, logits_ith + n_vocab);
                                }
                                return ret;
                            };
                            const ggml_type T = GGML_TYPE_TBQ3_0;
                            llama_context_ptr lctx  = get_ctx_kv(model.get(), T, T, DEF, DEF);
                            llama_context_ptr lctx2 = get_ctx_kv(model.get(), T, T, DEF, DEF);
                            if (!lctx || !lctx2) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            decode_range(lctx.get(), tokens.data(), n_prefix, 0, 0, false);
                            std::vector<uint8_t> state(llama_state_seq_get_size(lctx.get(), 0));
                            if (llama_state_seq_get_data(lctx.get(), state.data(), state.size(), 0) != state.size()) {
                                throw std::runtime_error("failed to save the sequence state");
                            }
                            const std::vector<float> logits_a = probe_logits(lctx.get());
                            if (llama_state_seq_set_data(lctx2.get(), state.data(), state.size(), 0) != state.size()) {
                                throw std::runtime_error("failed to restore the sequence state");
                            }
                            const double nmse_val = nmse(logits_a, probe_logits(lctx2.get()));
                            detail = nmse_str(nmse_val);
                            ok = nmse_val <= 1e-10;
                        } catch (const std::exception & err) {
                            ok = false;
                            detail = err.what();
                        }
                        report(prefix + ", tbq3_0 state save/load", ok, detail);
                    }

                    if (arch == LLM_ARCH_BAILINGMOE3) {
                        // unified cache with kv_rows fused gather-dequant on tbq3_0 (prefill + decode)
                        {
                            bool ok = true;
                            std::string detail;
                            try {
                                llama_context_params cp = llama_context_default_params();
                                cp.n_ctx           = 0;
                                cp.n_threads       = 4;
                                cp.n_threads_batch = 4;
                                cp.n_ubatch        = 64;
                                cp.n_seq_max       = 2;
                                cp.kv_unified      = true;
                                cp.type_k          = GGML_TYPE_TBQ3_0;
                                cp.type_v          = GGML_TYPE_TBQ3_0;
                                cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

                                llama_context_ptr lctx_u;
                                const std::string log = capture_log([&]() {
                                    lctx_u.reset(llama_init_from_model(model.get(), cp));
                                });
                                if (!lctx_u) {
                                    throw std::runtime_error("failed to create unified tbq3_0 context");
                                }
                                const bool has_kv_rows = log.find("Flash Attention over K/V rows enabled") != std::string::npos;
                                const double nmse_val = nmse(logits_ref, get_logits_steps(model.get(), lctx_u.get(), tokens, n_prompt));
                                detail = nmse_str(nmse_val) + (has_kv_rows ? ", kv_rows" : ", no kv_rows");
                                ok = has_kv_rows && nmse_val <= 1.5e-1;
                            } catch (const std::exception & err) {
                                ok = false;
                                detail = err.what();
                            }
                            report(prefix + ", tbq3_0 unified kv_rows", ok, detail);
                        }

                        // MLA quantized K implies quantized V (a view of K), so flash attention is required
                        {
                            bool failed = false;
                            capture_log([&]() {
                                failed = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, F16, DEF, DEF, LLAMA_FLASH_ATTN_TYPE_DISABLED) == nullptr;
                            });
                            report(prefix + ", MLA quantized K without flash attention refused", failed, failed ? "refused" : "accepted");
                        }

                        // MLA K-shift on tbq3_0 with flash attention on both CPU and Metal:
                        // decoding the prefix at [d, d+n) and shifting by -d must match [0, n) up to k_pe requantization
                        {
                            bool ok = true;
                            std::string detail;
                            try {
                                const uint32_t  n_prefix = 40;
                                const uint32_t  n_probe  = 8;
                                const llama_pos d        = 64;
                                const std::vector<llama_token> ktokens = get_tokens(n_prefix + n_probe, 128, seed);
                                const std::vector<llama_token> prefix_tok(ktokens.begin(), ktokens.begin() + n_prefix);
                                const std::vector<llama_token> probe_tok (ktokens.begin() + n_prefix, ktokens.end());
                                const std::vector<std::vector<kv_shift_move>> steps_shift = { { { d, d + (llama_pos) n_prefix, -d } } };

                                llama_context_ptr lctx = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF);
                                if (!lctx) {
                                    throw std::runtime_error("failed to create llama context");
                                }
                                kq_capture cap;
                                const std::vector<float> logits_a = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, 0, {}, n_prefix);
                                const std::vector<float> logits_b = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, d, steps_shift, n_prefix);
                                const double nmse_val = nmse(logits_a, logits_b);
                                detail = nmse_str(nmse_val);
                                ok = nmse_val <= 1e-2;
                            } catch (const std::exception & err) {
                                ok = false;
                                detail = err.what();
                            }
                            report(prefix + ", tbq3_0 K-shift", ok, detail);
                        }
                        // MLA with kv_lora_rank not divisible by 32 (48 + 16 = 64 passes block-size check) must refuse TBQ
                        {
                            bool ok = false;
                            std::string detail;
                            try {
                                gguf_context_ptr gguf_bad = get_gguf_ctx(arch, true);
                                gguf_set_val_u32(gguf_bad.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KV_LORA_RANK).c_str(),     48);
                                gguf_set_val_u32(gguf_bad.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KEY_LENGTH).c_str(),       64);
                                gguf_set_val_u32(gguf_bad.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_KEY_LENGTH_MLA).c_str(),   64);
                                gguf_set_val_u32(gguf_bad.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_DIMENSION_COUNT).c_str(),       16);
                                const std::vector<uint32_t> secs = { 2, 3, 3, 0 };
                                gguf_set_arr_data(gguf_bad.get(), llama_arch_kv_name(arch, LLM_KV_ROPE_DIMENSION_SECTIONS).c_str(),
                                        GGUF_TYPE_UINT32, secs.data(), secs.size());
                                llama_model_ptr model_bad = get_model(gguf_bad.get(), nullptr, seed, stdev, devs);
                                bool refused = false;
                                const std::string log = capture_log([&]() {
                                    refused = get_ctx_kv(model_bad.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF) == nullptr;
                                });
                                const bool named = log.find("needs the attention rotation") != std::string::npos;
                                ok = refused && named;
                                detail = refused ? (named ? "refused" : "refused without reason") : "accepted";
                            } catch (const std::exception & err) {
                                detail = err.what();
                            }
                            report(prefix + ", MLA kv_lora_rank=48 tbq3_0 refused", ok, detail);
                        }
                    }

                    if (arch == LLM_ARCH_GLM5_NEXT) {
                        // K-shift must leave the raw pooled indexer cache untouched while shifting MLA k_pe
                        bool ok = true;
                        std::string detail;
                        try {
                            const uint32_t  n_prefix = 40;
                            const uint32_t  n_probe  = 8;
                            const llama_pos d        = 64;
                            const std::vector<llama_token> ktokens = get_tokens(n_prefix + n_probe, 128, seed);
                            const std::vector<llama_token> prefix_tok(ktokens.begin(), ktokens.begin() + n_prefix);
                            const std::vector<llama_token> probe_tok (ktokens.begin() + n_prefix, ktokens.end());
                            const std::vector<std::vector<kv_shift_move>> steps_shift = { { { d, d + (llama_pos) n_prefix, -d } } };

                            kq_capture cap;
                            llama_context_ptr lctx = get_ctx_kv(model.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF, LLAMA_FLASH_ATTN_TYPE_AUTO, &cap);
                            if (!lctx) {
                                throw std::runtime_error("failed to create llama context");
                            }
                            const std::vector<float> logits_a = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, 0, {}, n_prefix);
                            const auto idx_a = filter_idx_scores(cap);
                            const std::vector<float> logits_b = get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, d, steps_shift, n_prefix);
                            const auto idx_b = filter_idx_scores(cap);
                            const double nmse_val = nmse(logits_a, logits_b);
                            const kq_diff idx_diff = compare_kq(idx_a, idx_b, 1e-4);
                            detail = nmse_str(nmse_val) + ", idx " + nmse_str(idx_diff.worst);
                            ok = nmse_val <= 1e-2 && idx_diff.worst <= 1e-4;
                        } catch (const std::exception & err) {
                            ok = false;
                            detail = err.what();
                        }
                        report(prefix + ", tbq3_0 indexer K-shift", ok, detail);
                    }

                    // 96-wide indexer now uses 32-wide rotated TBQ; 80-wide indexer (not % 32) falls back to q8_0
                    if (arch == LLM_ARCH_HY_V4_FLASH) {
                        {
                            bool ok = true;
                            std::string detail;
                            try {
                                gguf_context_ptr gguf_96 = get_gguf_ctx(arch, true);
                                gguf_set_val_u32(gguf_96.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 256);
                                llama_model_ptr model_96 = get_model(gguf_96.get(), nullptr, seed, stdev, devs);

                                kq_capture cap_f16;
                                cap_f16.active = true;
                                llama_context_ptr lctx_f16 = get_ctx_kv(model_96.get(), F16, F16, DEF, DEF, LLAMA_FLASH_ATTN_TYPE_AUTO, &cap_f16);
                                if (!lctx_f16) {
                                    throw std::runtime_error("failed to create the F16 context");
                                }
                                const std::vector<float> logits_96 = get_logits_steps(model_96.get(), lctx_f16.get(), tokens, n_prompt);

                                kq_capture cap_tbq;
                                cap_tbq.active = true;
                                llama_context_ptr lctx_tbq;
                                const std::string log = capture_log([&]() {
                                    lctx_tbq = get_ctx_kv(model_96.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF, LLAMA_FLASH_ATTN_TYPE_AUTO, &cap_tbq);
                                });
                                if (!lctx_tbq) {
                                    throw std::runtime_error("failed to create tbq3_0 context");
                                }
                                const bool warned    = log.find("indexer key cache cannot use") != std::string::npos;
                                const bool has_rot32 = log.find("n_rot_k = 32, n_embd_head_k_all = 192") != std::string::npos;
                                const double nmse_val = nmse(logits_96, get_logits_steps(model_96.get(), lctx_tbq.get(), tokens, n_prompt));
                                const kq_diff idx_diff = compare_kq(filter_idx_scores(cap_f16), filter_idx_scores(cap_tbq), 3e-1);
                                detail = nmse_str(nmse_val) + ", idx " + nmse_str(idx_diff.worst) + (has_rot32 ? ", n_rot=32" : ", missing n_rot=32");
                                ok = !warned && has_rot32 && nmse_val <= 1.5e-1 && idx_diff.worst <= 3e-1;
                            } catch (const std::exception & err) {
                                ok = false;
                                detail = err.what();
                            }
                            report(prefix + ", 96-wide indexer tbq3_0 rotated", ok, detail);
                        }
                        {
                            bool ok = true;
                            std::string detail;
                            try {
                                gguf_context_ptr gguf_80 = get_gguf_ctx(arch, true);
                                gguf_set_val_u32(gguf_80.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_TOP_K).c_str(), 256);
                                gguf_set_val_u32(gguf_80.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH).c_str(), 80);
                                llama_model_ptr model_80 = get_model(gguf_80.get(), nullptr, seed, stdev, devs);

                                llama_context_ptr lctx_f16 = get_ctx_kv(model_80.get(), F16, F16, DEF, DEF);
                                if (!lctx_f16) {
                                    throw std::runtime_error("failed to create the F16 context");
                                }
                                const std::vector<float> logits_80 = get_logits_steps(model_80.get(), lctx_f16.get(), tokens, n_prompt);

                                llama_context_ptr lctx_tbq;
                                const std::string log = capture_log([&]() {
                                    lctx_tbq = get_ctx_kv(model_80.get(), GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ3_0, DEF, DEF);
                                });
                                if (!lctx_tbq) {
                                    throw std::runtime_error("failed to create tbq3_0 context");
                                }
                                const bool warned = log.find("indexer key cache cannot use") != std::string::npos;
                                const double nmse_val = nmse(logits_80, get_logits_steps(model_80.get(), lctx_tbq.get(), tokens, n_prompt));
                                detail = nmse_str(nmse_val) + (warned ? ", warned" : ", no warning");
                                ok = warned && nmse_val <= 1.5e-1;
                            } catch (const std::exception & err) {
                                ok = false;
                                detail = err.what();
                            }
                            report(prefix + ", 80-wide indexer tbq3_0 fallback", ok, detail);
                        }
                    }
                } catch (const std::exception & err) {
                    report(prefix, false, err.what());
                }
            }
        }

        // K-shift of a rotated quantized K cache on a RoPE model with 128-wide heads (bailingmoe2), compared on the raw
        // attention scores as in test_kv_shift (flash attention off, F16 V): decoding the prefix at [d, d+n) and shifting it
        // by -d must give the scores of decoding it at [0, n), up to the requantization of K; a shift that misses the signs gives noise
        if (run_kshift) {
            const std::string prefix = std::string("bailingmoe2 (") + dev_name + ")";
            try {
                const uint32_t  n_prefix = 40;
                const uint32_t  n_probe  = 8;
                const llama_pos d        = 64;
                const llama_pos gap      = 16;
                const std::vector<llama_token> tokens = get_tokens(n_prefix + n_probe, 128, seed);
                const std::vector<llama_token> prefix_tok(tokens.begin(), tokens.begin() + n_prefix);
                const std::vector<llama_token> probe_tok (tokens.begin() + n_prefix, tokens.end());

                const std::vector<std::vector<kv_shift_move>> steps_shift = { { { d, d + (llama_pos) n_prefix, -d } } };
                // control: the second half of the prefix ends up gap positions too far; on q4_0, whose requantization error is
                // small, the scores must move well past that error, which shows that they depend on the K positions at all
                const std::vector<std::vector<kv_shift_move>> steps_ctrl  = { {
                    { d,                          d + (llama_pos) n_prefix/2, -d       },
                    { d + (llama_pos) n_prefix/2, d + (llama_pos) n_prefix,   -d + gap },
                } };

                gguf_context_ptr gguf_ctx = get_gguf_ctx(LLM_ARCH_BAILINGMOE2, true);
                llama_model_ptr model = get_model(gguf_ctx.get(), nullptr, seed, stdev, devs);

                struct shift_case {
                    ggml_type type_k;
                    double    kq_max; // the requantization error of K, as an NMSE of the scores
                };
                for (const shift_case & sc : { shift_case { GGML_TYPE_Q4_0, 6e-2 }, shift_case { GGML_TYPE_TBQ3_0, 2.5e-1 } }) {
                    llama_context_params ctx_params = llama_context_default_params();
                    ctx_params.n_ctx           = 0;
                    ctx_params.n_threads       = 4;
                    ctx_params.n_threads_batch = 4;
                    ctx_params.type_k          = sc.type_k;
                    ctx_params.type_v          = F16;
                    ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                    kq_capture cap;
                    ctx_params.cb_eval           = kq_capture_cb;
                    ctx_params.cb_eval_user_data = &cap;
                    llama_context_ptr lctx(llama_init_from_model(model.get(), ctx_params));
                    if (!lctx) {
                        throw std::runtime_error("failed to create llama context");
                    }

                    get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, 0, {}, n_prefix);
                    const auto kq_ref = cap.data;
                    get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, d, steps_shift, n_prefix);
                    const kq_diff diff_shift = compare_kq(kq_ref, cap.data, sc.kq_max);
                    get_logits_kv_shift(model.get(), lctx.get(), cap, prefix_tok, probe_tok, d, steps_ctrl, n_prefix + gap);
                    const kq_diff diff_ctrl = compare_kq(kq_ref, cap.data, sc.kq_max);

                    const bool sensitive = sc.type_k != GGML_TYPE_Q4_0 || diff_ctrl.worst > 4*diff_shift.worst;
                    const bool ok = !kq_ref.empty() && diff_shift.first_bad.empty() && sensitive;
                    char buf[128];
                    snprintf(buf, sizeof(buf), "kq NMSE %.2e, max %.2e, control %.2e", diff_shift.worst, sc.kq_max, diff_ctrl.worst);
                    report(prefix + ", " + ggml_type_name(sc.type_k) + " K-shift", ok, kq_ref.empty() ? "no kq captured" : buf);
                }
            } catch (const std::exception & err) {
                report(prefix + ", K-shift", false, err.what());
            }
        }
    }
    return all_ok ? 0 : 1;
}

int main(int argc, char ** argv) {
    // init the logger at max verbosity. filter with a custom callback respecting the user-configure verbosity
    common_log_set_verbosity_thold(LOG_LEVEL_DEBUG);
    common_init();
    llama_backend_init();

    // the reference runs keep the experts of file-backed models in the mapped file, see test_longhaul for the cache
    set_longhaul_resident(true);

    std::random_device rd;

    std::string arch_filter;
    size_t seed = rd();
    float stdev = 0.1f;
    std::string out;
    const char * target_backend = nullptr;
    bool kv_shift = false;
    bool rpc      = false;

    int verbosity = LOG_LEVEL_ERROR;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv);
            return 0;
        } else if (strcmp(argv[i], "-a") == 0 || strcmp(argv[i], "--arch") == 0) {
            if (i + 1 < argc) {
                const std::string arch_name = argv[++i];
                if (llama_arch_from_string(arch_name) != LLM_ARCH_UNKNOWN) {
                    // exact architecture name
                    arch_filter = "^" + arch_name + "$";
                } else {
                    try {
                        std::regex re(arch_name);
                        arch_filter = arch_name;
                    } catch (const std::regex_error & err) {
                        LOG_ERR("%s: invalid architecture regex: %s (%s)\n", __func__, arch_name.c_str(), err.what());
                        return 1;
                    }
                }
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-s") == 0 || strcmp(argv[i], "--seed") == 0) {
            if (i + 1 < argc) {
                seed = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--stdev") == 0) {
            if (i + 1 < argc) {
                stdev = std::stof(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-v") == 0) {
            if (i + 1 < argc) {
                verbosity = std::stoull(argv[++i]);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-o") == 0 || strcmp(argv[i], "--out") == 0) {
            if (i + 1 < argc) {
                out = argv[++i];
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--backend") == 0) {
            if (i + 1 < argc) {
                const char * backend_name = argv[++i];
                ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
                if (dev == nullptr) {
                    LOG_ERR("%s: unknown backend device: %s\n", __func__, backend_name);
                    return 1;
                }
                target_backend = ggml_backend_dev_name(dev);
            } else {
                usage(argv);
                return 1;
            }
        } else if (strcmp(argv[i], "--kv-shift") == 0) {
            kv_shift = true;
        } else if (strcmp(argv[i], "--rpc") == 0) {
            rpc = true;
        } else {
            LOG_ERR("%s: unknown argument: %s\n", __func__, argv[i]);
            usage(argv);
            return 1;
        }
    }
    if (stdev <= 0.0f) {
        LOG_ERR("%s: stdev must be > 0\n", __func__);
        return 1;
    }
    LOG_INF("%s: using seed %zu, stdev %f\n", __func__, seed, stdev);

    init_normal_pool(seed, stdev);

    try {
        if (!out.empty()) {
            return save_models(arch_filter, seed, stdev, verbosity, out);
        }
        if (kv_shift) {
            return test_kv_shift(arch_filter, seed, stdev, verbosity);
        }
        if (rpc) {
            int ret = test_longhaul_rpc(arch_filter, seed, stdev, target_backend);
            ret = test_tensor_rpc(arch_filter, seed, stdev, target_backend, argv[0]) != 0 ? 1 : ret;
            return test_kv_remote_rpc(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        }
        int ret = test_backends(arch_filter, seed, stdev, verbosity, target_backend);
        ret = test_rope_type(arch_filter, seed, stdev) != 0 ? 1 : ret;
        ret = test_tensor_syncs(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_tensor_layer_inp(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_tensor_fit(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_fit(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_nextn(LLM_ARCH_BAILINGMOE3, arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_nextn(LLM_ARCH_GLM5_NEXT,   arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_kolibri1(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_flint(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_vocab_flint(arch_filter) != 0 ? 1 : ret;
        ret = test_state_kolibri1(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_kv_types(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_qwen4exp(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_qwen4exp_mtp(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_state_glm5_next(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_engram(LLM_ARCH_HY_V4_FLASH, arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_longhaul_engram(LLM_ARCH_DEEPSEEK41,  arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        ret = test_deepseek41(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
        return test_hy_v4_flash(arch_filter, seed, stdev, target_backend) != 0 ? 1 : ret;
    } catch (const std::exception & err) {
        fprintf(stderr, "encountered runtime error: %s\n", err.what());
        return -1;
    }
}
