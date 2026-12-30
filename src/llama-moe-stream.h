#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_moe_wave {
    int32_t first;
    int32_t count;
    bool held; // continuation of one expert already pinned by the preceding wave
};

struct llama_moe_stream_plan {
    std::vector<int32_t> routes;
    std::vector<llama_moe_wave> waves;

    bool build(const std::vector<int32_t> & ids, int32_t used, int32_t experts,
               const int32_t * slots, int32_t capacity, int32_t rows);
};

struct llama_prec_policy;

struct llama_moe_stream_weights {
    ggml_tensor * gate;
    ggml_tensor * up;
    ggml_tensor * down;
    ggml_tensor * merged;
    float clamp;
    const llama_prec_policy * policy;
    const ggml_tensor * original[4];
};

// Each call builds a bounded graph over external input, bank and output storage.
struct llama_moe_stream_graph {
    ggml_context_ptr ctx;
    ggml_cgraph * graph;
    ggml_tensor * tokens;
    ggml_tensor * slots;
    ggml_tensor * routes;
    ggml_tensor leaves[6];

    llama_moe_stream_graph(const llama_moe_stream_weights & weights, ggml_tensor * input, ggml_tensor * output, int32_t n);

    size_t required(ggml_backend_t backend, ggml_backend_buffer_type_t buft) const;
    ggml_status run(ggml_backend_t backend, ggml_backend_buffer_t buffer,
                    const int32_t * token_ids, const int32_t * slot_ids, const int32_t * route_ids);
};
