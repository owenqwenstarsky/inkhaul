#include "llama-moe-stream.h"

#include "llama-model.h"
#include "ggml-alloc.h"

#include <algorithm>
#include <cmath>
#include <numeric>

bool llama_moe_stream_plan::build(const std::vector<int32_t> & ids, int32_t used, int32_t experts,
                                  const int32_t * slots, int32_t capacity, int32_t rows) {
    routes.clear();
    waves.clear();
    if (!slots || used <= 0 || used > experts || capacity <= 0 || rows <= 0 ||
            ids.size() > INT32_MAX || ids.size() % used || ids.size()/used > (size_t) rows) {
        return false;
    }

    std::vector<int32_t> offsets((size_t) experts + 1);
    for (int32_t e : ids) {
        if (e < 0 || e >= experts) {
            return false;
        }
        ++offsets[e + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto cursor = offsets;
    std::vector<int32_t> order(ids.size());
    for (int32_t j = 0; j < (int32_t) ids.size(); ++j) {
        order[cursor[ids[j]]++] = j;
    }

    int32_t n = 0;
    routes.reserve(ids.size());
    // Consume every hit before a miss can evict a pending hit.
    for (bool resident : { true, false }) {
        for (int32_t e = 0; e < experts; ++e) {
            if ((slots[e] < capacity) != resident) {
                continue;
            }
            int32_t left = offsets[e + 1] - offsets[e];
            for (int32_t i = offsets[e]; left > 0;) {
                const bool held = i != offsets[e];
                if (held || n == 0 || n == capacity || left > rows - waves.back().count) {
                    waves.push_back({ (int32_t) routes.size(), 0, held });
                    n = 0;
                }
                const int32_t take = std::min(rows, left);
                routes.insert(routes.end(), order.begin() + i, order.begin() + i + take);
                waves.back().count += take;
                left -= take;
                i += take;
                n = held ? 0 : n + 1;
            }
        }
    }
    return true;
}

llama_moe_stream_graph::llama_moe_stream_graph(const llama_moe_stream_weights & w, ggml_tensor * input,
                                               ggml_tensor * output, int32_t n) :
        ctx(ggml_init({ 64*ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true })) {
    auto * c = ctx.get();
    graph = ggml_new_graph_custom(c, 64, false);
    ggml_graph_set_transient(graph);
    tokens = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);
    slots = ggml_new_tensor_2d(c, GGML_TYPE_I32, 1, n);
    routes = ggml_new_tensor_1d(c, GGML_TYPE_I32, n);

    // Cut dependencies at the outer graph without changing its tensor descriptors.
    auto leaf = [&](int i, ggml_tensor * src) {
        auto & a = leaves[i];
        a = *src;
        a.op = GGML_OP_NONE;
        a.view_src = nullptr;
        a.view_offs = 0;
        a.flags = 0;
        for (auto & arg : a.src) {
            arg = nullptr;
        }
        return &a;
    };
    auto mm = [&](int i, ggml_tensor * bank, ggml_tensor * x) {
        auto * y = ggml_mul_mat_id(c, leaf(i, bank), x, slots);
        if (w.policy) {
            w.policy->apply(y, w.original[i]);
        }
        return y;
    };

    auto * x = ggml_reshape_3d(c, ggml_get_rows(c, leaf(4, input), tokens), input->ne[0], 1, n);
    ggml_tensor * gate;
    ggml_tensor * up;
    if (w.merged) {
        auto * both = mm(3, w.merged, x);
        const int64_t ff = both->ne[0]/2;
        gate = ggml_view_3d(c, both, ff, 1, n, both->nb[1], both->nb[2], 0);
        up = ggml_view_3d(c, both, ff, 1, n, both->nb[1], both->nb[2], ff*both->nb[0]);
    } else {
        gate = mm(0, w.gate, x);
        up = mm(1, w.up, x);
    }
    ggml_tensor * hidden;
    if (w.clamp > 1e-6f) {
        gate = ggml_clamp(c, ggml_silu(c, gate), -INFINITY, w.clamp);
        up = ggml_clamp(c, up, -w.clamp, w.clamp);
        hidden = ggml_mul(c, gate, up);
    } else {
        hidden = ggml_swiglu_split(c, gate, up);
    }
    auto * down = mm(2, w.down, hidden);
    auto * dst = ggml_reshape_2d(c, leaf(5, output), output->ne[0], ggml_nrows(output));
    auto * scatter = ggml_set_rows(c, dst, ggml_reshape_2d(c, down, down->ne[0], n), routes);
    ggml_build_forward_expand(graph, scatter);
}

size_t llama_moe_stream_graph::required(ggml_backend_t backend, ggml_backend_buffer_type_t buft) const {
    size_t total = 0;
    const size_t align = ggml_backend_buft_get_alignment(buft);
    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
        if (t->op != GGML_OP_NONE && !ggml_backend_supports_op(backend, t)) {
            return 0;
        }
        if (!t->view_src) {
            const size_t size = ggml_backend_buft_get_alloc_size(buft, t);
            if (size > SIZE_MAX - (align - 1) || GGML_PAD(size, align) > SIZE_MAX - total) {
                return 0;
            }
            total += GGML_PAD(size, align);
        }
    }
    return total;
}

ggml_status llama_moe_stream_graph::run(ggml_backend_t backend, ggml_backend_buffer_t buffer,
                                       const int32_t * token_ids, const int32_t * slot_ids, const int32_t * route_ids) {
    const size_t bytes = required(backend, ggml_backend_buffer_get_type(buffer));
    if (!bytes || bytes > ggml_backend_buffer_get_size(buffer)) {
        return GGML_STATUS_FAILED;
    }
    ggml_backend_buffer_reset(buffer);
    auto alloc = ggml_tallocr_new(buffer);
    for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
        const auto status = t->view_src ? ggml_backend_view_init(t) : ggml_tallocr_alloc(&alloc, t);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    ggml_backend_tensor_set(tokens, token_ids, 0, ggml_nbytes(tokens));
    ggml_backend_tensor_set(slots, slot_ids, 0, ggml_nbytes(slots));
    ggml_backend_tensor_set(routes, route_ids, 0, ggml_nbytes(routes));
    return ggml_backend_graph_compute(backend, graph);
}
