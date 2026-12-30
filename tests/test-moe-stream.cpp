#include "../src/llama-moe-stream.h"
#include "../src/llama-moe-cache.h"

#include <random>
#include <set>

static void check(const std::vector<int32_t> & ids, int k, int e, int s, int r) {
    llama_moe_cache_lru cache;
    cache.init(1, e, s);
    std::vector<int32_t> slots(e, s);
    cache.slot_map[0] = slots.data();
    std::vector<llama_moe_cache_lru::fill> fills;
    size_t hits;
    for (int i = 0; i < s; ++i) {
        int32_t id = e - 1 - i;
        GGML_ASSERT(cache.plan(0, &id, 1, 1, true, fills, hits));
    }
    llama_moe_stream_plan plan;
    GGML_ASSERT(plan.build(ids, k, e, slots.data(), s, r));
    std::set<int> loaded;
    std::vector<int> out(ids.size(), -1);
    for (auto w : plan.waves) {
        GGML_ASSERT(w.count > 0 && w.count <= r);
        std::vector<int32_t> active;
        for (int i = 0; i < w.count; ++i) {
            active.push_back(ids[plan.routes[w.first+i]]);
        }
        if (!w.held) {
            GGML_ASSERT(cache.plan(0, active.data(), active.size(), ids.size()/k, false, fills, hits));
            for (auto f : fills) {
                GGML_ASSERT(f.expert < e - s && loaded.insert(f.expert).second);
            }
        }
        for (int i = 0; i < w.count; ++i) {
            int j = plan.routes[w.first+i];
            GGML_ASSERT(out[j] == -1 && slots[ids[j]] < s);
            out[j] = cache.key_of[slots[ids[j]]];
        }
    }
    GGML_ASSERT(out == ids);
}

static void test_math(bool merged, float clamp) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    auto * backend = cpu.get();
    ggml_context_ptr ctx(ggml_init({ 65536, nullptr, true }));
    auto tensor = [&](int n, int m, int k) {
        return ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n, m, k);
    };
    auto * x = tensor(2, 3, 1);
    auto * y = tensor(2, 2, 3);
    auto * gate = tensor(2, merged ? 4 : 2, 2);
    auto * up = tensor(2, 2, 2);
    auto * down = tensor(2, 2, 2);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    float inputs[] = {1,2,-1,3,2,-2};
    ggml_backend_tensor_set(x, inputs, 0, sizeof(inputs));
    llama_moe_stream_weights weights = { gate, up, down, merged ? gate : nullptr, clamp, nullptr, {} };
    llama_moe_stream_graph measure(weights, x, y, 4);
    auto buft = ggml_backend_get_default_buffer_type(backend);
    const auto size = measure.required(backend, buft);
    GGML_ASSERT(size);
    ggml_backend_buffer_ptr temp(ggml_backend_buft_alloc_buffer(buft, size));
    std::vector<int32_t> ids = {3,1,1,4,4,3};
    int32_t slots[] = {2,2,2,2,2};
    llama_moe_stream_plan plan;
    GGML_ASSERT(plan.build(ids, 2, 5, slots, 2, 4));
    for (auto wave : plan.waves) {
        int32_t tokens[4], physical[4];
        int32_t * routes = plan.routes.data() + wave.first;
        for (int i = 0; i < wave.count; ++i) {
            const int e = ids[routes[i]];
            const int slot = i/2;
            tokens[i] = routes[i]/2;
            physical[i] = slot;
            float matrices[] = {float(e),0,0,float(e), 1,0,0,1};
            ggml_backend_tensor_set(gate, matrices, slot*gate->nb[2], gate->nb[2]);
            ggml_backend_tensor_set(up, matrices+4, slot*up->nb[2], up->nb[2]);
            ggml_backend_tensor_set(down, matrices, slot*down->nb[2], down->nb[2]);
        }
        llama_moe_stream_graph graph(weights, x, y, wave.count);
        GGML_ASSERT(graph.run(backend, temp.get(), tokens, physical, routes) == GGML_STATUS_SUCCESS);
    }
    float outputs[12];
    ggml_backend_tensor_get(y, outputs, 0, sizeof(outputs));
    for (int j = 0; j < 6; ++j) {
        for (int i = 0; i < 2; ++i) {
            float v = inputs[2*(j/2)+i], g = ids[j]*v;
            float a = g/(1 + std::exp(-g));
            if (clamp) {
                a = std::min(a, clamp);
                v = std::min(clamp, std::max(-clamp, v));
            }
            GGML_ASSERT(std::abs(outputs[2*j+i] - ids[j]*a*v) < 1e-4f);
        }
    }
}

static void test_quantized() {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    auto * backend = cpu.get();
    ggml_context_ptr ctx(ggml_init({ 65536, nullptr, true }));
    auto * c = ctx.get();
    constexpr int width = 256;
    constexpr int count = 3;
    constexpr int used = 2;
    constexpr int experts = 5;
    constexpr int capacity = 2;
    ggml_tensor * full[3];
    ggml_tensor * bank[3];
    for (int i = 0; i < 3; ++i) {
        const auto type = i == 2 ? GGML_TYPE_Q6_K : GGML_TYPE_Q4_K;
        full[i] = ggml_new_tensor_3d(c, type, width, width, experts);
        bank[i] = ggml_new_tensor_3d(c, type, width, width, capacity);
    }
    auto * x = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, count);
    auto * input = ggml_reshape_3d(c, x, width, 1, count);
    auto * ids = ggml_new_tensor_2d(c, GGML_TYPE_I32, used, count);
    auto * gate = ggml_mul_mat_id(c, full[0], input, ids);
    auto * up = ggml_mul_mat_id(c, full[1], input, ids);
    auto * reference = ggml_mul_mat_id(c, full[2], ggml_swiglu_split(c, gate, up), ids);
    auto * streamed = ggml_dup_tensor(c, reference);
    auto * gf = ggml_new_graph_custom(c, 64, false);
    ggml_build_forward_expand(gf, reference);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));

    std::mt19937 rng(31);
    std::uniform_real_distribution<float> dist(-0.1f, 0.1f);
    std::vector<float> data(ggml_nelements(full[0]));
    for (auto * w : full) {
        for (auto & a : data) {
            a = dist(rng);
        }
        GGML_ASSERT(ggml_quantize_chunk(w->type, data.data(), w->data, 0, ggml_nrows(w), width, nullptr) == ggml_nbytes(w));
    }
    const std::vector<int32_t> routes = {3,1,1,4,4,3};
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(ids, routes.data(), 0, ggml_nbytes(ids));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    llama_moe_cache_lru cache;
    cache.init(1, experts, capacity);
    int32_t map[experts] = {2,2,2,2,2};
    cache.slot_map[0] = map;
    llama_moe_stream_weights weights = { bank[0], bank[1], bank[2], nullptr, 0, nullptr, {} };
    llama_moe_stream_graph measure(weights, x, streamed, 4);
    auto buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr temp(ggml_backend_buft_alloc_buffer(buft, measure.required(backend, buft)));
    for (int pass = 0; pass < 2; ++pass) {
        llama_moe_stream_plan plan;
        GGML_ASSERT(plan.build(routes, used, experts, map, capacity, 4));
        for (auto wave : plan.waves) {
            const auto * dest = plan.routes.data() + wave.first;
            int32_t tokens[4], active[4], physical[4];
            for (int i = 0; i < wave.count; ++i) {
                tokens[i] = dest[i]/used;
                active[i] = routes[dest[i]];
            }
            std::vector<llama_moe_cache_lru::fill> fills;
            size_t hits;
            GGML_ASSERT(cache.plan(0, active, wave.count, count, wave.first + wave.count == count*used, fills, hits));
            for (auto fill : fills) {
                for (int i = 0; i < 3; ++i) {
                    const auto size = full[i]->nb[2];
                    const auto * src = (const uint8_t *) full[i]->data + fill.expert*size;
                    ggml_backend_tensor_set(bank[i], src, fill.slot*size, size);
                }
            }
            for (int i = 0; i < wave.count; ++i) {
                physical[i] = map[active[i]];
            }
            llama_moe_stream_graph graph(weights, x, streamed, wave.count);
            GGML_ASSERT(graph.run(backend, temp.get(), tokens, physical, dest) == GGML_STATUS_SUCCESS);
        }
        const float * expected = (const float *) reference->data;
        const float * actual = (const float *) streamed->data;
        for (int i = 0; i < width*count*used; ++i) {
            GGML_ASSERT(std::abs(actual[i] - expected[i]) < 1e-5f);
        }
        GGML_ASSERT(cache.clock[0] == (pass + 1)*count);
    }
}

static void test_failed_fill() {
    llama_moe_cache_lru cache;
    cache.init(2, 4, 3);
    int32_t owner[] = {3,3,3,3};
    int32_t other[] = {3,3,3,3};
    cache.slot_map[0] = owner;
    cache.slot_map[1] = other;
    int32_t ids[] = {1,2,3};
    std::vector<llama_moe_cache_lru::fill> fills;
    size_t hits;
    GGML_ASSERT(cache.plan(0, ids, 1, 1, true, fills, hits));
    GGML_ASSERT(cache.plan(0, ids, 3, 16, false, fills, hits));
    GGML_ASSERT(hits == 1 && fills.size() == 2);
    cache.discard_fills(0, fills);
    GGML_ASSERT(owner[1] < 3 && owner[2] == 3 && owner[3] == 3 && cache.n_filled == 1);
    GGML_ASSERT(cache.plan(1, ids, 1, 1, true, fills, hits));
    GGML_ASSERT(hits == 0 && other[1] != owner[1]);
    GGML_ASSERT(cache.plan(0, ids, 3, 1, true, fills, hits));
    GGML_ASSERT(hits == 1 && fills.size() == 2 && other[1] == 3);
}

int main() {
    test_failed_fill();
    test_quantized();
    test_math(false, 0);
    test_math(true, 0);
    test_math(false, 1.5f);
    llama_moe_stream_plan plan;
    int32_t slots[] = {2,2,2,2,2};
    GGML_ASSERT(plan.build({3,1,1,4,4,3}, 2, 5, slots, 2, 6));
    GGML_ASSERT(plan.routes == std::vector<int32_t>({1,2,0,5,3,4}) && plan.waves.size() == 2);
    GGML_ASSERT(!plan.build({-1}, 1, 5, slots, 2, 6));
    GGML_ASSERT(!plan.build({5}, 1, 5, slots, 2, 6));
    GGML_ASSERT(!plan.build({1}, 2, 5, slots, 2, 6));
    check({}, 1, 2, 1, 1);
    check({1,1,1,1,1,1,0,2}, 2, 3, 2, 4);
    std::mt19937 rng(42);
    for (int trial = 0; trial < 500; ++trial) {
        int e = 1 + rng()%32, k = 1 + rng()%e, s = 1 + rng()%e, t = 1 + rng()%41;
        std::vector<int32_t> ids(t*k);
        for (auto & id : ids) {
            id = rng()%e;
        }
        check(ids, k, e, s, t + rng()%31);
    }
}
