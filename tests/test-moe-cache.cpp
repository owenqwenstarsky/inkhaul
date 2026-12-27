// checks the preloaded groups, the expert matmuls and the uploads of the MoE cache on tensors in memory, see src/llama-moe-cache.h

#include "../ggml/src/ggml-backend-impl.h"
#include "../src/llama-moe-cache.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <deque>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

static int n_fail = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        n_fail++;
    }
}

static void test_can_preload() {
    const int32_t n_owners = 3;
    const int32_t n_expert = 8;
    const int32_t n_exact  = n_owners*n_expert;
    check( llama_moe_cache_can_preload(true,  false, false, false, n_exact,     n_owners, n_expert), "a slot for each expert is enough");
    check( llama_moe_cache_can_preload(true,  false, false, false, n_exact + 1, n_owners, n_expert), "more slots are fine");
    check(!llama_moe_cache_can_preload(true,  false, false, false, n_exact - 1, n_owners, n_expert), "one slot short needs the lookups");
    check(!llama_moe_cache_can_preload(false, false, false, false, n_exact,     n_owners, n_expert), "off by default");
    check(!llama_moe_cache_can_preload(true,  true,  false, false, n_exact,     n_owners, n_expert), "an RPC device keeps the lookups");
    check(!llama_moe_cache_can_preload(true,  false, true,  false, n_exact,     n_owners, n_expert), "a split expert layer keeps the lookups");
    check(!llama_moe_cache_can_preload(true,  false, false, true,  n_exact,     n_owners, n_expert), "a trace needs the lookups");
    check(!llama_moe_cache_can_preload(true,  false, false, false, 0,           0,        n_expert), "a group without experts");
    check(!llama_moe_cache_can_preload(true,  false, false, false, INT32_MAX,   1 << 20,  1 << 12),  "the slot count does not overflow");
}

static ggml_context_ptr make_ctx(bool no_alloc) {
    ggml_init_params params = { /*.mem_size =*/ 16*1024*1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ no_alloc };
    return ggml_context_ptr(ggml_init(params));
}

static void fill_random(ggml_tensor * t, std::mt19937 & rng) {
    std::vector<float> data(ggml_nelements(t));
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float & v : data) {
        v = dist(rng);
    }
    if (t->type == GGML_TYPE_F32) {
        memcpy(t->data, data.data(), ggml_nbytes(t));
    } else {
        ggml_quantize_chunk(t->type, data.data(), t->data, 0, ggml_nrows(t), t->ne[0], nullptr);
    }
}

// a staging without events, one buffer of buf_size bytes
struct sync_staging {
    std::vector<uint8_t>    mem;
    llama_moe_cache_staging staging;

    explicit sync_staging(size_t buf_size) : mem(buf_size) {
        staging.bufs = { mem.data() };
    }
};

// a group of layers with the same expert layout, preloaded and computed like the experts in the model
static void test_preloaded_group(ggml_type type, int64_t n_ff, const std::vector<int32_t> & owners) {
    const int64_t n_embd   = 32;
    const int32_t n_expert = 5;
    const int64_t n_used   = 2;
    const int64_t n_tokens = 3;
    const std::string name = std::string(ggml_type_name(type)) + ", " + std::to_string(owners.size()) + " layers";

    const std::vector<int32_t> first_slot = llama_moe_cache_preload_slots(owners, n_expert);
    check(first_slot.size() == owners.size(), name + ": a range of slots per layer");
    std::vector<int32_t> owner_ids = owners;
    std::sort(owner_ids.begin(), owner_ids.end());
    const int32_t n_owners = (int32_t) (std::unique(owner_ids.begin(), owner_ids.end()) - owner_ids.begin());
    const int32_t n_slots  = n_owners*n_expert;

    for (size_t i = 0; i < owners.size(); ++i) {
        check(first_slot[i] >= 0 && first_slot[i] % n_expert == 0 && first_slot[i] + n_expert <= n_slots, name + ": the range is in the bank");
        for (size_t j = 0; j < i; ++j) {
            check((first_slot[i] == first_slot[j]) == (owners[i] == owners[j]), name + ": the layers of one owner share the slots, others do not");
        }
    }

    std::mt19937 rng(42);
    ggml_context_ptr ctx_bank = make_ctx(true);
    ggml_tensor * bank = ggml_new_tensor_3d(ctx_bank.get(), type, n_embd, n_ff, n_slots + 1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx_bank.get(), ggml_backend_cpu_buffer_type()));
    ggml_backend_buffer_clear(buf.get(), 0xAA);

    // the experts of each owner, uploaded to its slots
    ggml_context_ptr ctx = make_ctx(false);
    std::map<int32_t, ggml_tensor *> weights;
    sync_staging st(bank->nb[2]);
    for (size_t i = 0; i < owners.size(); ++i) {
        if (weights.count(owners[i]) != 0) {
            continue;
        }
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), type, n_embd, n_ff, n_expert);
        fill_random(w, rng);
        weights[owners[i]] = w;
        for (int32_t e = 0; e < n_expert; ++e) {
            st.staging.upload(bank, (first_slot[i] + e)*bank->nb[2], bank->nb[2], 0,
                [&](uint8_t * dst) { memcpy(dst, (const uint8_t *) w->data + e*w->nb[2], w->nb[2]); });
        }
    }

    for (size_t i = 0; i < owners.size(); ++i) {
        ggml_tensor * w    = weights[owners[i]];
        ggml_tensor * view = llama_moe_cache_view(ctx_bank.get(), bank, first_slot[i], n_expert);
        check(ggml_are_same_shape(view, w) && ggml_are_same_stride(view, w), name + ": the view has the layout of the experts");
        check(memcmp(view->data, w->data, ggml_nbytes(w)) == 0, name + ": the view has the experts of the layer");

        ggml_tensor * cur = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, 1, n_tokens);
        fill_random(cur, rng);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
        for (int64_t j = 0; j < ggml_nelements(ids); ++j) {
            ((int32_t *) ids->data)[j] = (int32_t) (rng() % n_expert);
        }

        llama_moe_cache_part part;
        part.dev = 0;
        ggml_tensor * out = llama_moe_cache_mul_mat_id(ctx.get(), view, cur, ids, part);
        ggml_tensor * ref = ggml_mul_mat_id(ctx.get(), w, cur, ids);
        check(out->src[2] == ids && out->src[3] == nullptr, name + ": the ids select the experts");

        ggml_cgraph * gf = ggml_new_graph(ctx.get());
        ggml_build_forward_expand(gf, out);
        for (int j = 0; j < ggml_graph_n_nodes(gf); ++j) {
            check(ggml_graph_node(gf, j)->op != GGML_OP_GET_ROWS, name + ": no slot lookup in the graph");
        }
        ggml_build_forward_expand(gf, ref);
        check(ggml_graph_compute_with_ctx(ctx.get(), gf, 1) == GGML_STATUS_SUCCESS, name + ": the graph computes");
        check(memcmp(out->data, ref->data, ggml_nbytes(ref)) == 0, name + ": the output matches the experts in the model");
    }
}

// the logical ids of a deep bank do not change the output
static void test_logical_ids() {
    const int64_t n_embd   = 32;
    const int64_t n_ff     = 2;
    const int32_t n_slots  = 1030;
    const int32_t n_expert = 16;
    const int64_t n_used   = 4;
    const int64_t n_tokens = 40;

    std::mt19937 rng(7);
    ggml_context_ptr ctx = make_ctx(false);
    ggml_tensor * bank  = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, n_ff, n_slots + 1);
    ggml_tensor * cur   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, 1, n_tokens);
    ggml_tensor * ids   = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
    ggml_tensor * slots = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, n_tokens);
    fill_random(bank, rng);
    fill_random(cur, rng);
    for (int64_t i = 0; i < ggml_nelements(ids); ++i) {
        const int32_t e = (int32_t) (rng() % n_expert);
        ((int32_t *) ids->data)[i]   = e;
        ((int32_t *) slots->data)[i] = n_slots - 1 - 64*e;
    }

    ggml_tensor * view = llama_moe_cache_view(ctx.get(), bank, 0, n_slots);
    llama_moe_cache_part part;
    part.dev   = 0;
    part.slots = slots;
    ggml_tensor * ref = llama_moe_cache_mul_mat_id(ctx.get(), view, cur, ids, part);
    check(ref->src[2] == slots && ref->src[3] == nullptr, "no logical ids unless the part has them");
    part.ids      = ids;
    part.n_expert = n_expert;
    ggml_tensor * out = llama_moe_cache_mul_mat_id(ctx.get(), view, cur, ids, part);
    check(out->src[2] == slots && out->src[3] == ids && out->op_params[4] == n_expert, "the matmul has the logical ids");

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, ref);
    ggml_build_forward_expand(gf, out);
    check(ggml_graph_compute_with_ctx(ctx.get(), gf, 1) == GGML_STATUS_SUCCESS, "the graph with logical ids computes");
    check(memcmp(out->data, ref->data, ggml_nbytes(ref)) == 0, "the logical ids do not change the output");
}

static void test_use_async() {
    const int32_t n_used = 8;
    check(!llama_moe_cache_is_large(1*n_used, n_used), "1 token is a small ubatch");
    check(!llama_moe_cache_is_large(8*n_used, n_used), "8 tokens are a small ubatch");
    check( llama_moe_cache_is_large(9*n_used, n_used), "9 tokens are a large ubatch");

    for (const size_t n_jobs : { 0, 1, 2, 24 }) {
        const std::string name = std::to_string(n_jobs) + " reads";
        check(llama_moe_cache_use_async(true, false, n_jobs, 0) == (n_jobs > 1), name + ", small ubatch");
        check(llama_moe_cache_use_async(true, true,  n_jobs, 0),                 name + ", large ubatch");
        check(!llama_moe_cache_use_async(false, false, n_jobs, 0),               name + ", small ubatch, not ready");
        check(!llama_moe_cache_use_async(false, true,  n_jobs, 0),               name + ", large ubatch, not ready");
        check(!llama_moe_cache_use_async(true, false, n_jobs + 1, 1),            name + " and a guessed expert, small ubatch");
        check(!llama_moe_cache_use_async(true, true,  n_jobs + 1, 1),            name + " and a guessed expert, large ubatch");
    }
}

// a device that copies from the staging buffers as late as the events allow, so that a buffer that is reused too early gives wrong data
struct late_device {
    struct copy {
        ggml_tensor * dst;
        const void *  src;
        size_t        offs;
        size_t        size;
    };

    std::mutex       mtx;
    std::deque<copy> queue;
    size_t           n_queued = 0;
    size_t           n_done   = 0;

    ggml_backend_device dev     = {};
    ggml_backend        backend = {};
    std::vector<ggml_backend_event> events;
    std::vector<size_t>             event_pos; // n_queued when the event was recorded

    explicit late_device(size_t n_events) : events(n_events), event_pos(n_events, 0) {
        dev.context = this;
        dev.iface.event_synchronize = [](ggml_backend_dev_t dev, ggml_backend_event_t event) {
            late_device & d = *(late_device *) dev->context;
            std::lock_guard<std::mutex> lock(d.mtx);
            d.run(*(size_t *) event->context);
        };
        backend.device  = &dev;
        backend.context = this;
        backend.iface.set_tensor_async = [](ggml_backend_t backend, ggml_tensor * t, const void * data, size_t offs, size_t size) {
            late_device & d = *(late_device *) backend->context;
            std::lock_guard<std::mutex> lock(d.mtx);
            d.queue.push_back({ t, data, offs, size });
            d.n_queued++;
        };
        backend.iface.event_record = [](ggml_backend_t backend, ggml_backend_event_t event) {
            late_device & d = *(late_device *) backend->context;
            std::lock_guard<std::mutex> lock(d.mtx);
            *(size_t *) event->context = d.n_queued;
        };
        for (size_t i = 0; i < n_events; ++i) {
            events[i].device  = &dev;
            events[i].context = &event_pos[i];
        }
    }

    void run(size_t pos) {
        while (n_done < pos) {
            const copy c = queue.front();
            queue.pop_front();
            memcpy((uint8_t *) c.dst->data + c.offs, c.src, c.size);
            n_done++;
        }
    }

    size_t n_pending() {
        std::lock_guard<std::mutex> lock(mtx);
        return queue.size();
    }
};

struct upload_fixture {
    static constexpr int64_t slot_size = 256;

    const int n_threads;
    const int n_jobs;

    ggml_context_ptr        ctx = make_ctx(true);
    ggml_tensor *           bank;
    ggml_backend_buffer_ptr buf;
    std::vector<uint8_t>    file;
    std::vector<uint8_t>    mem;
    late_device             dev;
    llama_moe_cache_staging staging;

    upload_fixture(int n_threads, int n_jobs) : n_threads(n_threads), n_jobs(n_jobs), dev(2*n_threads) {
        bank = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, slot_size, n_jobs + 1);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        std::mt19937 rng(99);
        file.resize(ggml_nbytes(bank));
        for (uint8_t & v : file) {
            v = (uint8_t) rng();
        }
        mem.resize(2*n_threads*slot_size);
        staging.n_bufs_per_thread = 2;
        for (int i = 0; i < 2*n_threads; ++i) {
            staging.bufs.push_back(mem.data() + i*slot_size);
            staging.events.push_back(&dev.events[i]);
        }
        staging.inflight.assign(2*n_threads, 0);
        staging.parity.assign(n_threads, 0);
        clear();
    }

    void clear() {
        ggml_backend_buffer_clear(buf.get(), 0);
    }

    // job j goes to the slots from the last one down, fail: the read throws
    void run_job(int j, int thread, bool async, bool fail = false) {
        auto read = [&](uint8_t * dst) {
            if (fail) {
                memset(dst, 0xEE, slot_size);
                throw std::runtime_error("read failed");
            }
            memcpy(dst, file.data() + j*slot_size, slot_size);
        };
        const size_t offs = (n_jobs - 1 - j)*slot_size;
        if (async) {
            staging.upload_async(&dev.backend, bank, offs, slot_size, thread, read);
        } else {
            staging.upload(bank, offs, slot_size, thread, read);
        }
    }

    std::vector<uint8_t> data() const {
        const uint8_t * p = (const uint8_t *) bank->data;
        return std::vector<uint8_t>(p, p + ggml_nbytes(bank));
    }

    bool idle() {
        return dev.n_pending() == 0 && std::all_of(staging.inflight.begin(), staging.inflight.end(), [](uint8_t v) { return v == 0; });
    }
};

static void test_uploads(int n_threads, int n_jobs) {
    const std::string name = std::to_string(n_jobs) + " uploads, " + std::to_string(n_threads) + " threads";
    upload_fixture f(n_threads, n_jobs);

    for (int j = 0; j < n_jobs; ++j) {
        f.run_job(j, j % n_threads, false);
    }
    const std::vector<uint8_t> ref = f.data();

    // twice, so that the second round starts with used buffers
    for (int round = 0; round < 2; ++round) {
        f.clear();
        {
            llama_moe_cache_staging::drain_guard drain { &f.staging };
            for (int j = 0; j < n_jobs; ++j) {
                f.run_job(j, j % n_threads, true);
            }
            check(n_jobs < 2 || f.dev.n_pending() >= 2, name + ": the uploads overlap with the reads");
        }
        check(f.idle(), name + ": nothing is in flight at the end");
        check(f.data() == ref, name + ": the bank matches the serial uploads");
    }

    f.clear();
    {
        llama_moe_cache_staging::drain_guard drain { &f.staging };
        std::atomic<int> next = 0;
        std::vector<std::thread> threads;
        for (int t = 0; t < n_threads; ++t) {
            threads.emplace_back([&, t]() {
                for (int j = next++; j < n_jobs; j = next++) {
                    f.run_job(j, t, true);
                }
            });
        }
        for (std::thread & t : threads) {
            t.join();
        }
    }
    check(f.idle() && f.data() == ref, name + ": the bank matches the serial uploads with concurrent threads");
}

// a read that throws leaves no upload in flight, and the buffers can be used again
static void test_upload_failure() {
    const int n_jobs = 7;
    upload_fixture f(1, n_jobs);
    for (int j = 0; j < n_jobs; ++j) {
        f.run_job(j, 0, false);
    }
    const std::vector<uint8_t> ref = f.data();

    for (int j_fail = 0; j_fail < n_jobs; ++j_fail) {
        const std::string name = "read " + std::to_string(j_fail) + " fails";
        f.clear();
        bool thrown = false;
        try {
            llama_moe_cache_staging::drain_guard drain { &f.staging };
            for (int j = 0; j < n_jobs; ++j) {
                f.run_job(j, 0, true, j == j_fail);
            }
        } catch (const std::runtime_error &) {
            thrown = true;
        }
        check(thrown, name + ": the error is passed on");
        check(f.idle(), name + ": nothing is in flight after the error");

        // the jobs before the failed one are complete, the others have not touched the bank
        const std::vector<uint8_t> data = f.data();
        const size_t offs_done = (n_jobs - j_fail)*upload_fixture::slot_size;
        check(std::equal(data.begin() + offs_done, data.end(), ref.begin() + offs_done), name + ": the earlier uploads are complete");
        check(std::all_of(data.begin(), data.begin() + offs_done, [](uint8_t v) { return v == 0; }), name + ": the bank has nothing of the failed read");

        {
            llama_moe_cache_staging::drain_guard drain { &f.staging };
            for (int j = 0; j < n_jobs; ++j) {
                f.run_job(j, 0, true);
            }
        }
        check(f.idle() && f.data() == ref, name + ": the next uploads work");
    }
}

int main() {
    test_can_preload();

    // two layouts, a single layer, layers with their own experts, and loop passes that share the experts of their layer
    test_preloaded_group(GGML_TYPE_F32,  3, { 0 });
    test_preloaded_group(GGML_TYPE_F32,  3, { 0, 2, 5 });
    test_preloaded_group(GGML_TYPE_Q8_0, 4, { 1, 3, 1, 4, 3, 4 });

    test_logical_ids();

    test_use_async();
    for (const int n_threads : { 1, 3 }) {
        for (const int n_jobs : { 0, 1, 2, 24 }) {
            test_uploads(n_threads, n_jobs);
        }
    }
    test_upload_failure();

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
