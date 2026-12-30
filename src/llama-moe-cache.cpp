#include "llama-moe-cache.h"
#include "llama-moe-stream.h"

#include "llama-expert-share.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-rpc.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

namespace {

// persistent threads for the disk reads of the cache misses, so that the SSD sees several reads at once
// run(n_jobs, fn) calls fn(job, thread) for each job, on the calling thread (0) and the pool threads (1..n_threads - 1)
// a background batch runs on the idle pool threads, a run() takes the threads when they finish their current job
class moe_cache_io_pool {
public:
    explicit moe_cache_io_pool(int n_threads) {
        for (int i = 1; i < n_threads; ++i) {
            threads.emplace_back([this, i] { worker(i); });
        }
    }

    ~moe_cache_io_pool() {
        cancel_background();
        wait_background();
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv_start.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    int n_threads() const { return (int) threads.size() + 1; }

    // rethrows the first exception of a job, the jobs not started yet are skipped
    void run(size_t n_jobs, const std::function<void(size_t, int)> & fn) {
        if (threads.empty() || n_jobs <= 1) {
            for (size_t j = 0; j < n_jobs; ++j) {
                fn(j, 0);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            job_fn       = &fn;
            this->n_jobs = n_jobs;
            next         = 0;
            error        = nullptr;
            n_busy       = (int) threads.size();
            gen++;
        }
        cv_start.notify_all();
        work(0);
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv_done.wait(lock, [&] { return n_busy == 0; });
            job_fn = nullptr;
            err    = error;
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

    // one pool thread calls prep(), which returns the number of jobs, then the idle pool threads call fn(job) for each job
    // an exception stops the batch; the caller waits for the previous batch before it changes what prep and fn read
    void start_background(std::function<size_t()> prep, std::function<void(size_t)> fn) {
        wait_background();
        if (threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            bg.prep    = std::move(prep);
            bg.fn      = std::move(fn);
            bg.n_jobs  = 0;
            bg.next    = 0;
            bg.pending = true;
            bg.ready.store(false, std::memory_order_relaxed);
            bg.cancel.store(false, std::memory_order_relaxed);
        }
        cv_start.notify_one();
    }

    // no new background job starts after this
    void cancel_background() {
        bg.cancel.store(true, std::memory_order_relaxed);
    }

    // waits for the background jobs in progress, a batch whose prep() has not started is dropped
    void wait_background() {
        std::unique_lock<std::mutex> lock(mtx);
        bg.pending = false;
        cv_bg_done.wait(lock, [&] { return bg.n_busy == 0; });
        bg.n_jobs = 0;
    }

    // prep() of the last batch has returned, what it wrote is visible
    bool background_ready() const {
        return bg.ready.load(std::memory_order_acquire);
    }

private:
    void work(int id) {
        for (size_t j = next.fetch_add(1); j < n_jobs; j = next.fetch_add(1)) {
            try {
                (*job_fn)(j, id);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mtx);
                if (!error) {
                    error = std::current_exception();
                }
                next = n_jobs;
            }
        }
    }

    void work_background() {
        while (!bg.cancel.load(std::memory_order_relaxed)) {
            const size_t j = bg.next.fetch_add(1);
            if (j >= bg.n_jobs) {
                break;
            }
            try {
                bg.fn(j);
            } catch (...) {
                bg.cancel.store(true, std::memory_order_relaxed);
            }
        }
    }

    // called with mtx held
    bool background_has_work() const {
        return bg.pending || (!bg.cancel.load(std::memory_order_relaxed) && bg.next < bg.n_jobs);
    }

    void worker(int id) {
        uint64_t seen = 0;
        std::unique_lock<std::mutex> lock(mtx);
        while (true) {
            cv_start.wait(lock, [&] { return stop || gen != seen || background_has_work(); });
            if (stop) {
                return;
            }
            if (gen != seen) {
                seen = gen;
                lock.unlock();
                work(id);
                lock.lock();
                if (--n_busy == 0) {
                    cv_done.notify_one();
                }
                continue;
            }
            bg.n_busy++;
            if (bg.pending) {
                bg.pending = false;
                lock.unlock();
                size_t n = 0;
                if (!bg.cancel.load(std::memory_order_relaxed)) {
                    try {
                        n = bg.prep();
                    } catch (...) {
                        n = 0;
                    }
                }
                lock.lock();
                bg.n_jobs = n;
                if (n > 0) {
                    bg.ready.store(true, std::memory_order_release);
                }
                if (n > 1) {
                    cv_start.notify_all();
                }
            }
            lock.unlock();
            work_background();
            lock.lock();
            if (--bg.n_busy == 0) {
                cv_bg_done.notify_all();
            }
        }
    }

    std::vector<std::thread> threads;
    std::mutex               mtx;
    std::condition_variable  cv_start;
    std::condition_variable  cv_done;
    std::condition_variable  cv_bg_done;

    // the current run, set under mtx before the threads start
    const std::function<void(size_t, int)> * job_fn = nullptr;
    size_t              n_jobs = 0;
    std::atomic<size_t> next   = 0;
    std::exception_ptr  error;
    uint64_t            gen    = 0;
    int                 n_busy = 0;
    bool                stop   = false;

    // the background batch, set under mtx
    struct {
        std::function<size_t()>     prep;
        std::function<void(size_t)> fn;
        size_t              n_jobs  = 0;
        std::atomic<size_t> next    = 0;
        bool                pending = false; // prep() not started yet
        int                 n_busy  = 0;
        std::atomic<bool>   ready   = false;
        std::atomic<bool>   cancel  = false;
    } bg;
};

// int8 copy of the router of a layer, to guess on the CPU which experts the layer selects before its router runs
// the guess comes from the hidden state of an earlier layer, so an affine fit per expert (l = gamma*l_raw + b) corrects the drift
// of its logits; fit() compares the last guess with the logits of the true input of the router
struct moe_cache_router_q8 {
    int64_t n_embd   = 0;
    int32_t n_expert = 0;
    std::vector<int8_t> w;     // [n_expert, n_embd]
    std::vector<float>  scale; // [n_expert]
    std::vector<float>  norm;  // [n_embd, hc] gamma of the hyper-connection norm in front of the router, empty if none

    float              gamma = 0.5f;
    std::vector<float> bias;  // [n_expert], empty before the first fit
    std::vector<float> guess; // [n_expert] raw logits of the last guess, empty if there is none to fit

    void init(const std::vector<float> & w_f32, int64_t ne0, int32_t ne1) {
        n_embd   = ne0;
        n_expert = ne1;
        w.resize((size_t) n_expert*n_embd);
        scale.resize(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            const float * row = w_f32.data() + (size_t) e*n_embd;
            scale[e] = quantize(row, w.data() + (size_t) e*n_embd, n_embd);
        }
    }

    bool fitted() const { return !bias.empty(); }

    // logits[e] = scale[e]*x_scale*dot(w[e], x_q8)
    void score(const float * x, std::vector<int8_t> & x_q8, float * logits) const {
        x_q8.resize(n_embd);
        const float x_scale = quantize(x, x_q8.data(), n_embd);
        for (int32_t e = 0; e < n_expert; ++e) {
            const int8_t * we = w.data() + (size_t) e*n_embd;
            int32_t acc = 0;
            for (int64_t j = 0; j < n_embd; ++j) {
                acc += (int32_t) we[j]*(int32_t) x_q8[j];
            }
            logits[e] = (float) acc*scale[e]*x_scale;
        }
    }

    // gamma is the slope of the true logits over the guessed ones, both gamma and the bias are moving averages
    void fit(const float * x_true, std::vector<int8_t> & x_q8, std::vector<float> & logits) {
        if ((int32_t) guess.size() != n_expert) {
            return;
        }
        logits.resize(n_expert);
        score(x_true, x_q8, logits.data());

        double mean_g = 0.0;
        double mean_t = 0.0;
        for (int32_t e = 0; e < n_expert; ++e) {
            mean_g += guess[e];
            mean_t += logits[e];
        }
        mean_g /= n_expert;
        mean_t /= n_expert;
        double cov = 0.0;
        double var = 0.0;
        for (int32_t e = 0; e < n_expert; ++e) {
            cov += (guess[e] - mean_g)*(logits[e] - mean_t);
            var += (guess[e] - mean_g)*(guess[e] - mean_g);
        }

        const float alpha = 0.12f;
        const float slope = var > 1e-6 ? std::clamp((float) (cov/var), 0.1f, 1.5f) : 0.5f;
        const bool  first = !fitted();
        gamma = first ? slope : (1.0f - alpha)*gamma + alpha*slope;
        bias.resize(n_expert);
        for (int32_t e = 0; e < n_expert; ++e) {
            const float b = logits[e] - gamma*guess[e];
            bias[e] = first ? b : (1.0f - alpha)*bias[e] + alpha*b;
        }
        guess.clear();
    }

    // symmetric int8 with one scale, returns the scale
    static float quantize(const float * x, int8_t * q, int64_t n) {
        float amax = 0.0f;
        for (int64_t j = 0; j < n; ++j) {
            amax = std::max(amax, std::fabs(x[j]));
        }
        const float d  = amax/127.0f;
        const float id = d > 0.0f ? 1.0f/d : 0.0f;
        for (int64_t j = 0; j < n; ++j) {
            q[j] = (int8_t) std::clamp((int) std::lround(x[j]*id), -127, 127);
        }
        return d;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

}

struct llama_moe_cache::impl {
    struct stats {
        size_t  hits    = 0;
        size_t  misses  = 0;
        size_t  bytes   = 0;
        size_t  bytes_server = 0; // read by RPC servers from their copies of the model files
        size_t  bytes_pf = 0;     // of the local reads, done ahead by the prefetch
        size_t  bytes_store = 0;  // of the local reads, copied from the RAM store (--longhaul-ram)
        int64_t read_us = 0;      // of the local reads
        size_t  n_used  = 0;      // selected experts (with repeats) that the device computed
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    // with the expert split it caches the experts it owns of every MoE layer
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        std::string name; // of the device, the stats at exit come after the backends are freed
        bool is_rpc = false;
        bool gate_safe = false; // the copy of a slot map uses plain memory copies only, so it can run while the split waits (see can_gate)
        bool from_store = false; // the misses are copied from the RAM store (--longhaul-ram), not read from the model files
        size_t host_bytes = 0; // experts on disk of the layers it caches (the owned ones with the expert split)
        double split = 0.0;    // share of the budget
        bool   named = false;  // its budget is set by the per-device sizes
        double share = 0.0;    // expert split: target share of the selected experts, normalized
        int32_t n_owned = 0;   // experts it owns per layer, all of them without the expert split
        int32_t n_ubatch_reserved = 0; // tokens per ubatch that every group can hold before the rest is shared
        stats st;
        size_t moved_in  = 0; // expert split: experts moved to this device by the rebalance
        size_t moved_out = 0;

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;

        // an RPC server with copies of the model files reads the missing experts itself
        std::vector<int32_t> server_files; // [model file] id of the server's copy, -1 if not needed, empty if the server does not read
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;      // with the loop passes that share the experts of another layer
        int32_t n_owners = 0;             // layers with their own experts
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        llama_moe_cache_lru lru;
    };

    // the cache of a layer on one device
    struct part {
        int32_t ig = -1;
        ggml_tensor * slot_map = nullptr; // I32 [1, n_expert] in host memory
        std::vector<int32_t> masked;      // expert split: the slot map as copied, -1 for the experts of the other devices
    };

    struct layer {
        impl * stream_cache = nullptr;
        int32_t stream_layer = -1;
        llama_moe_stream_weights weights = {};
        int32_t owner = -1; // layer that owns the experts, its LRU keys and slot map data are used (a loop pass reuses the experts of an earlier layer)
        std::vector<part> parts;            // empty if the layer is not cached, one per device with the expert split (the home device last)
        std::vector<ggml_tensor *> experts; // expert tensors on disk, in the order of the banks
        int32_t next_part = 0;              // the part whose slot map is copied next, see copy()
    };

    // reads go through host buffers, the device banks are not host memory
    // each I/O thread has its own staging buffer of this size, or of the largest expert if larger
    static constexpr size_t staging_size = 8ull*1024*1024;
    static constexpr int    n_io_threads_default = 4;

    // a read of consecutive experts of one tensor into consecutive slots
    struct read_job {
        const ggml_tensor * w;
        ggml_tensor *       bank;
        size_t              offs_src;
        size_t              offs_dst;
        size_t              size;
        int32_t             item = -1; // prefetch item of a guessed expert, see read_into_bank()
    };

    // LLAMA_LONGHAUL_PREFETCH: while the device computes, guess the experts of the next layer and read the ones that the cache
    // does not hold into host memory, see start_prefetch(); a wrong guess costs a read, the cache does not change
    static constexpr int pf_max_experts  = 8; // the most experts read ahead
    static constexpr int pf_auto_experts = 3; // the most experts read ahead by default

    // an item is one expert tensor of a guessed expert, the background reads it unless copy() takes it first
    enum pf_item_state : uint8_t {
        PF_FREE,
        PF_READING, // by the background
        PF_DONE,    // by the background
        PF_TAKEN,   // by copy()
    };

    struct pf_job {
        const ggml_tensor * w;
        size_t              offs_src;
        size_t              size;
        size_t              offs_mem;
        int32_t             item;
    };

    struct prefetch {
        int   max_experts = -1;  // -1: pf_auto_experts or fewer, 0: off
        float margin      = 0.0f;
        bool  margin_set  = false;

        std::vector<moe_cache_router_q8> routers; // [n_layer], made on first use

        std::vector<uint8_t> mem; // [max_experts][stride], the tensors of an expert in the order of layer::experts
        size_t  stride    = 0;
        int32_t n_tensors = 0;    // the most expert tensors of a layer
        std::unique_ptr<std::atomic<uint8_t>[]> state; // [pf_max_experts][n_tensors] pf_item_state

        // set by start_prefetch(), then read by the background
        int32_t layer = -1;          // the layer of the guess, -1 if none
        std::vector<float>   res;    // [n_embd, hc, n_tokens] input of the guess
        std::vector<float>   cur;    // [n_embd] true input of the router of the layer to fit
        std::vector<uint8_t> cached; // [n_expert] of the next layer

        // set by the background, read by copy() once background_ready()
        int32_t n = 0;
        int32_t expert[pf_max_experts];
        std::vector<size_t> offs; // [n_tensors] in an expert of mem
        std::vector<pf_job> jobs;

        // scratch of the background
        std::vector<float>   vec;
        std::vector<float>   logits;
        std::vector<int8_t>  x_q8;
        std::vector<std::pair<float, int32_t>> scores;
    };

    const llama_model & model;
    int32_t n_expert_used;

    ggml_backend_buffer_ptr stream_buffer;
    ggml_abort_callback stream_abort = nullptr;
    void * stream_abort_data = nullptr;
    size_t stream_bytes = 0;
    int64_t stream_compute_us = 0;
    size_t streamed_layers = 0;
    size_t streamed_waves = 0;
    size_t streamed_routes = 0;
    size_t streamed_experts = 0;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> bindings; // experts on disk -> cached experts per device
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, int32_t>> layer_of; // slot map -> layer, part

    // the expert split: the backend of the layers, which looks up the slots of all devices, and the device of each expert
    bool split_expert = false;
    ggml_backend_t home = nullptr;
    std::vector<std::vector<int32_t>> owner_dev; // [n_layer][n_expert] for the layers with their own experts

    // expert split: the rebalance of owner_dev toward the target shares, see begin_graph()
    static constexpr int64_t rebalance_halve = 4096; // selections of a layer after which its counts are halved, so that old routing fades
    static constexpr double  rebalance_tol   = 0.02; // no move while every device is within 2 points of its target
    static constexpr int     rebalance_moves = 2;    // the most moves per layer per check
    bool    rebalance = false;
    int64_t rebalance_interval = 512; // selections of a layer between two checks
    std::vector<std::vector<uint32_t>> sel_count; // [n_layer][n_expert] selections of each expert of the layers with their own experts
    std::vector<int64_t> sel_since_halve;         // [n_layer]
    std::vector<int64_t> sel_since_check;         // [n_layer]

    std::vector<int32_t> ids;     // the selected experts of the current layer, read by the copy of its first part
    int64_t ids_n_tokens = 0;
    std::vector<int32_t> ids_dev; // the ones of one device
    std::vector<llama_moe_cache_lru::fill> fills;
    std::vector<read_job> jobs;
    std::vector<read_job> jobs_pf; // of the guessed experts
    std::vector<uint8_t *> staging; // [n_io_threads * staging_slots_per_thread]
    size_t staging_thread_size = 0;
    int    staging_slots_per_thread = 1;
    ggml_backend_buffer_ptr staging_buf; // pinned memory of the device if it has a host buffer type (CUDA)
    std::vector<uint8_t> staging_mem;   // else plain memory (Metal)
    bool async_upload_enabled = false;
    int  async_upload_dev     = -1;
    std::vector<ggml_backend_event_t> staging_events;   // [staging.size()] when async_upload_enabled
    std::vector<uint8_t>              staging_inflight; // [staging.size()]
    std::vector<uint8_t>              staging_parity;   // [n_io_threads]
    std::unique_ptr<moe_cache_io_pool> io_pool;
    std::mutex set_mtx; // the uploads to the banks, the backends do not promise concurrent set_tensor
    prefetch pf;

    // the RAM store (--longhaul-ram): the copies of all experts in host memory
    const llama_moe_store * store = nullptr;

    decltype(ggml_backend_rpc_dev_set_tensors_from_file) * rpc_set_from_file = nullptr;
    std::vector<ggml_backend_rpc_file_read> server_reads;

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // the index of a device in the devices of the model, -1 if not used by the model
    int model_index(const device & d) const {
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
        return it == model.devices.end() ? -1 : (int) (it - model.devices.begin());
    }

    // the expert split: the shares of the devices, the owned experts and the home backend
    void init_split_expert(const std::vector<ggml_backend_t> & backends) {
        const int64_t n_expert = model.hparams.n_expert;
        ggml_backend_dev_t dev_home = model.dev_layer(0);
        for (ggml_backend_t b : backends) {
            if (ggml_backend_get_device(b) == dev_home) {
                home = b;
            }
        }
        if (home == nullptr) {
            throw std::runtime_error(format("LongHaul: no backend for the device of the layers %s", ggml_backend_dev_name(dev_home)));
        }

        // no tensor split: every device gets the same share
        const float * ts = model.tensor_split();
        const bool all_zero = ts == nullptr || std::all_of(ts, ts + model.n_devices(), [](float x) { return x == 0.0f; });
        for (size_t i = 0; i < model.n_devices(); ++i) {
            const float share = all_zero ? 1.0f : ts[i];
            if (share < 0.0f) {
                throw std::runtime_error("LongHaul: the expert shares must be >= 0");
            }
            ggml_backend_dev_t dev = model.devices[i].dev;
            const bool cached = std::any_of(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == dev; });
            if (share > 0.0f && !cached) {
                throw std::runtime_error(format("LongHaul: %s has an expert share but is not a GPU", ggml_backend_dev_name(dev)));
            }
        }
        std::vector<double> shares;
        for (device & d : devices) {
            const int idx = model_index(d);
            shares.push_back(idx < 0 ? 0.0 : all_zero ? 1.0 : (double) ts[idx]);
        }
        const double sum = std::accumulate(shares.begin(), shares.end(), 0.0);
        if (!(sum > 0.0)) {
            throw std::runtime_error("LongHaul: no device has an expert share");
        }
        const std::vector<int32_t> counts = llama_expert_share_counts((int32_t) n_expert, shares);
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            d.share   = shares[id]/sum;
            d.n_owned = counts[id];
            if (d.n_owned == 0) {
                continue;
            }
            // the experts that a device does not compute have a slot of -1, which the expert matmuls must skip
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
            const char * reg_name = reg != nullptr ? ggml_backend_reg_name(reg) : "";
            if (strcmp(reg_name, "MTL") != 0 && strcmp(reg_name, "RPC") != 0) {
                throw std::runtime_error(format("LongHaul: the expert split supports Metal and RPC devices, not %s", ggml_backend_dev_name(ggml_backend_get_device(d.backend))));
            }
        }
        const std::vector<int32_t> owners = llama_expert_share_owners((int32_t) n_expert, shares);
        owner_dev.assign(model.layers.size(), {});
        for (size_t il = 0; il < model.layers.size(); ++il) {
            owner_dev[il] = owners;
        }

        // LLAMA_EXPERT_SHARE_REBALANCE=0 keeps the initial owners, LLAMA_EXPERT_SHARE_REBALANCE_INTERVAL sets the selections between checks (for tests)
        const char * env = getenv("LLAMA_EXPERT_SHARE_REBALANCE");
        rebalance = env == nullptr || atoi(env) != 0;
        if (const char * env_interval = getenv("LLAMA_EXPERT_SHARE_REBALANCE_INTERVAL")) {
            rebalance_interval = std::max(1, atoi(env_interval));
        }
        sel_count.assign(model.layers.size(), std::vector<uint32_t>(n_expert, 0));
        sel_since_halve.assign(model.layers.size(), 0);
        sel_since_check.assign(model.layers.size(), 0);
    }

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts,
            size_t size, const std::vector<size_t> & sizes) :
            model(model), n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                d.name    = ggml_backend_dev_name(dev);
                d.is_rpc  = reg != nullptr && strcmp(ggml_backend_reg_name(reg), "RPC") == 0;
                d.n_owned = (int32_t) model.hparams.n_expert;
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("LongHaul requires a GPU backend (CUDA, Metal or RPC) for the expert cache");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("LongHaul requires a MoE model");
        }

        split_expert = model.split_mode() == LLAMA_SPLIT_MODE_EXPERT;
        if (split_expert) {
            init_split_expert(backends);
        }

        // the devices whose misses come from the RAM store are set after open_server_files()
        store = model.longhaul_store();
        if (store != nullptr && split_expert) {
            throw std::runtime_error("LongHaul: the RAM store (--longhaul-ram) does not support the expert split");
        }

        // cache the layers whose experts are on disk, on the device the layer is assigned to
        // with the expert split, on every device that owns experts, the device of the layers last
        std::vector<int32_t> part_devs;
        if (split_expert) {
            for (int pass = 0; pass < 2; ++pass) {
                for (size_t id = 0; id < devices.size(); ++id) {
                    if (devices[id].n_owned > 0 && (devices[id].backend == home) == (pass == 1)) {
                        part_devs.push_back((int32_t) id);
                    }
                }
            }
        }
        std::unordered_map<const ggml_tensor *, int32_t> owner_of;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            const size_t n_disk = std::count_if(experts.begin(), experts.end(), [&](const ggml_tensor * t) { return model.is_longhaul(t); });
            if (n_disk == 0) {
                continue;
            }
            if (n_disk != experts.size()) {
                throw std::runtime_error(format("LongHaul: layer %zu has experts both on disk and in memory", il));
            }
            std::vector<int32_t> ids_layer = part_devs;
            if (split_expert) {
                // the slots of all devices are looked up on the home backend
                if (model.dev_layer(il) != ggml_backend_get_device(home)) {
                    throw std::runtime_error(format("LongHaul: layer %zu is not on the device of the other layers", il));
                }
            } else {
                const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
                if (it_dev == devices.end()) {
                    throw std::runtime_error(format("LongHaul: layer %zu is not on the GPU, offload all layers", il));
                }
                ids_layer = { (int32_t) (it_dev - devices.begin()) };
            }

            // loop passes share the expert tensors of an earlier layer, they share its slots too
            int32_t owner = (int32_t) il;
            if (const auto it_own = owner_of.find(experts[0]); it_own != owner_of.end()) {
                owner = it_own->second;
                GGML_ASSERT(layers[owner].experts == experts);
                // the slots of the owner are in the banks of its device
                if (model.dev_layer(owner) != model.dev_layer(il)) {
                    throw std::runtime_error(format("LongHaul: layer %zu uses the experts of layer %d but is on device %s instead of %s",
                        il, owner, ggml_backend_dev_name(model.dev_layer(il)), ggml_backend_dev_name(model.dev_layer(owner))));
                }
            } else {
                for (const ggml_tensor * t : experts) {
                    owner_of[t] = owner;
                }
            }
            layers[il].owner   = owner;
            layers[il].experts = experts;
            for (const ggml_tensor * t : experts) {
                if (store != nullptr && store->get(t) == nullptr) {
                    throw std::runtime_error(format("LongHaul: %s is not in the RAM store", t->name));
                }
            }

            for (const int32_t id : ids_layer) {
                auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
                if (it == groups.end()) {
                    groups.emplace_back();
                    it = groups.end() - 1;
                    it->id  = id;
                    it->ref = experts;
                }
                it->layers.push_back(il);
                layers[il].parts.push_back({ (int32_t) (it - groups.begin()), nullptr, {} });
                if (owner == (int32_t) il) {
                    it->n_owners++;
                    for (const ggml_tensor * t : experts) {
                        GGML_ASSERT(t->ne[2] == model.hparams.n_expert);
                        it->host_bytes         += t->nb[2]*devices[id].n_owned;
                        devices[id].host_bytes += t->nb[2]*devices[id].n_owned;
                    }
                }
            }
        }
        if (groups.empty()) {
            throw std::runtime_error("LongHaul: the model has no experts on disk");
        }

        // one extra slot at the end, some kernels read past the last expert
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(t->nb[2]*(n_slots + 1), alignment);
            }
            return res;
        };

        // a device with a size of its own gets that size, the budget is split among the others like the layers, by the tensor split
        // or by default by free memory, with the expert split by the expert shares
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        std::vector<size_t> dev_sizes(devices.size(), 0);
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            const int idx = model_index(d);
            GGML_ASSERT(idx >= 0);
            if ((size_t) idx < sizes.size() && sizes[idx] > 0) {
                d.named = true;
                dev_sizes[&d - devices.data()] = sizes[idx];
                continue;
            }
            if (split_expert) {
                d.split = d.share;
            } else if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(ggml_backend_get_device(d.backend), &free, &total);
                d.split = (double) free;
            } else {
                d.split = (double) tensor_split[idx];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 && !d.named ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            if (!devices[id].named && devices[id].host_bytes > 0) {
                dev_sizes[id] = (size_t) ((double) size*devices[id].split/split_sum);
            }
        }

        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;

        // within a device, every group first gets the slots of the same ubatch: the slots are reused layer by layer, so the
        // need of a group does not depend on its layer count, and it stops at the experts of one layer (see max_ubatch).
        // The largest ubatch that fits in half of the budget is reserved, the rest is split by the size of the experts, so
        // each group caches the same fraction of its experts on top. With one group the whole budget goes to it either way.
        auto max_slots = [&](const group & g) {
            return g.n_owners*devices[g.id].n_owned;
        };
        auto reserved_slots = [&](const group & g, int32_t n_ubatch) {
            return (int32_t) std::min<int64_t>((int64_t) n_ubatch*n_expert_used, devices[g.id].n_owned);
        };
        auto reserve = [&](int32_t id, int32_t n_ubatch) {
            size_t res = 0;
            for (const group & g : groups) {
                if (g.id == id) {
                    res += alloc_size(g, reserved_slots(g, n_ubatch));
                }
            }
            return res;
        };
        size_t min_size = 0; // smallest budget that gives every group n_expert_used slots
        bool too_small = false;
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            const size_t dev_size = dev_sizes[id];

            const size_t reserve_min = reserve(id, 1);
            if (d.named) {
                if (reserve_min > dev_size) {
                    throw std::runtime_error(format("the LongHaul cache of %.0f MiB of %s is too small to hold the experts of one token, use at least %.0f MiB",
                        dev_size/1024.0/1024.0, ggml_backend_dev_name(ggml_backend_get_device(d.backend)), std::ceil(reserve_min/1024.0/1024.0)));
                }
            } else {
                const double dev_share = d.split/split_sum;
                min_size  = std::max(min_size, (size_t) std::ceil(reserve_min/dev_share));
                too_small = too_small || reserve_min > dev_size;
            }

            // the reserve stops growing once every group holds the experts of one layer
            const int32_t n_max = std::max(1, (d.n_owned + n_expert_used - 1)/n_expert_used);
            d.n_ubatch_reserved = 1;
            while (d.n_ubatch_reserved < n_max && reserve(id, d.n_ubatch_reserved + 1) <= dev_size/2) {
                d.n_ubatch_reserved++;
            }

            const size_t rest = dev_size - std::min(dev_size, reserve(id, d.n_ubatch_reserved));
            for (group & g : groups) {
                if (g.id != (int32_t) id) {
                    continue;
                }
                g.n_slots = reserved_slots(g, d.n_ubatch_reserved);
                const size_t budget = alloc_size(g, g.n_slots) + (size_t) ((double) rest*g.host_bytes/d.host_bytes);
                while (g.n_slots < max_slots(g) && alloc_size(g, g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
        }
        if (too_small) {
            throw std::runtime_error(format("the LongHaul cache of %.0f MiB is too small to hold the experts of one token, use at least %.0f MiB",
                size/1024.0/1024.0, std::ceil(min_size/1024.0/1024.0)));
        }
        for (group & g : groups) {
            g.lru.init(model.layers.size(), g.ref[0]->ne[2], std::max(g.n_slots, 1));
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size());
            n_tensors_host  += g.layers.size();
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host = init_ctx(n_tensors_host);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        size_t max_expert_size = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[2]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
                max_expert_size = std::max(max_expert_size, (size_t) t->nb[2]);
            }
            for (int32_t il : g.layers) {
                layer & l = layers[il];
                const auto it_part = std::find_if(l.parts.begin(), l.parts.end(), [&](const part & p) { return p.ig == (int32_t) ig; });
                GGML_ASSERT(it_part != l.parts.end());
                part & p = *it_part;
                if (l.owner == il) {
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        ggml_tensor * bank   = g.banks[ip];
                        ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots, bank->nb[1], bank->nb[2], 0);
                        ggml_format_name(cached, "moe_cache.%d.%s", g.id, l.experts[ip]->name);
                        auto & b = bindings[l.experts[ip]];
                        b.resize(devices.size(), nullptr);
                        b[g.id] = cached;
                    }
                }
                p.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(p.slot_map, "moe_cache.slot_map-%d.%d", il, g.id);
                layer_of[p.slot_map] = { il, (int32_t) (it_part - l.parts.begin()) };
                buf_host_size += GGML_PAD(ggml_nbytes(p.slot_map), alignment_host);
                if (split_expert) {
                    p.masked.assign(g.ref[0]->ne[2], -1);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0);
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                for (int32_t il : g.layers) {
                    if (layers[il].owner == il) {
                        const part & p = part_of(il, (int32_t) ig);
                        int32_t * slots = (int32_t *) p.slot_map->data;
                        std::fill(slots, slots + p.slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }

            // LLAMA_LONGHAUL_IO_THREADS: the number of concurrent disk reads, 1 reads on the compute thread only
            int n_io_threads = n_io_threads_default;
            if (const char * env = getenv("LLAMA_LONGHAUL_IO_THREADS"); env != nullptr && *env != '\0') {
                n_io_threads = std::clamp(atoi(env), 1, 64);
            }
            io_pool = std::make_unique<moe_cache_io_pool>(n_io_threads);

            // LLAMA_LONGHAUL_PREFETCH: the most experts read ahead per layer, 0 is off
            // LLAMA_LONGHAUL_PREFETCH_MARGIN: a guess must beat the first expert not selected by this much (in router logits)
            if (const char * env = getenv("LLAMA_LONGHAUL_PREFETCH"); env != nullptr && *env != '\0') {
                pf.max_experts = std::clamp(atoi(env), 0, pf_max_experts);
            }
            if (const char * env = getenv("LLAMA_LONGHAUL_PREFETCH_MARGIN"); env != nullptr && *env != '\0') {
                pf.margin     = (float) atof(env);
                pf.margin_set = true;
            }
            if (pf.max_experts != 0) {
                pf.routers.resize(layers.size());
            }

            open_server_files();

            // an RPC server that reads its own copies of the model files keeps doing so
            for (device & d : devices) {
                d.from_store = store != nullptr && d.server_files.empty();
            }
        }

        // the gated copy gets the selected experts and sets the slot map (compute buffers of the backend) and the banks:
        // these must be plain memory copies, which do not queue work behind the split that waits for the copy
        for (device & d : devices) {
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto is_shared = reg ? (ggml_backend_buft_is_shared_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_buft_is_shared") : nullptr;
            d.gate_safe = !d.is_rpc && d.server_files.empty() && is_shared != nullptr &&
                is_shared(d.buft) && is_shared(ggml_backend_get_default_buffer_type(d.backend));
        }

        if (!no_alloc) {
            const int n_io_threads = io_pool->n_threads();

            // pinned memory makes the uploads to a discrete GPU faster, the buffers are shared by all devices
            // keep each slot at least max(8 MiB, max_expert_size) so contiguous read coalescing never shrinks
            staging_thread_size = GGML_PAD(std::max(staging_size, max_expert_size), 64);

            bool want_async = false;
            if (const char * env = getenv("LLAMA_LONGHAUL_ASYNC_UPLOAD"); env != nullptr && *env != '\0') {
                want_async = atoi(env) != 0;
            }

            // restrict async double-buffered H2D uploads to a single verified local CUDA device
            int candidate_dev = -1;
            int n_active_devs = 0;
            for (size_t id = 0; id < devices.size(); ++id) {
                if (devices[id].host_bytes > 0) {
                    candidate_dev = (int) id;
                    n_active_devs++;
                }
            }
            bool cuda_async_eligible = false;
            if (want_async && !split_expert && n_active_devs == 1 && candidate_dev >= 0) {
                const device & cd = devices[candidate_dev];
                ggml_backend_dev_t dev = ggml_backend_get_device(cd.backend);
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                // the CUDA async set asserts that the bank uses the default buffer type of the device
                cuda_async_eligible = !cd.is_rpc && cd.server_files.empty() && !cd.gate_safe && !cd.from_store &&
                    reg != nullptr && strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 &&
                    cd.buft == ggml_backend_dev_buffer_type(dev);
            }

            uint8_t * base = nullptr;
            ggml_backend_dev_t staging_dev = ggml_backend_get_device(devices[groups[0].id].backend);
            ggml_backend_buffer_type_t buft_staging = ggml_backend_dev_host_buffer_type(staging_dev);

            if (cuda_async_eligible && buft_staging != nullptr) {
                const int n_slots = 2*n_io_threads;
                ggml_backend_buffer_ptr buf_async(ggml_backend_buft_alloc_buffer(buft_staging, staging_thread_size*n_slots));
                // CUDA host buffer allocation silently falls back to plain CPU memory if pinned allocation fails
                const bool is_pinned = buf_async && ggml_backend_buffer_get_type(buf_async.get()) == buft_staging;
                if (is_pinned) {
                    ggml_backend_dev_t dev = ggml_backend_get_device(devices[candidate_dev].backend);
                    std::vector<ggml_backend_event_t> events;
                    events.reserve(n_slots);
                    bool events_ok = true;
                    for (int i = 0; i < n_slots; ++i) {
                        ggml_backend_event_t ev = ggml_backend_event_new(dev);
                        if (ev == nullptr) {
                            events_ok = false;
                            break;
                        }
                        events.push_back(ev);
                    }
                    if (events_ok) {
                        staging_buf              = std::move(buf_async);
                        base                     = (uint8_t *) ggml_backend_buffer_get_base(staging_buf.get());
                        staging_slots_per_thread = 2;
                        async_upload_enabled     = true;
                        async_upload_dev         = candidate_dev;
                        staging_events           = std::move(events);
                        staging_inflight.assign(n_slots, 0);
                        staging_parity.assign(n_io_threads, 0);
                    } else {
                        for (ggml_backend_event_t ev : events) {
                            ggml_backend_event_free(ev);
                        }
                        LLAMA_LOG_WARN("llama_moe_cache: CUDA event creation unavailable, falling back to synchronous uploads\n");
                    }
                } else {
                    LLAMA_LOG_WARN("llama_moe_cache: double-buffered pinned staging unavailable, falling back to synchronous uploads\n");
                }
            }

            if (base == nullptr) {
                if (buft_staging != nullptr) {
                    staging_buf.reset(ggml_backend_buft_alloc_buffer(buft_staging, staging_thread_size*n_io_threads));
                    if (staging_buf) {
                        base = (uint8_t *) ggml_backend_buffer_get_base(staging_buf.get());
                    } else {
                        LLAMA_LOG_WARN("llama_moe_cache: failed to allocate %s staging buffers, using plain memory\n", ggml_backend_buft_name(buft_staging));
                    }
                }
                if (base == nullptr) {
                    staging_mem.resize(staging_thread_size*n_io_threads);
                    base = staging_mem.data();
                }
            }
            const int n_total_slots = n_io_threads*staging_slots_per_thread;
            for (int i = 0; i < n_total_slots; ++i) {
                staging.push_back(base + (size_t) i*staging_thread_size);
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        if (split_expert) {
            LLAMA_LOG_INFO("llama_moe_cache: expert split, the layers are on %s\n", ggml_backend_dev_name(ggml_backend_get_device(home)));
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (split_expert && d.n_owned == 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %10s computes no experts (share %.1f%%)\n", ggml_backend_buft_name(d.buft), 100.0*d.share);
            }
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %10s LongHaul cache size = %8.2f MiB for %.2f MiB of experts on disk, %d I/O threads, %d tokens reserved per group%s%s%s\n",
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, io_pool ? io_pool->n_threads() : 0, d.n_ubatch_reserved,
                d.server_files.empty() ? "" : ", read by the server", d.from_store ? ", misses copied from RAM" : "",
                (async_upload_enabled && (int) id == async_upload_dev) ? ", async CUDA prefill uploads" : "");
            if (split_expert) {
                LLAMA_LOG_INFO("llama_moe_cache: %10s share %.1f%%, %d of %u experts per layer\n",
                    ggml_backend_buft_name(d.buft), 100.0*d.share, d.n_owned, model.hparams.n_expert);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("llama_moe_cache: %2zu layers (%d with own experts), %s: %5d slots (%.1f%%, %.1f tokens worth)\n",
                        g.layers.size(), g.n_owners, ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.n_owners*d.n_owned),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the RPC devices whose servers have the model files read the missing experts themselves, the others get them from this host
    void open_server_files() {
        for (device & d : devices) {
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            if (d.host_bytes == 0 || reg == nullptr || strcmp(ggml_backend_reg_name(reg), "RPC") != 0) {
                continue;
            }
            auto open_fn = (decltype(ggml_backend_rpc_dev_open_file) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_dev_open_file");
            auto read_fn = (decltype(ggml_backend_rpc_dev_set_tensors_from_file) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_rpc_dev_set_tensors_from_file");
            if (open_fn == nullptr || read_fn == nullptr) {
                continue;
            }

            std::vector<int32_t> ids;
            std::string missing;
            for (const group & g : groups) {
                if (g.id != (int32_t) (&d - devices.data())) {
                    continue;
                }
                for (int32_t il : g.layers) {
                    for (const ggml_tensor * w : layers[il].experts) {
                        size_t file = 0;
                        size_t offs = 0;
                        if (!model.longhaul_src(w, file, offs)) {
                            missing = w->name;
                            break;
                        }
                        if (file >= ids.size()) {
                            ids.resize(file + 1, -1);
                        }
                        if (ids[file] >= 0) {
                            continue;
                        }
                        const std::string & path = model.longhaul_path(file);
                        ids[file] = path.empty() ? -1 : open_fn(dev, path.c_str());
                        if (ids[file] < 0) {
                            missing = path.empty() ? "a model file opened without a path" : path;
                            break;
                        }
                    }
                    if (!missing.empty()) {
                        break;
                    }
                }
                if (!missing.empty()) {
                    break;
                }
            }
            if (!missing.empty()) {
                LLAMA_LOG_INFO("llama_moe_cache: %s has no copy of %s (see ggml-rpc-server --model-dir), the experts are sent from this host\n",
                    ggml_backend_dev_name(dev), missing.c_str());
                continue;
            }
            d.server_files = std::move(ids);
            rpc_set_from_file = read_fn;
        }
    }

    // the part of layer il in group ig
    const part & part_of(int32_t il, int32_t ig) const {
        for (const part & p : layers[il].parts) {
            if (p.ig == ig) {
                return p;
            }
        }
        GGML_ABORT("layer %d has no part in group %d", il, ig);
    }

    // the device of part ip of layer il
    int32_t part_dev(int32_t il, size_t ip) const {
        return groups[layers[il].parts[ip].ig].id;
    }

    // the backend that looks up the slots of part ip of layer il, the device of the cache without the expert split
    ggml_backend_t lookup_backend(int32_t il, size_t ip) const {
        return split_expert ? home : devices[part_dev(il, ip)].backend;
    }

    int64_t max_ubatch() const {
        int64_t res = INT64_MAX;
        for (const group & g : groups) {
            if (g.n_slots < devices[g.id].n_owned) {
                res = std::min<int64_t>(res, g.n_slots/n_expert_used);
            }
        }
        return res;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    void drain_async_uploads() {
        for (size_t s = 0; s < staging_inflight.size(); ++s) {
            if (staging_inflight[s]) {
                ggml_backend_event_synchronize(staging_events[s]);
                staging_inflight[s] = 0;
            }
        }
    }

    ~impl() {
        stop_prefetch();
        drain_async_uploads();
        for (ggml_backend_event_t ev : staging_events) {
            ggml_backend_event_free(ev);
        }
        staging_events.clear();
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    void stop_prefetch() {
        if (io_pool) {
            io_pool->cancel_background();
            io_pool->wait_background();
        }
        pf.layer = -1;
        pf.n     = 0;
    }

    // a node of the graph writes the data of t, so it is not computed yet when the split starts
    static bool written_in(ggml_cgraph * graph, const ggml_tensor * t) {
        const ggml_tensor * base = t->view_src ? t->view_src : t;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (!ggml_is_view(node) && (node == base || node->view_src == base)) {
                return true;
            }
        }
        return false;
    }

    // src[1] of the first node of type op with src[1] of shape [ne0, ne1, ne2] that an earlier split computed, nullptr if none
    static const ggml_tensor * find_input(ggml_cgraph * graph, ggml_op op, int64_t ne0, int64_t ne1, int64_t ne2) {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            const ggml_tensor * x = node->src[1];
            if (node->op == op && x != nullptr && x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) &&
                x->ne[0] == ne0 && x->ne[1] == ne1 && x->ne[2] == ne2 && x->ne[3] == 1 && !written_in(graph, x)) {
                return x;
            }
        }
        return nullptr;
    }

    // called by the first part of layer il once its experts are in the cache (split still waiting, see can_gate)
    // the guess for layer il + 1: the router of il + 1 on the input of the experts of il, or with hyper-connections on the
    // residual streams of il, normed with the gamma of il + 1; the fit of the guess for il uses the input of its experts
    void start_prefetch(int32_t il, ggml_cgraph * graph) {
        const int64_t n_tokens = ids_n_tokens;
        if (pf.max_experts == 0 || split_expert || store != nullptr || !io_pool || io_pool->n_threads() <= 1 || n_tokens < 1 || n_tokens > 8) {
            return;
        }
        io_pool->wait_background();

        int32_t il_fit = -1;
        if (n_tokens == 1 && !pf.routers[il].guess.empty()) {
            if (const ggml_tensor * x = find_input(graph, GGML_OP_MUL_MAT_ID, pf.routers[il].n_embd, 1, 1)) {
                pf.cur.resize(ggml_nelements(x));
                ggml_backend_tensor_get(x, pf.cur.data(), 0, ggml_nbytes(x));
                il_fit = il;
            }
        }

        int64_t hc = 1;
        const int32_t il_next = guess_input(il + 1, n_tokens, graph, hc);
        if (il_next < 0 && il_fit < 0) {
            return;
        }

        int32_t n_max  = 0;
        float   margin = 0.0f;
        if (il_next >= 0) {
            const layer  & nl = layers[il_next];
            const group  & ng = groups[nl.parts[0].ig];
            const device & nd = devices[ng.id];
            const moe_cache_router_q8 & rq = pf.routers[il_next];

            // fewer guesses before the first fit when the cache holds more of the experts
            const double frac = ng.n_owners > 0 && nd.n_owned > 0 ? (double) ng.n_slots/((double) ng.n_owners*nd.n_owned) : 0.0;
            n_max  = pf.max_experts > 0 ? pf.max_experts : (rq.fitted() || frac < 0.10) ? pf_auto_experts : 2;
            margin = pf.margin_set ? pf.margin : rq.fitted() ? 0.02f : 0.10f;

            const int32_t * slots = ng.lru.slot_map[nl.owner];
            pf.cached.resize(ng.lru.n_expert);
            for (int32_t e = 0; e < ng.lru.n_expert; ++e) {
                pf.cached[e] = slots[e] < ng.lru.n_slots;
            }
        }

        pf.layer = il_next;
        pf.n     = 0; // a batch canceled before its prep() keeps it
        io_pool->start_background(
            [this, il_fit, il_next, hc, n_tokens, n_max, margin] { return guess_experts(il_fit, il_next, hc, n_tokens, n_max, margin); },
            [this](size_t j) { read_prefetch(j); });
    }

    // checks that layer il can be guessed, makes its router copy and reads the input of the guess into pf.res; il or -1
    // hc: the number of residual streams in the input, 1 if it is the input of the experts
    int32_t guess_input(int32_t il, int64_t n_tokens, ggml_cgraph * graph, int64_t & hc) {
        if (il >= (int32_t) layers.size() || layers[il].parts.empty() || !devices[groups[layers[il].parts[0].ig].id].gate_safe) {
            return -1;
        }
        const llama_layer & ml = model.layers[il];
        const ggml_tensor * w_router = ml.ffn_gate_inp;
        const int32_t n_expert = groups[layers[il].parts[0].ig].lru.n_expert;
        if (w_router == nullptr || w_router->data == nullptr || w_router->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_router) || w_router->ne[0] <= 0 || w_router->ne[1] != n_expert) {
            return -1;
        }
        const int64_t n_embd = w_router->ne[0];

        moe_cache_router_q8 & rq = pf.routers[il];
        if (rq.w.empty()) {
            std::vector<float> tmp(ggml_nelements(w_router));
            ggml_backend_tensor_get(w_router, tmp.data(), 0, ggml_nbytes(w_router));
            rq.init(tmp, n_embd, n_expert);

            const ggml_tensor * w_norm = ml.hc_ffn_norm;
            if (w_norm != nullptr && w_norm->data != nullptr && w_norm->type == GGML_TYPE_F32 && ggml_is_contiguous(w_norm) && w_norm->ne[0] == n_embd && w_norm->ne[1] > 1) {
                rq.norm.resize(ggml_nelements(w_norm));
                ggml_backend_tensor_get(w_norm, rq.norm.data(), 0, ggml_nbytes(w_norm));
            }
        }

        const ggml_tensor * x = nullptr;
        hc = 1;
        if (!rq.norm.empty()) {
            x = find_input(graph, GGML_OP_DSV4_HC_POST, n_embd, (int64_t) rq.norm.size()/n_embd, n_tokens);
            hc = x != nullptr ? x->ne[1] : 1;
        }
        if (x == nullptr) {
            x = find_input(graph, GGML_OP_MUL_MAT_ID, n_embd, 1, n_tokens);
        }
        if (x == nullptr || !alloc_prefetch()) {
            return -1;
        }
        pf.res.resize(ggml_nelements(x));
        ggml_backend_tensor_get(x, pf.res.data(), 0, ggml_nbytes(x));
        return il;
    }

    bool alloc_prefetch() {
        if (!pf.mem.empty()) {
            return true;
        }
        size_t stride = 0;
        for (const layer & l : layers) {
            size_t size = 0;
            for (const ggml_tensor * w : l.experts) {
                size += w->nb[2];
            }
            stride = std::max(stride, size);
            pf.n_tensors = std::max(pf.n_tensors, (int32_t) l.experts.size());
        }
        if (stride == 0) {
            return false;
        }
        pf.stride = GGML_PAD(stride, 64);
        pf.mem.resize(pf.stride*(pf.max_experts > 0 ? pf.max_experts : pf_auto_experts));
        pf.state.reset(new std::atomic<uint8_t>[pf_max_experts*pf.n_tensors]);
        pf.offs.resize(pf.n_tensors);
        return true;
    }

    // background: fit the last guess for il_fit, then guess up to n_max experts of il_next that are not cached, returns the reads
    size_t guess_experts(int32_t il_fit, int32_t il_next, int64_t hc, int64_t n_tokens, int32_t n_max, float margin) {
        pf.n = 0;
        pf.jobs.clear();
        if (il_fit >= 0) {
            pf.routers[il_fit].fit(pf.cur.data(), pf.x_q8, pf.logits);
        }
        if (il_next < 0) {
            return 0;
        }

        moe_cache_router_q8 & rq = pf.routers[il_next];
        const int64_t n_embd = rq.n_embd;
        const int32_t n_exp  = rq.n_expert;
        const int32_t k_top  = std::min(n_exp, n_expert_used);
        const int32_t k_sort = std::min(n_exp, k_top + 1);
        const float   eps    = model.hparams.f_norm_rms_eps;

        pf.vec.resize(n_embd);
        pf.logits.resize(n_exp);
        pf.scores.resize(n_exp);

        for (int64_t t = 0; t < n_tokens && pf.n < n_max; ++t) {
            const float * x = pf.res.data() + t*hc*n_embd;
            if (hc > 1) {
                // mean over the streams of rms_norm(x_s)*gamma_s
                std::fill(pf.vec.begin(), pf.vec.end(), 0.0f);
                for (int64_t is = 0; is < hc; ++is) {
                    const float * xs = x + is*n_embd;
                    const float * ws = rq.norm.data() + is*n_embd;
                    float sum = 0.0f;
                    for (int64_t j = 0; j < n_embd; ++j) {
                        sum += xs[j]*xs[j];
                    }
                    const float f = 1.0f/(hc*std::sqrt(sum/n_embd + eps));
                    for (int64_t j = 0; j < n_embd; ++j) {
                        pf.vec[j] += xs[j]*f*ws[j];
                    }
                }
                x = pf.vec.data();
            }

            rq.score(x, pf.x_q8, pf.logits.data());
            if (n_tokens == 1) {
                rq.guess = pf.logits;
            }
            for (int32_t e = 0; e < n_exp; ++e) {
                pf.scores[e] = { rq.fitted() ? rq.gamma*pf.logits[e] + rq.bias[e] : pf.logits[e], e };
            }
            std::partial_sort(pf.scores.begin(), pf.scores.begin() + k_sort, pf.scores.end(), [](const auto & a, const auto & b) { return a.first > b.first; });

            // a guess must beat the first expert not selected by the margin
            const float cutoff = (k_sort > k_top ? pf.scores[k_top].first : -INFINITY) + margin;
            for (int32_t p = 0; p < k_top && pf.n < n_max; ++p) {
                if (margin > 0.0f && pf.scores[p].first < cutoff) {
                    break;
                }
                const int32_t e = pf.scores[p].second;
                if (!pf.cached[e] && std::find(pf.expert, pf.expert + pf.n, e) == pf.expert + pf.n) {
                    pf.expert[pf.n++] = e;
                }
            }
        }

        const std::vector<ggml_tensor *> & experts = layers[il_next].experts;
        size_t offs = 0;
        for (size_t ie = 0; ie < experts.size(); ++ie) {
            pf.offs[ie] = offs;
            offs += experts[ie]->nb[2];
        }
        for (int32_t k = 0; k < pf.n; ++k) {
            for (size_t ie = 0; ie < experts.size(); ++ie) {
                const ggml_tensor * w = experts[ie];
                const int32_t item = k*pf.n_tensors + (int32_t) ie;
                pf.state[item].store(PF_FREE, std::memory_order_relaxed);
                pf.jobs.push_back({ w, pf.expert[k]*w->nb[2], w->nb[2], k*pf.stride + pf.offs[ie], item });
            }
        }
        return pf.jobs.size();
    }

    // background: one read, unless copy() took the item
    void read_prefetch(size_t j) {
        const pf_job & job = pf.jobs[j];
        std::atomic<uint8_t> & st = pf.state[job.item];
        uint8_t cur = PF_FREE;
        if (!st.compare_exchange_strong(cur, PF_READING)) {
            return;
        }
        try {
            model.longhaul_read(job.w, pf.mem.data() + job.offs_mem, job.offs_src, job.size);
        } catch (...) {
            st.store(PF_FREE); // copy() reads it
            throw;
        }
        st.store(PF_DONE, std::memory_order_release);
    }

    // the slot of a guessed expert in pf, -1 if not guessed
    int32_t find_prefetch(int32_t expert) const {
        const int32_t * end = pf.expert + pf.n;
        const int32_t * it  = std::find(pf.expert, end, expert);
        return it == end ? -1 : (int32_t) (it - pf.expert);
    }

    // reads a job into its bank, directly if the bank is host memory, else through the staging buffer of the thread
    // with async_backend (one CUDA device, large prefill, no prefetch), each thread alternates two pinned slots, each with an event
    // returns the bytes taken from the prefetch
    size_t read_into_bank(const read_job & job, bool direct, ggml_backend_t async_backend, int thread) {
        const uint8_t * src = nullptr;
        if (job.item >= 0) {
            std::atomic<uint8_t> & st = pf.state[job.item];
            while (true) {
                uint8_t cur = PF_FREE;
                if (st.compare_exchange_strong(cur, PF_TAKEN)) {
                    break;
                }
                if (cur == PF_DONE) {
                    src = pf.mem.data() + (job.item/pf.n_tensors)*pf.stride + pf.offs[job.item % pf.n_tensors];
                    break;
                }
                std::this_thread::yield(); // PF_READING
            }
        }
        if (direct) {
            uint8_t * dst = (uint8_t *) job.bank->data + job.offs_dst;
            if (src != nullptr) {
                memcpy(dst, src, job.size);
            } else {
                model.longhaul_read(job.w, dst, job.offs_src, job.size);
            }
        } else if (async_backend != nullptr && src == nullptr) {
            const int slot = thread*staging_slots_per_thread + staging_parity[thread];
            staging_parity[thread] ^= 1;
            if (staging_inflight[slot]) {
                ggml_backend_event_synchronize(staging_events[slot]);
                staging_inflight[slot] = 0;
            }
            model.longhaul_read(job.w, staging[slot], job.offs_src, job.size);
            std::lock_guard<std::mutex> lock(set_mtx);
            ggml_backend_tensor_set_async(async_backend, job.bank, staging[slot], job.offs_dst, job.size);
            ggml_backend_event_record(staging_events[slot], async_backend);
            staging_inflight[slot] = 1;
        } else {
            uint8_t * buf = staging[thread*staging_slots_per_thread];
            if (src == nullptr) {
                model.longhaul_read(job.w, buf, job.offs_src, job.size);
            }
            std::lock_guard<std::mutex> lock(set_mtx);
            ggml_backend_tensor_set(job.bank, src != nullptr ? src : buf, job.offs_dst, job.size);
        }
        return src != nullptr ? job.size : 0;
    }

    // copies the experts of fills from the RAM store to the banks of group g, consecutive experts going to consecutive slots in one run
    // plain memory copies on the I/O threads if the banks are host memory (direct), else uploads queued on the device
    // the copies are done when this returns; returns the bytes
    size_t copy_from_store(const layer & l, const group & g, const device & d, bool direct) {
        jobs.clear();
        size_t bytes = 0;
        for (size_t ie = 0; ie < l.experts.size(); ++ie) {
            const ggml_tensor * w    = l.experts[ie];
            ggml_tensor       * bank = g.banks[ie];
            const size_t expert_size = w->nb[2];
            // the direct copies are split so that the threads share the work
            const size_t max_run = direct ? std::max<size_t>(1, staging_thread_size/expert_size) : SIZE_MAX;
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && n < max_run && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                jobs.push_back({ w, bank, fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size });
                bytes += n*expert_size;
                i += n;
            }
        }
        auto src_of = [&](const read_job & job) {
            const ggml_tensor * t = store->get(job.w);
            GGML_ASSERT(t != nullptr && t->data != nullptr && job.offs_src + job.size <= ggml_nbytes(t));
            return (const uint8_t *) t->data + job.offs_src;
        };
        if (direct) {
            io_pool->run(jobs.size(), [&](size_t j, int) {
                const read_job & job = jobs[j];
                memcpy((uint8_t *) job.bank->data + job.offs_dst, src_of(job), job.size);
            });
            return bytes;
        }
        // the store outlives the copies, so they can be queued and waited for once
        // an RPC server runs the uploads in order with its graph computes, so it needs no wait
        for (const read_job & job : jobs) {
            ggml_backend_tensor_set_async(d.backend, job.bank, src_of(job), job.offs_dst, job.size);
        }
        if (!d.is_rpc) {
            ggml_backend_synchronize(d.backend);
        }
        return bytes;
    }

    // the parts of layer il for n_tokens tokens, nullptr if the layer is not cached
    const std::vector<part> * get_parts(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].parts.empty() || n_tokens == 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // the experts on disk have no other path, so the context keeps the ubatch within max_ubatch()
        for (const part & p : l.parts) {
            const group & g = groups[p.ig];
            if (std::min<int64_t>(n_tokens*n_expert_used, devices[g.id].n_owned) > g.n_slots) {
                GGML_ABORT("LongHaul: a ubatch of %" PRId64 " tokens selects more experts in layer %d than the %d slots of the cache",
                    n_tokens, il, g.n_slots);
            }
        }
        return &l.parts;
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int32_t dev) const {
        const auto it = bindings.find(w);
        if (it == bindings.end() || dev < 0 || dev >= (int32_t) it->second.size()) {
            return nullptr;
        }
        return it->second[dev];
    }

    bool can_gate(const ggml_tensor * src) const {
        const auto it = layer_of.find(src);
        if (it == layer_of.end() || split_expert) {
            return false;
        }
        const device & d = devices[groups[layers[it->second.first].parts[it->second.second].ig].id];
        return d.gate_safe;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool gated) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il = it->second.first;
        const int32_t ip = it->second.second;
        layer & l = layers[il];
        part  & p = l.parts[ip];
        group & g = groups[p.ig];

        GGML_ASSERT(backend == lookup_backend(il, ip));

        // the first part reads the selected experts, the later parts of the layer (expert split) come next in the same graph and reuse them
        if (ip == 0) {
            // the get_rows that looks up the slots of the selected experts
            const int n_nodes = ggml_graph_n_nodes(graph);
            const ggml_tensor * lookup = nullptr;
            for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                    lookup = node;
                }
            }
            GGML_ASSERT(lookup != nullptr);

            // the selected experts must be computed in an earlier split
            // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
            const ggml_tensor * sel = lookup->src[1];
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node == sel || node == sel->view_src) {
                    GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
                }
            }
            GGML_ASSERT(ggml_is_contiguous(sel));
            GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

            const int32_t n_used = (int32_t) sel->src[0]->ne[0];
            ids_n_tokens = sel->src[0]->ne[1];

            // this also waits for the earlier splits, so the slots they read can be refilled
            // the backend is idle after this, so the plain get and set below need no extra command (a memcpy for unified memory)
            // gated: the scheduler waited for the earlier splits, and this split waits for the callback
            if (!gated) {
                ggml_backend_synchronize(backend);
            }
            ids.resize(ggml_nelements(sel));
            ggml_backend_tensor_get(sel, ids.data(), 0, ggml_nbytes(sel));

            if (trace != nullptr) {
                write_trace(il, n_used);
            }
            if (split_expert && rebalance) {
                count_selections(l.owner);
            }
            l.next_part = 1;
        } else {
            GGML_ASSERT(l.next_part == ip && "the parts of a layer are copied in order");
            l.next_part++;
        }

        // the experts that this device computes
        const int32_t * ids_d = ids.data();
        size_t n_ids_d = ids.size();
        if (split_expert) {
            const std::vector<int32_t> & own = owner_dev[l.owner];
            ids_dev.clear();
            for (const int32_t e : ids) {
                GGML_ASSERT(e >= 0 && e < (int32_t) own.size());
                if (own[e] == g.id) {
                    ids_dev.push_back(e);
                }
            }
            ids_d   = ids_dev.data();
            n_ids_d = ids_dev.size();
        }

        return fill_slots(il, ip, ids_d, n_ids_d, true, backend, dst, graph);
    }

    bool fill_slots(int32_t il, int32_t ip, const int32_t * ids_d, size_t n_ids_d, bool advance,
                    ggml_backend_t backend, ggml_tensor * dst, ggml_cgraph * graph) {
        layer & l = layers[il];
        part & p = l.parts[ip];
        group & g = groups[p.ig];
        device & d = devices[g.id];
        size_t n_hit = 0;
        if (!g.lru.plan(l.owner, ids_d, n_ids_d, ids_n_tokens, advance && il == l.owner, fills, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits     += n_hit;
        st.misses   += fills.size();
        d.st.hits   += n_hit;
        d.st.misses += fills.size();
        d.st.n_used += n_ids_d;

        // the copied slot map: -1 for the experts of the other devices, which the expert matmuls skip
        const int32_t * map = g.lru.slot_map[l.owner];
        if (split_expert) {
            const std::vector<int32_t> & own = owner_dev[l.owner];
            for (size_t e = 0; e < p.masked.size(); ++e) {
                p.masked[e] = own[e] == g.id ? map[e] : -1;
            }
            map = p.masked.data();
        }

        // the server reads the missing experts from its copies of the model files, in order with the graph computes
        if (!d.server_files.empty()) {
            server_reads.clear();
            size_t bytes = 0;
            for (size_t ie = 0; ie < l.experts.size(); ++ie) {
                const ggml_tensor * w = l.experts[ie];
                size_t file = 0;
                size_t offs = 0;
                GGML_ASSERT(model.longhaul_src(w, file, offs) && file < d.server_files.size() && d.server_files[file] >= 0);
                const size_t expert_size = w->nb[2];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    server_reads.push_back({ g.banks[ie], fills[i].slot*expert_size, d.server_files[file], offs + fills[i].expert*expert_size, n*expert_size });
                    bytes += n*expert_size;
                    i += n;
                }
            }
            rpc_set_from_file(ggml_backend_get_device(d.backend), server_reads.data(), server_reads.size());
            st.bytes          += bytes;
            st.bytes_server   += bytes;
            d.st.bytes        += bytes;
            d.st.bytes_server += bytes;

            // the next copy synchronizes the backend before it changes the slot map again
            ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(p.slot_map));
            return true;
        }

        // the banks of another device than the lookup backend can still be read by its earlier splits
        // an RPC server runs the uploads in order with its graph computes, so it needs no wait
        if (!fills.empty() && (ip > 0 || d.backend != backend) && !d.is_rpc) {
            ggml_backend_synchronize(d.backend);
        }

        const int64_t t_start_us = ggml_time_us();
        size_t bytes = 0;
        std::atomic<size_t> bytes_pf = 0;
        if (d.from_store) {
            bytes = copy_from_store(l, g, d, d.gate_safe);
        } else {
            // the background reads of the guessed experts of this layer: no new ones, the done ones are used, the others are read here
            io_pool->cancel_background();
            const bool use_pf = pf.layer == il && io_pool->background_ready() && pf.n > 0;

            // read the missing experts from the model files, consecutive experts going to consecutive slots are read together
            // the guessed experts come last, so that their background reads in progress can finish
            jobs.clear();
            jobs_pf.clear();
            for (size_t ie = 0; ie < l.experts.size(); ++ie) {
                const ggml_tensor * w    = l.experts[ie];
                ggml_tensor       * bank = g.banks[ie];
                const size_t expert_size = w->nb[2];
                const size_t max_run     = std::max<size_t>(1, staging_thread_size/expert_size);
                auto guessed = [&](int32_t expert) { return use_pf ? find_prefetch(expert) : -1; };
                for (size_t i = 0; i < fills.size();) {
                    const size_t offs_src = fills[i].expert*expert_size;
                    const size_t offs_dst = fills[i].slot*expert_size;
                    if (const int32_t k = guessed(fills[i].expert); k >= 0) {
                        jobs_pf.push_back({ w, bank, offs_src, offs_dst, expert_size, k*pf.n_tensors + (int32_t) ie });
                        bytes += expert_size;
                        i++;
                        continue;
                    }
                    size_t n = 1;
                    while (i + n < fills.size() && n < max_run && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n &&
                            guessed(fills[i + n].expert) < 0) {
                        n++;
                    }
                    jobs.push_back({ w, bank, offs_src, offs_dst, n*expert_size });
                    bytes += n*expert_size;
                    i += n;
                }
            }
            jobs.insert(jobs.end(), jobs_pf.begin(), jobs_pf.end());
            const bool is_large_prefill = ids.size() > (size_t) 8*n_expert_used;
            const bool use_async = async_upload_enabled && is_large_prefill && g.id == async_upload_dev && !d.gate_safe && jobs_pf.empty();
            {
                struct async_drain_guard {
                    impl * self;
                    bool   active;
                    ~async_drain_guard() {
                        if (active) {
                            self->drain_async_uploads();
                        }
                    }
                } drain { this, use_async };

                io_pool->run(jobs.size(), [&](size_t j, int thread) {
                    bytes_pf += read_into_bank(jobs[j], d.gate_safe, use_async ? d.backend : nullptr, thread);
                });
            }
            pf.layer = -1;
        }

        const int64_t t_read_us = ggml_time_us() - t_start_us;
        const size_t bytes_store = d.from_store ? bytes : 0;
        st.bytes          += bytes;
        st.bytes_pf       += bytes_pf;
        st.bytes_store    += bytes_store;
        st.read_us        += t_read_us;
        d.st.bytes        += bytes;
        d.st.bytes_pf     += bytes_pf;
        d.st.bytes_store  += bytes_store;
        d.st.read_us      += t_read_us;

        if (!dst) {
            return true;
        }

        // the first part synchronized the backend, the later parts can run while it computes
        if (ip == 0) {
            ggml_backend_tensor_set(dst, map, 0, ggml_nbytes(p.slot_map));
            start_prefetch(il, graph);
        } else {
            // the next copy synchronizes the backend before it changes the slot map again
            ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(p.slot_map));
        }

        return true;
    }

    static int32_t row_limit(int32_t tokens, int32_t used) {
        return std::min(tokens*used, std::max(tokens, 1024));
    }

    bool enable_streaming(uint32_t tokens, bool no_alloc) {
        if (split_expert || devices.size() != 1 || devices[0].is_rpc || devices[0].from_store ||
                (model.arch != LLM_ARCH_QWEN4EXP && model.arch != LLM_ARCH_BAILINGMOE3) ||
                tokens <= max_ubatch() || tokens > (uint32_t) (INT32_MAX/n_expert_used)) {
            return false;
        }
        device & d = devices[0];
        const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(d.backend));
        if (!reg || (strcmp(ggml_backend_reg_name(reg), "MTL") != 0 && strcmp(ggml_backend_reg_name(reg), "CUDA") != 0)) {
            return false;
        }
        size_t bytes = 0;
        ggml_context_ptr ctx(ggml_init({ 4*ggml_tensor_overhead(), nullptr, true }));
        const auto width = model.hparams.n_embd;
        auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
        auto * output = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, width, n_expert_used, tokens);
        for (size_t il = 0; il < layers.size(); ++il) {
            layer & l = layers[il];
            if (l.parts.empty()) {
                continue;
            }
            const auto & ml = model.layers[il];
            for (auto * w : l.experts) {
                if (model.get_w_scale(w) || w->type == GGML_TYPE_NVFP4 || !get_experts(w, 0)) {
                    return false;
                }
            }
            if (!ml.ffn_down_exps || (!ml.ffn_gate_up_exps && (!ml.ffn_gate_exps || !ml.ffn_up_exps))) {
                return false;
            }
            l.stream_cache = this;
            l.stream_layer = il;
            l.weights = { get_experts(ml.ffn_gate_exps, 0), get_experts(ml.ffn_up_exps, 0),
                          get_experts(ml.ffn_down_exps, 0), get_experts(ml.ffn_gate_up_exps, 0),
                          model.hparams.swiglu_clamp_exp[il], &model.prec_policy,
                          { ml.ffn_gate_exps, ml.ffn_up_exps, ml.ffn_down_exps, ml.ffn_gate_up_exps } };
            const int32_t rows = row_limit(tokens, n_expert_used);
            for (int32_t n : { 1, std::min(rows, 31), std::min(rows, 32), rows }) {
                llama_moe_stream_graph graph(l.weights, input, output, n);
                const size_t need = graph.required(d.backend, d.buft);
                if (!need) {
                    return false;
                }
                bytes = std::max(bytes, need);
            }
        }
        if (!bytes || bytes > ggml_backend_buft_get_max_size(d.buft)) {
            return false;
        }
        if (!no_alloc) {
            stream_buffer.reset(ggml_backend_buft_alloc_buffer(d.buft, bytes));
            if (!stream_buffer) {
                return false;
            }
        }
        stream_bytes = no_alloc ? bytes : ggml_backend_buffer_get_size(stream_buffer.get());
        if (stream_buffer) {
            ggml_backend_buffer_clear(stream_buffer.get(), 0);
        }
        LLAMA_LOG_INFO("LongHaul: streaming prefill, ubatch %u, workspace %.2f MiB\n", tokens, bytes/1048576.0);
        return true;
    }

    ggml_status stream(layer & l, ggml_backend_t backend, ggml_tensor * out) {
        const int32_t il = l.stream_layer;
        auto & g = groups[l.parts[0].ig];
        auto * selected = out->src[1];
        if (selected->type != GGML_TYPE_I32 || selected->ne[0] <= 0 || selected->ne[0] > n_expert_used ||
                selected->ne[1] != out->src[0]->ne[1] || !ggml_is_matrix(selected) || !ggml_is_contiguous(selected) ||
                ggml_nelements(selected) > INT32_MAX || out->src[0]->type != GGML_TYPE_F32) {
            return GGML_STATUS_FAILED;
        }
        const int32_t k = selected->ne[0];
        ids_n_tokens = selected->ne[1];
        ids.resize(ggml_nelements(selected));
        ggml_backend_tensor_get(selected, ids.data(), 0, ggml_nbytes(selected));
        const int32_t * map = g.lru.slot_map[l.owner];
        llama_moe_stream_plan plan;
        if (!plan.build(ids, k, g.lru.n_expert, map, g.n_slots, row_limit(ids_n_tokens, k))) {
            return GGML_STATUS_FAILED;
        }
        if (trace) {
            write_trace(il, k);
        }
        io_pool->cancel_background();
        io_pool->wait_background();
        pf.layer = -1;

        std::vector<int32_t> tokens, slots, active;
        for (size_t wi = 0; wi < plan.waves.size(); ++wi) {
            const auto & wave = plan.waves[wi];
            if (stream_abort && stream_abort(stream_abort_data)) {
                return GGML_STATUS_ABORTED;
            }
            const auto * routes = plan.routes.data() + wave.first;
            tokens.resize(wave.count);
            slots.resize(wave.count);
            active.resize(wave.count);
            for (int i = 0; i < wave.count; ++i) {
                active[i] = ids[routes[i]];
                tokens[i] = routes[i]/k;
            }
            if (!wave.held) {
                size_t next = wi + 1;
                while (next < plan.waves.size() && plan.waves[next].held) {
                    ++next;
                }
                fills.clear();
                try {
                    fill_slots(il, 0, active.data(), active.size(), next == plan.waves.size(), backend, nullptr, nullptr);
                } catch (...) {
                    drain_async_uploads();
                    ggml_backend_synchronize(backend);
                    g.lru.discard_fills(l.owner, fills);
                    throw;
                }
                streamed_experts += g.lru.uniq.size();
            }
            for (int i = 0; i < wave.count; ++i) {
                slots[i] = map[active[i]];
                if (slots[i] < 0 || slots[i] >= g.n_slots) {
                    return GGML_STATUS_FAILED;
                }
            }
            llama_moe_stream_graph graph(l.weights, out->src[0], out, wave.count);
            const int64_t start = ggml_time_us();
            const auto status = graph.run(backend, stream_buffer.get(), tokens.data(), slots.data(), routes);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            stream_compute_us += ggml_time_us() - start;
            ++streamed_waves;
        }
        ++streamed_layers;
        streamed_routes += ids.size();
        return GGML_STATUS_SUCCESS;
    }

    // expert split: count the selected experts of the layer that owns them, for the rebalance
    void count_selections(int32_t owner) {
        std::vector<uint32_t> & cnt = sel_count[owner];
        for (const int32_t e : ids) {
            GGML_ASSERT(e >= 0 && e < (int32_t) cnt.size());
            cnt[e]++;
        }
        sel_since_check[owner] += ids.size();
        sel_since_halve[owner] += ids.size();
        if (sel_since_halve[owner] >= rebalance_halve) {
            for (uint32_t & c : cnt) {
                c /= 2;
            }
            sel_since_halve[owner] = 0;
        }
    }

    // the part of layer il on device dev, nullptr if none
    const part * part_on(int32_t il, int32_t dev) const {
        for (const part & p : layers[il].parts) {
            if (groups[p.ig].id == dev) {
                return &p;
            }
        }
        return nullptr;
    }

    // expert split: between two graphs, move experts between the devices of the layers that had enough selections since their
    // last check, so that the share of the selections of each device gets closer to its target
    // never during a graph, so that all devices plan a layer with the same owners
    void begin_graph() {
        // the graph may not be the next token of the last one
        stop_prefetch();
        for (moe_cache_router_q8 & rq : pf.routers) {
            rq.guess.clear();
        }

        if (!split_expert || !rebalance) {
            return;
        }
        const size_t n_expert = model.hparams.n_expert;
        std::vector<double>  counts(n_expert);
        std::vector<double>  targets(devices.size());
        std::vector<int32_t> caps(devices.size());
        std::vector<bool>    cached(n_expert);
        for (size_t d = 0; d < devices.size(); ++d) {
            targets[d] = devices[d].share;
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.parts.empty() || l.owner != (int32_t) il || sel_since_check[il] < rebalance_interval) {
                continue;
            }
            sel_since_check[il] = 0;

            // a device takes experts up to its group's slots, or up to its initial count, so that max_ubatch() stays valid
            std::fill(caps.begin(), caps.end(), 0);
            for (const part & p : l.parts) {
                const group & g = groups[p.ig];
                caps[g.id] = std::max(devices[g.id].n_owned, g.n_slots);
            }
            std::vector<int32_t> & own = owner_dev[il];
            for (size_t e = 0; e < n_expert; ++e) {
                counts[e] = sel_count[il][e];
                const part * p = part_on((int32_t) il, own[e]);
                GGML_ASSERT(p != nullptr);
                const llama_moe_cache_lru & lru = groups[p->ig].lru;
                cached[e] = lru.slot_map[il][e] < lru.n_slots;
            }
            for (const llama_expert_move & mv : llama_expert_share_rebalance(counts, own, targets, caps, cached, rebalance_tol, rebalance_moves)) {
                groups[part_on((int32_t) il, mv.from)->ig].lru.drop((int32_t) il, mv.expert);
                devices[mv.from].moved_out++;
                devices[mv.to].moved_in++;
            }
        }
    }

    void log_stats() const {
        if (streamed_layers) {
            LLAMA_LOG_INFO("LongHaul stream: %zu layers, %zu waves, %zu routes, %zu distinct expert visits, %.2f ms wave execution\n",
                           streamed_layers, streamed_waves, streamed_routes, streamed_experts, stream_compute_us/1e3);
        }
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            const double mib       = st.bytes/1024.0/1024.0;
            const double mib_local = (st.bytes - st.bytes_server)/1024.0/1024.0;
            const double mib_pf    = st.bytes_pf/1024.0/1024.0;
            const double mib_store = st.bytes_store/1024.0/1024.0;
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, read = %.2f MiB, local %.2f MiB in %.2f s (%.1f MiB/s)%s%s\n",
                name, st.hits, st.misses, 100.0*st.hits/n, mib, mib_local, st.read_us/1e6, st.read_us > 0 ? mib_local/(st.read_us/1e6) : 0.0,
                st.bytes_pf > 0 ? format(", read ahead %.2f MiB (%.1f%%)", mib_pf, 100.0*mib_pf/mib_local).c_str() : "",
                st.bytes_store > 0 ? format(", from RAM %.2f MiB", mib_store).c_str() : "");
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);

        if (!split_expert) {
            return;
        }
        size_t n_used = 0;
        for (const device & d : devices) {
            n_used += d.st.n_used;
        }
        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.n_owned == 0 || n_used == 0) {
                continue;
            }
            // the experts it owns now, on average over the layers with their own experts
            size_t n_owned = 0;
            size_t n_layer = 0;
            for (size_t il = 0; il < layers.size(); ++il) {
                if (!layers[il].parts.empty() && layers[il].owner == (int32_t) il) {
                    n_owned += std::count(owner_dev[il].begin(), owner_dev[il].end(), (int32_t) id);
                    n_layer++;
                }
            }
            const stats & st = d.st;
            const size_t n = st.hits + st.misses;
            LLAMA_LOG_INFO("llama_moe_cache: %s: share target %.1f%%, measured %.1f%%, %.1f of %u experts per layer, hits = %zu, misses = %zu, hit rate = %.2f%%, read = %.2f MiB%s, moved in %zu, out %zu\n",
                d.name.c_str(), 100.0*d.share, 100.0*st.n_used/n_used, n_layer > 0 ? (double) n_owned/n_layer : 0.0, model.hparams.n_expert,
                st.hits, st.misses, n > 0 ? 100.0*st.hits/n : 0.0, st.bytes/1024.0/1024.0, d.server_files.empty() ? "" : " (by the server)",
                d.moved_in, d.moved_out);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts,
        size_t size, const std::vector<size_t> & sizes) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, sizes)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int32_t dev) const {
    return pimpl->get_experts(w, dev);
}

ggml_backend_t llama_moe_cache::backend(int32_t dev) const {
    return pimpl->devices.at(dev).backend;
}

void llama_moe_cache::begin_graph() {
    pimpl->begin_graph();
}

ggml_backend_t llama_moe_cache::home() const {
    return pimpl->home;
}

int64_t llama_moe_cache::max_ubatch() const {
    return pimpl->max_ubatch();
}

bool llama_moe_cache::enable_streaming(uint32_t tokens, bool no_alloc) {
    return pimpl->enable_streaming(tokens, no_alloc);
}

void llama_moe_cache::set_stream_abort(ggml_abort_callback callback, void * data) {
    pimpl->stream_abort = callback;
    pimpl->stream_abort_data = data;
}

bool llama_moe_cache::streaming() const {
    return pimpl->stream_bytes != 0;
}

ggml_tensor * llama_moe_cache::build_stream(ggml_context * ctx, int32_t il, ggml_tensor * input, ggml_tensor * selected) const {
    if (!streaming() || il < 0 || (size_t) il >= pimpl->layers.size()) {
        return nullptr;
    }
    auto & l = pimpl->layers[il];
    if (l.parts.empty()) {
        return nullptr;
    }
    const auto & g = pimpl->groups[l.parts[0].ig];
    if (g.n_slots >= g.lru.n_expert || ggml_nelements(selected) <= g.n_slots) {
        return nullptr;
    }
    ggml_tensor * args[] = { ggml_is_contiguous(input) ? input : ggml_cont(ctx, input), ggml_cont(ctx, selected) };
    auto execute = [](ggml_backend_t backend, ggml_tensor * dst, void * data) {
        auto & layer = *static_cast<impl::layer *>(data);
        try {
            return layer.stream_cache->stream(layer, backend, dst);
        } catch (const std::exception & ex) {
            LLAMA_LOG_ERROR("LongHaul: layer %d stream failed: %s\n", layer.stream_layer, ex.what());
            return GGML_STATUS_FAILED;
        }
    };
    return ggml_backend_sched_custom_4d(ctx, GGML_TYPE_F32, input->ne[0], selected->ne[0], selected->ne[1], 1,
                                        args, 2, backend(g.id), execute, &l);
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    const auto * parts = pimpl->get_parts(il, selected_experts->ne[1], selected_experts->ne[0]);
    if (parts == nullptr) {
        return {};
    }
    // the experts on disk have no other path, so each check below is fatal
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        for (size_t ip = 0; ip < parts->size(); ++ip) {
            if (pimpl->get_experts(w, pimpl->part_dev(il, ip)) == nullptr) {
                GGML_ABORT("LongHaul: %s is not in the expert cache", w->name);
            }
        }
    }

    // always a copy: the top-k view is contiguous for 1 token only, and the graph topology must not depend on the ubatch size
    ggml_tensor * ids = ggml_reshape_1d(ctx0, ggml_cont(ctx0, selected_experts), ggml_nelements(selected_experts));
    if (pimpl->split_expert) {
        // the ids are computed once, before the lookups of the devices
        ggml_build_forward_expand(g.gf, ids);
    }

    llama_moe_cache_lookup res;
    res.il = il;
    for (size_t ip = 0; ip < parts->size(); ++ip) {
        ggml_backend_t backend = pimpl->lookup_backend(il, ip);

        // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
        // the callback reads the selected experts, reads the missing ones from disk and updates the slot map
        ggml_tensor * slots = ggml_get_rows(ctx0, (*parts)[ip].slot_map, ids); // [1, n_expert_used*n_tokens]
        if (!ggml_backend_supports_op(backend, slots)) {
            GGML_ABORT("LongHaul: the GPU does not support the slot lookup");
        }
        ggml_backend_sched_set_tensor_backend(g.sched, slots, backend);
        g.cb(slots, "ffn_moe_slots", il);

        // with the expert split, the lookup of a device is added with its experts, so that the lookup of the next device
        // (and its disk reads) comes after the experts of this device are queued
        if (!pimpl->split_expert) {
            ggml_build_forward_expand(g.gf, slots);
        }

        res.parts.push_back({ pimpl->part_dev(il, ip), ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]) });
    }
    return res;
}

void llama_moe_cache::check_op(const ggml_tensor * w, const ggml_tensor * op, int32_t dev) const {
    // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
    GGML_ASSERT(pimpl->get_experts(w, dev) != nullptr);
    if (!ggml_backend_supports_op(pimpl->devices[dev].backend, op)) {
        GGML_ABORT("LongHaul: the GPU does not support %s for %s (%s)", ggml_op_desc(op), w->name, ggml_type_name(w->type));
    }
}

bool llama_moe_cache::can_gate(const ggml_tensor * src) const {
    return pimpl->can_gate(src);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool gated) {
    return pimpl->copy(backend, src, dst, graph, gated);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (streaming()) {
        res[pimpl->devices[0].buft] += pimpl->stream_bytes;
    }
    if (pimpl->buf_host) {
        size_t size_pf = pimpl->pf.mem.size();
        for (const auto & rq : pimpl->pf.routers) {
            size_pf += rq.w.size() + (rq.scale.size() + rq.norm.size())*sizeof(float);
        }
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size + pimpl->staging_mem.size() + size_pf;
    }
    if (pimpl->staging_buf) {
        res[ggml_backend_buffer_get_type(pimpl->staging_buf.get())] += ggml_backend_buffer_get_size(pimpl->staging_buf.get());
    }
    return res;
}

llama_perf_moe_cache_data llama_moe_cache::get_stats() const {
    llama_perf_moe_cache_data res = {};
    res.decode_hits          = pimpl->stats_small.hits;
    res.decode_misses        = pimpl->stats_small.misses;
    res.decode_bytes         = pimpl->stats_small.bytes;
    res.decode_bytes_server  = pimpl->stats_small.bytes_server;
    res.decode_read_ms       = pimpl->stats_small.read_us / 1e3;
    res.prefill_hits         = pimpl->stats_large.hits;
    res.prefill_misses       = pimpl->stats_large.misses;
    res.prefill_bytes        = pimpl->stats_large.bytes;
    res.prefill_bytes_server = pimpl->stats_large.bytes_server;
    res.prefill_read_ms      = pimpl->stats_large.read_us / 1e3;
    return res;
}

// the host memory that can be used without swapping (free and reclaimable) and the total, 0 if unknown
// a container's memory limit (cgroup v2 or v1) caps both
static void llama_moe_store_host_memory(size_t & avail, size_t & total) {
    avail = 0;
    total = 0;
#if defined(__linux__)
    if (FILE * f = fopen("/proc/meminfo", "r")) {
        char line[256];
        while (fgets(line, sizeof(line), f) != nullptr) {
            unsigned long long kib = 0;
            if (sscanf(line, "MemTotal: %llu kB", &kib) == 1) {
                total = (size_t) kib*1024;
            } else if (sscanf(line, "MemAvailable: %llu kB", &kib) == 1) {
                avail = (size_t) kib*1024;
            }
        }
        fclose(f);
    }
    // the limit, the usage and the page cache that can be dropped, from the cgroup files
    auto read_u64 = [](const char * path, unsigned long long & v) {
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            return false;
        }
        const bool ok = fscanf(f, "%llu", &v) == 1; // "max" (no limit) does not parse
        fclose(f);
        return ok;
    };
    auto read_stat = [](const char * path, const char * key, unsigned long long & v) {
        FILE * f = fopen(path, "r");
        if (f == nullptr) {
            return false;
        }
        char name[128];
        unsigned long long x = 0;
        bool found = false;
        while (fscanf(f, "%127s %llu", name, &x) == 2) {
            if (strcmp(name, key) == 0) {
                v = x;
                found = true;
                break;
            }
        }
        fclose(f);
        return found;
    };
    unsigned long long limit = 0;
    unsigned long long usage = 0;
    unsigned long long cache = 0;
    bool has_limit = false;
    if (read_u64("/sys/fs/cgroup/memory.max", limit) && read_u64("/sys/fs/cgroup/memory.current", usage)) {
        read_stat("/sys/fs/cgroup/memory.stat", "inactive_file", cache);
        has_limit = true;
    } else if (read_u64("/sys/fs/cgroup/memory/memory.limit_in_bytes", limit) && read_u64("/sys/fs/cgroup/memory/memory.usage_in_bytes", usage)) {
        read_stat("/sys/fs/cgroup/memory/memory.stat", "total_inactive_file", cache);
        has_limit = true;
    }
    if (has_limit && limit > 0 && (total == 0 || limit < total)) {
        const unsigned long long used = usage > cache ? usage - cache : 0;
        const size_t avail_cg = limit > used ? (size_t) (limit - used) : 0;
        total = (size_t) limit;
        avail = avail != 0 ? std::min(avail, avail_cg) : avail_cg;
    }
#elif defined(__APPLE__)
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, nullptr, 0) == 0) {
        total = (size_t) memsize;
    }
    mach_port_t host = mach_host_self();
    vm_size_t page = 0;
    vm_statistics64_data_t vm = {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_page_size(host, &page) == KERN_SUCCESS && host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &vm, &count) == KERN_SUCCESS) {
        avail = ((size_t) vm.free_count + (size_t) vm.inactive_count)*page;
    }
    mach_port_deallocate(mach_task_self(), host);
#endif
    // the CPU device (on Windows the available physical memory)
    if (avail == 0 || total == 0) {
        if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
            size_t free_cpu  = 0;
            size_t total_cpu = 0;
            ggml_backend_dev_memory(cpu, &free_cpu, &total_cpu);
            avail = avail != 0 ? avail : free_cpu;
            total = total != 0 ? total : total_cpu;
        }
    }
}

struct llama_moe_store::impl {
    static constexpr size_t chunk_size   = 8ull*1024*1024;          // of the reads at load, per I/O thread
    static constexpr size_t headroom_min = 4ull*1024*1024*1024;     // host memory kept free besides the store, or 10% of the total if more
    static constexpr size_t test_size    = 64ull*1024*1024;         // of the copy that measures the link to a device of the model

    ggml_backend_buffer_type_t buft = nullptr;
    bool no_alloc = false;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    std::unordered_map<const ggml_tensor *, ggml_tensor *> copies;

    // pinned: how much of the store is pinned, empty if no device has pinned memory
    void load(const llama_model & model, const std::vector<ggml_tensor *> & tensors, size_t n_bytes, const std::string & pinned);

    // bytes per second of an upload from a buffer of buft to a temporary buffer of dst, 0 if it cannot be measured
    double measure_copy(ggml_backend_dev_t dst) const;
};

void llama_moe_store::impl::load(const llama_model & model, const std::vector<ggml_tensor *> & tensors, size_t n_bytes, const std::string & pinned) {
    struct job {
        const ggml_tensor * w;
        uint8_t *           dst;
        size_t              offs;
        size_t              size;
    };
    std::vector<job> jobs;
    for (const ggml_tensor * w : tensors) {
        const size_t size = ggml_nbytes(w);
        uint8_t * data = (uint8_t *) copies.at(w)->data;
        for (size_t offs = 0; offs < size; offs += chunk_size) {
            jobs.push_back({ w, data + offs, offs, std::min(chunk_size, size - offs) });
        }
    }

    int n_threads = 4;
    if (const char * env = getenv("LLAMA_LONGHAUL_IO_THREADS"); env != nullptr && *env != '\0') {
        n_threads = std::clamp(atoi(env), 1, 64);
    }

    LLAMA_LOG_INFO("llama_moe_store: reading %.2f GiB of experts into RAM with %d I/O threads\n", n_bytes/1024.0/1024.0/1024.0, n_threads);

    moe_cache_io_pool pool(n_threads);
    std::atomic<size_t>  done    = 0;
    std::atomic<int64_t> read_us = 0;
    const int64_t t_start_us = ggml_time_us();
    pool.run(jobs.size(), [&](size_t j, int) {
        const job & jb = jobs[j];
        const int64_t t_read_us = ggml_time_us();
        model.longhaul_read(jb.w, jb.dst, jb.offs, jb.size);
        read_us += ggml_time_us() - t_read_us;

        const size_t prev = done.fetch_add(jb.size);
        if ((prev*10)/n_bytes != ((prev + jb.size)*10)/n_bytes) {
            LLAMA_LOG_INFO("llama_moe_store: %3d%%\n", (int) (((prev + jb.size)*100)/n_bytes));
        }
    });
    const double t_s = (ggml_time_us() - t_start_us)/1e6;

    // the read speed of the disk, as if the threads read one after another
    const double read_s = read_us/1e6/n_threads;
    const double disk_bps = read_s > 0.0 ? n_bytes/read_s : 0.0;
    LLAMA_LOG_INFO("llama_moe_store: RAM holds %.2f GiB of experts%s, loaded in %.1f s, disk read about %.0f MiB/s\n",
        n_bytes/1024.0/1024.0/1024.0, pinned.c_str(), t_s, disk_bps/1024.0/1024.0);

    // the store helps only if an upload to the devices of the model is faster than a read from the disk
    for (const llama_device & ld : model.devices) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ld.dev);
        if (ld.is_meta || (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "RPC") == 0)) {
            continue;
        }
        const char * name = ggml_backend_dev_name(ld.dev);
        const double bps = measure_copy(ld.dev);
        if (bps <= 0.0) {
            LLAMA_LOG_WARN("llama_moe_store: could not measure the copies from RAM to %s\n", name);
            continue;
        }
        LLAMA_LOG_INFO("llama_moe_store: copies from RAM to %s: %.1f GiB/s\n", name, bps/1024.0/1024.0/1024.0);
        if (disk_bps > 0.0 && bps < disk_bps) {
            LLAMA_LOG_WARN("llama_moe_store: the copies from RAM to %s (%.1f GiB/s) are slower than the disk (%.1f GiB/s), so the RAM store does not help; "
                "check the PCIe link of the GPU (nvidia-smi -q) and that the store is in pinned memory\n",
                name, bps/1024.0/1024.0/1024.0, disk_bps/1024.0/1024.0/1024.0);
        }
    }
}

double llama_moe_store::impl::measure_copy(ggml_backend_dev_t dst) const {
    ggml_init_params params = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_test(ggml_init(params));
    if (!ctx_test) {
        return 0.0;
    }
    ggml_tensor * src = ggml_new_tensor_1d(ctx_test.get(), GGML_TYPE_I8, test_size);
    ggml_tensor * out = ggml_new_tensor_1d(ctx_test.get(), GGML_TYPE_I8, test_size);
    ggml_backend_buffer_type_t buft_dst = ggml_backend_dev_buffer_type(dst);
    ggml_backend_buffer_ptr buf_src(ggml_backend_buft_alloc_buffer(buft,     ggml_backend_buft_get_alloc_size(buft,     src)));
    ggml_backend_buffer_ptr buf_out(ggml_backend_buft_alloc_buffer(buft_dst, ggml_backend_buft_get_alloc_size(buft_dst, out)));
    if (!buf_src || !buf_out ||
            ggml_backend_tensor_alloc(buf_src.get(), src, ggml_backend_buffer_get_base(buf_src.get())) != GGML_STATUS_SUCCESS ||
            ggml_backend_tensor_alloc(buf_out.get(), out, ggml_backend_buffer_get_base(buf_out.get())) != GGML_STATUS_SUCCESS) {
        return 0.0;
    }
    ggml_backend_buffer_clear(buf_src.get(), 0);

    // the first upload sets up the link
    ggml_backend_tensor_set(out, src->data, 0, test_size);
    const int n_copies = 4;
    const int64_t t_start_us = ggml_time_us();
    for (int i = 0; i < n_copies; ++i) {
        ggml_backend_tensor_set(out, src->data, 0, test_size);
    }
    const int64_t t_us = ggml_time_us() - t_start_us;
    return t_us > 0 ? (double) n_copies*test_size/(t_us/1e6) : 0.0;
}

llama_moe_store::llama_moe_store(const llama_model & model, const std::vector<ggml_tensor *> & tensors, bool no_alloc) :
        pimpl(new impl) {
    impl & s = *pimpl;
    s.no_alloc = no_alloc;

    ggml_init_params params = {
        /*.mem_size   =*/ tensors.size()*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    s.ctx.reset(ggml_init(params));
    if (!s.ctx) {
        throw std::runtime_error("failed to create the LongHaul RAM store context");
    }

    size_t n_bytes = 0;
    for (const ggml_tensor * w : tensors) {
        if (!ggml_is_contiguous(w) || s.copies.count(w) > 0) {
            throw std::runtime_error(format("the LongHaul RAM store: %s is not contiguous or given twice", w->name));
        }
        ggml_tensor * t = ggml_new_tensor(s.ctx.get(), w->type, GGML_MAX_DIMS, w->ne);
        ggml_format_name(t, "store.%s", w->name);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            GGML_ASSERT(t->nb[i] == w->nb[i]);
        }
        s.copies[w] = t;
        n_bytes += ggml_nbytes(w);
    }

    // pinned memory of the first GPU that has it (CUDA) makes the uploads faster, else plain memory (Metal has unified memory)
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu == nullptr) {
        throw std::runtime_error("the LongHaul RAM store needs the CPU backend");
    }
    ggml_backend_buffer_type_t buft_pinned = nullptr;
    for (const llama_device & ld : model.devices) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ld.dev);
        if (ld.is_meta || (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "RPC") == 0)) {
            continue;
        }
        if ((buft_pinned = ggml_backend_dev_host_buffer_type(ld.dev)) != nullptr) {
            break;
        }
    }
    s.buft = buft_pinned != nullptr ? buft_pinned : ggml_backend_dev_buffer_type(cpu);
    if (buft_pinned != nullptr) {
        const size_t max_size = ggml_backend_buft_get_max_size(buft_pinned);
        for (const auto & [w, t] : s.copies) {
            if (ggml_backend_buft_get_alloc_size(buft_pinned, t) > max_size) {
                LLAMA_LOG_WARN("llama_moe_store: %s (%.2f MiB) is larger than the largest buffer of %s (%.2f MiB), the store uses plain memory\n",
                    w->name, ggml_nbytes(w)/1024.0/1024.0, ggml_backend_buft_name(buft_pinned), max_size/1024.0/1024.0);
                s.buft = ggml_backend_dev_buffer_type(cpu);
                break;
            }
        }
    }

    // the whole store or nothing: a partial copy would still read from the disk
    const size_t need = ggml_backend_alloc_ctx_tensors_from_buft_size(s.ctx.get(), s.buft);
    size_t avail = 0;
    size_t total = 0;
    llama_moe_store_host_memory(avail, total);
    // LLAMA_LONGHAUL_RAM_HEADROOM: the host memory in MiB kept free besides the store
    size_t headroom = std::max(impl::headroom_min, total/10);
    if (const char * env = getenv("LLAMA_LONGHAUL_RAM_HEADROOM"); env != nullptr && *env != '\0') {
        headroom = (size_t) std::max(0LL, atoll(env))*1024*1024;
    }
    if (total == 0 || avail == 0) {
        LLAMA_LOG_WARN("llama_moe_store: the host memory is not known, the size of the RAM store (%.2f GiB) is not checked\n", need/1024.0/1024.0/1024.0);
    } else if (need + headroom > avail) {
        throw std::runtime_error(format("the LongHaul RAM store needs %.2f GiB of RAM (all %.2f GiB of experts on disk and %.2f GiB of headroom), "
            "but %.2f GiB of %.2f GiB is available; free some memory or run without --longhaul-ram",
            (need + headroom)/1024.0/1024.0/1024.0, n_bytes/1024.0/1024.0/1024.0, headroom/1024.0/1024.0/1024.0,
            avail/1024.0/1024.0/1024.0, total/1024.0/1024.0/1024.0));
    }

    s.buf = llama_memory_bufs::alloc_buf(s.ctx.get(), s.buft, no_alloc, "LongHaul RAM store");
    if (no_alloc) {
        return;
    }

    // a pinned allocation that fails falls back to plain memory (e.g. CUDA), which still works but uploads slower
    size_t n_pinned = 0;
    if (buft_pinned != nullptr) {
        for (const auto & [w, t] : s.copies) {
            if (t->buffer != nullptr && ggml_backend_buffer_get_type(t->buffer) == buft_pinned) {
                n_pinned += ggml_nbytes(t);
            }
        }
        if (n_pinned < n_bytes) {
            LLAMA_LOG_WARN("llama_moe_store: only %.2f GiB of the %.2f GiB of the RAM store is pinned (%s), the uploads of the rest are slower; "
                "check the limits on locked memory\n", n_pinned/1024.0/1024.0/1024.0, n_bytes/1024.0/1024.0/1024.0, ggml_backend_buft_name(buft_pinned));
        }
    }
    LLAMA_LOG_INFO("llama_moe_store: %10s RAM store buffer size = %8.2f MiB, %.2f GiB of RAM available before\n",
        ggml_backend_buft_name(s.buft), ggml_backend_buffer_get_size(s.buf.get())/1024.0/1024.0, avail/1024.0/1024.0/1024.0);
    s.load(model, tensors, n_bytes, buft_pinned != nullptr ? format(" (%.2f GiB pinned)", n_pinned/1024.0/1024.0/1024.0) : "");
}

llama_moe_store::~llama_moe_store() = default;

ggml_tensor * llama_moe_store::get(const ggml_tensor * w) const {
    const auto it = pimpl->copies.find(w);
    return it == pimpl->copies.end() ? nullptr : it->second;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_store::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    if (pimpl->buf) {
        llama_memory_bufs::add_breakdown(res, pimpl->ctx.get(), pimpl->buf.get(), pimpl->no_alloc);
    }
    return res;
}
