#include "llama-moe-cache.h"

#include "llama-expert-share.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#include "ggml-rpc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
    }

    // remove slot s from its list
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        unlink(s);

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    // remove expert e of layer il from the cache, its slot is the next victim (its CRF is kept)
    void drop(int32_t il, int32_t e) {
        int32_t * slots = slot_map[il];
        const int32_t s = slots[e];
        if (s >= n_slots) {
            return;
        }
        slots[e]  = empty;
        key_of[s] = -1;
        n_filled--;

        // to the least recently used end of list 0, where victim() looks first
        unlink(s);
        prev[s] = -1;
        next[s] = head[0];
        if (head[0] >= 0) {
            prev[head[0]] = s;
        } else {
            tail[0] = s;
        }
        head[0] = s;
        list_of[s] = 0;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids in layer il, at the clock of layer il
    // advance: move the clock of layer il by n_tokens (false for a later loop pass over the same experts)
    // returns false if the ids select more distinct experts than there are slots
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, bool advance, std::vector<fill> & fills, size_t & n_hit) {
        fills.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        if (advance) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

// persistent threads for the disk reads of the cache misses, so that the SSD sees several reads at once
// run(n_jobs, fn) runs high-priority sync jobs on thread 0 and workers 1..n_threads-1, preempting low-priority prefetch
class moe_cache_io_pool {
public:
    explicit moe_cache_io_pool(int n_threads) {
        for (int i = 1; i < n_threads; ++i) {
            threads.emplace_back([this, i] { worker(i); });
        }
    }

    ~moe_cache_io_pool() {
        cancel_pref();
        wait_pref();
        {
            std::lock_guard<std::mutex> lock(mtx);
            stop = true;
        }
        cv_work.notify_all();
        for (auto & t : threads) {
            t.join();
        }
    }

    int n_threads() const { return (int) threads.size() + 1; }

    // launch low-priority background prefetch: wakes 1 worker for prep, wakes the rest only if >1 I/O jobs exist
    void start_pref(std::function<size_t()> prep_fn, std::function<void(size_t, int)> job_fn) {
        wait_pref();
        if (threads.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            pref_prep_fn = std::move(prep_fn);
            pref_job_fn  = std::move(job_fn);
            pref_n_jobs  = 0;
            pref_next.store(0, std::memory_order_relaxed);
            pref_ready.store(false, std::memory_order_relaxed);
            pref_cancel.store(false, std::memory_order_relaxed);
            pref_prep_pending = true;
            pref_busy         = 1;
            pref_active       = true;
        }
        cv_work.notify_one();
    }

    void cancel_pref() {
        pref_cancel.store(true, std::memory_order_relaxed);
    }

    bool is_pref_ready() const {
        return pref_ready.load(std::memory_order_acquire);
    }

    void wait_pref() {
        if (!pref_active) {
            return;
        }
        std::unique_lock<std::mutex> lock(mtx);
        cv_pref_done.wait(lock, [&] { return pref_busy == 0; });
        pref_prep_fn = nullptr;
        pref_job_fn  = nullptr;
        pref_active  = false;
    }

    // rethrows the first exception of a job, the jobs not started yet are skipped
    // starts immediately on thread 0 and preempts any background prefetch on workers
    void run(size_t n_jobs, const std::function<void(size_t, int)> & fn) {
        if (threads.empty() || n_jobs <= 1) {
            for (size_t j = 0; j < n_jobs; ++j) {
                fn(j, 0);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            sync_fn     = &fn;
            sync_n_jobs = n_jobs;
            sync_next.store(0, std::memory_order_relaxed);
            sync_error  = nullptr;
            sync_busy   = (int) threads.size();
            sync_active.store(true, std::memory_order_release);
            sync_gen++;
        }
        cv_work.notify_all();
        work_sync(0);
        std::exception_ptr err;
        {
            std::unique_lock<std::mutex> lock(mtx);
            cv_sync_done.wait(lock, [&] { return sync_busy == 0; });
            sync_active.store(false, std::memory_order_relaxed);
            sync_fn = nullptr;
            err     = sync_error;
        }
        if (err) {
            std::rethrow_exception(err);
        }
    }

private:
    void work_sync(int id) {
        for (size_t j = sync_next.fetch_add(1); j < sync_n_jobs; j = sync_next.fetch_add(1)) {
            try {
                (*sync_fn)(j, id);
            } catch (...) {
                std::lock_guard<std::mutex> lock(mtx);
                if (!sync_error) {
                    sync_error = std::current_exception();
                }
                sync_next = sync_n_jobs;
            }
        }
    }

    void work_pref_io(int id) {
        while (!pref_cancel.load(std::memory_order_relaxed) && !sync_active.load(std::memory_order_relaxed)) {
            const size_t j = pref_next.fetch_add(1);
            if (j >= pref_n_jobs) {
                break;
            }
            try {
                pref_job_fn(j, id);
            } catch (...) {
                pref_cancel.store(true, std::memory_order_relaxed);
                break;
            }
        }
    }

    void worker(int id) {
        uint64_t seen_sync    = 0;
        uint64_t seen_pref_io = 0;
        std::unique_lock<std::mutex> lock(mtx);
        while (true) {
            cv_work.wait(lock, [&] {
                return stop || sync_gen != seen_sync || pref_prep_pending ||
                       (pref_io_gen != seen_pref_io && id != pref_io_owner);
            });
            if (stop) {
                return;
            }
            if (sync_gen != seen_sync) {
                seen_sync = sync_gen;
                lock.unlock();
                work_sync(id);
                lock.lock();
                if (--sync_busy == 0) {
                    cv_sync_done.notify_one();
                }
                continue;
            }
            if (pref_prep_pending) {
                pref_prep_pending = false;
                lock.unlock();
                if (!pref_cancel.load(std::memory_order_relaxed) && !sync_active.load(std::memory_order_relaxed)) {
                    try {
                        pref_n_jobs = pref_prep_fn();
                    } catch (...) {
                        pref_n_jobs = 0;
                        pref_cancel.store(true, std::memory_order_relaxed);
                    }
                }
                pref_ready.store(true, std::memory_order_release);
                if (pref_n_jobs > 1 && threads.size() > 1 &&
                        !pref_cancel.load(std::memory_order_relaxed) && !sync_active.load(std::memory_order_relaxed)) {
                    lock.lock();
                    if (!pref_cancel.load(std::memory_order_relaxed) && !sync_active.load(std::memory_order_relaxed)) {
                        pref_io_owner = id;
                        pref_io_gen++;
                        seen_pref_io = pref_io_gen;
                        pref_busy   += (int) threads.size() - 1;
                        cv_work.notify_all();
                    }
                    lock.unlock();
                }
                if (pref_n_jobs > 0) {
                    work_pref_io(id);
                }
                lock.lock();
                if (--pref_busy == 0) {
                    cv_pref_done.notify_one();
                }
                continue;
            }
            if (pref_io_gen != seen_pref_io && id != pref_io_owner) {
                seen_pref_io = pref_io_gen;
                lock.unlock();
                work_pref_io(id);
                lock.lock();
                if (--pref_busy == 0) {
                    cv_pref_done.notify_one();
                }
            }
        }
    }

    std::vector<std::thread> threads;
    std::mutex               mtx;
    std::condition_variable  cv_work;
    std::condition_variable  cv_sync_done;
    std::condition_variable  cv_pref_done;

    const std::function<void(size_t, int)> * sync_fn = nullptr;
    size_t              sync_n_jobs = 0;
    std::atomic<size_t> sync_next   = 0;
    std::exception_ptr  sync_error;
    uint64_t            sync_gen    = 0;
    int                 sync_busy   = 0;
    std::atomic<bool>   sync_active = false;

    std::function<size_t()>          pref_prep_fn;
    std::function<void(size_t, int)> pref_job_fn;
    size_t              pref_n_jobs       = 0;
    std::atomic<size_t> pref_next         = 0;
    std::atomic<bool>   pref_ready        = false;
    std::atomic<bool>   pref_cancel       = false;
    bool                pref_prep_pending = false;
    uint64_t            pref_io_gen       = 0;
    int                 pref_io_owner     = -1;
    int                 pref_busy         = 0;
    bool                pref_active       = false;
    bool                stop              = false;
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
        size_t  pref_bytes   = 0; // bytes served from the async prefetch buffer
        int64_t read_us      = 0; // of the local reads
        size_t  n_used       = 0; // selected experts (with repeats) that the device computed
    };

    // a GPU with its own budget and banks, it caches the layers assigned to it
    // with the expert split it caches the experts it owns of every MoE layer
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        std::string name; // of the device, the stats at exit come after the backends are freed
        bool is_rpc = false;
        bool gate_safe = false; // the copy of a slot map uses plain memory copies only, so it can run while the split waits (see can_gate)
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
        moe_cache_lru lru;
    };

    // the cache of a layer on one device
    struct part {
        int32_t ig = -1;
        ggml_tensor * slot_map = nullptr; // I32 [1, n_expert] in host memory
        std::vector<int32_t> masked;      // expert split: the slot map as copied, -1 for the experts of the other devices
    };

    struct layer {
        int32_t owner = -1; // layer that owns the experts, its LRU keys and slot map data are used (a loop pass reuses the experts of an earlier layer)
        std::vector<part> parts;            // empty if the layer is not cached, one per device with the expert split (the home device last)
        std::vector<ggml_tensor *> experts; // expert tensors on disk, in the order of the banks
        int32_t next_part = 0;              // the part whose slot map is copied next, see copy()
    };

    // reads go through host buffers, the device banks are not host memory
    // each I/O thread has its own staging buffer of this size, or of the largest expert if larger
    static constexpr size_t staging_size = 8ull*1024*1024;
    static constexpr int    n_io_threads_default = 4;
    static constexpr int    max_pref_experts = 8;

    // a read of consecutive experts of one tensor into consecutive slots, or a copy from pref_mem when pref_src != nullptr
    struct read_job {
        const ggml_tensor * w;
        ggml_tensor *       bank;
        size_t              offs_src;
        size_t              offs_dst;
        size_t              size;
        const uint8_t *     pref_src;
    };

    struct pref_slot {
        int32_t expert = -1;
        std::atomic<uint32_t> tensors_done{0};
    };

    struct pref_job {
        const ggml_tensor * w;
        size_t              offs_src;
        size_t              size;
        int32_t             slot;
        int32_t             ie;
        size_t              dst_offs;
    };

    struct pending_pref {
        size_t  ie;
        int32_t expert;
        int32_t slot;
        int32_t pref_k;
    };

    const llama_model & model;
    int32_t n_expert_used;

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
    std::vector<moe_cache_lru::fill> fills;
    std::vector<read_job> jobs;
    std::vector<uint8_t *> staging; // [n_io_threads]
    size_t staging_thread_size = 0;
    ggml_backend_buffer_ptr staging_buf; // pinned memory of the device if it has a host buffer type (CUDA)
    std::vector<uint8_t> staging_mem;   // else plain memory (Metal)
    std::unique_ptr<moe_cache_io_pool> io_pool;
    std::mutex set_mtx; // the uploads to the banks, the backends do not promise concurrent set_tensor

    // speculative 1-layer-ahead CPU-predicted async prefetch (host buffer, never evicts LRU on false positives)
    struct pref_router_q8 {
        int64_t n_embd = 0;
        int32_t n_exp  = 0;
        std::vector<int8_t> w_q;       // [n_exp * n_embd]
        std::vector<float>  w_scale;   // [n_exp]
        // online affine drift calibration in router logit space: l_cal = gamma * l_raw + b
        float               gamma      = 0.5f;
        bool                calib_init = false;
        std::vector<float>  b;         // [n_exp]
        std::vector<float>  last_lraw; // [n_exp]
        bool                has_lraw   = false;
    };

    int   pref_max_experts = -1; // -1 = auto, 0 = off
    float pref_margin      = 0.10f;
    bool  pref_margin_set  = false;
    std::array<pref_slot, max_pref_experts> pref_slots;
    std::vector<pref_job>       pref_jobs;
    std::vector<pending_pref>   pref_pending;
    std::vector<uint8_t>        pref_mem;
    std::vector<pref_router_q8> pref_routers; // [n_layer] lazy int8 router copies for fast low-bandwidth CPU scoring
    size_t pref_expert_stride = 0;
    std::vector<size_t>       pref_tensor_offs;
    std::vector<float>        pref_res_buf;
    std::vector<float>        pref_cur_buf;
    int32_t                   pref_cur_layer = -1;
    std::vector<float>        pref_vec_buf;
    std::vector<float>        pref_cal_buf;
    std::vector<int8_t>       pref_vec_q8;
    std::vector<uint8_t>      pref_cached;
    std::vector<std::pair<float, int32_t>> pref_scores;
    int32_t pref_layer = -1;
    int32_t pref_count = 0;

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
            if (const char * env = getenv("LLAMA_LONGHAUL_PREFETCH"); env != nullptr && *env != '\0') {
                pref_max_experts = std::clamp(atoi(env), 0, max_pref_experts);
            }
            if (const char * env = getenv("LLAMA_LONGHAUL_PREF_MARGIN"); env != nullptr && *env != '\0') {
                pref_margin     = (float) atof(env);
                pref_margin_set = true;
            }
            io_pool = std::make_unique<moe_cache_io_pool>(n_io_threads);

            // pinned memory makes the uploads to a discrete GPU faster, the buffers are shared by all devices
            staging_thread_size = GGML_PAD(std::max(staging_size, max_expert_size), 64);
            uint8_t * base = nullptr;
            ggml_backend_buffer_type_t buft_staging = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(devices[groups[0].id].backend));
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
            for (int i = 0; i < n_io_threads; ++i) {
                staging.push_back(base + i*staging_thread_size);
            }

            open_server_files();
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
            LLAMA_LOG_INFO("llama_moe_cache: %10s LongHaul cache size = %8.2f MiB for %.2f MiB of experts on disk, %d I/O threads, %d tokens reserved per group%s\n",
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, io_pool ? io_pool->n_threads() : 0, d.n_ubatch_reserved,
                d.server_files.empty() ? "" : ", read by the server");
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

    ~impl() {
        cancel_prefetch();
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    void cancel_prefetch() {
        if (io_pool) {
            io_pool->cancel_pref();
            io_pool->wait_pref();
        }
        pref_layer = -1;
        pref_count = 0;
    }

    void ensure_pref_buf() {
        if (!pref_mem.empty()) {
            return;
        }
        size_t max_bytes = 0;
        for (const layer & l : layers) {
            size_t sum = 0;
            for (const ggml_tensor * w : l.experts) {
                if (w->nb[2] > SIZE_MAX - sum) {
                    return;
                }
                sum += w->nb[2];
            }
            max_bytes = std::max(max_bytes, sum);
        }
        if (max_bytes == 0 || max_bytes > (SIZE_MAX - 64) / max_pref_experts) {
            return;
        }
        pref_expert_stride = GGML_PAD(max_bytes, 64);
        pref_mem.resize(pref_expert_stride * max_pref_experts);
    }

    // fast int8 router scoring on CPU (ARM NEON dotprod when available)
    static void score_router_q8(const pref_router_q8 & rq, const float * x_vec, std::vector<int8_t> & x_q8, float * out_logits) {
        const int64_t n_embd = rq.n_embd;
        const int32_t n_exp  = rq.n_exp;
        x_q8.resize((size_t) n_embd);

        float x_amax = 0.0f;
        for (int64_t j = 0; j < n_embd; ++j) {
            x_amax = std::max(x_amax, std::fabs(x_vec[j]));
        }
        const float x_scale = x_amax > 0.0f ? x_amax / 127.0f : 0.0f;
        const float x_inv   = x_scale > 0.0f ? 1.0f / x_scale : 0.0f;
        for (int64_t j = 0; j < n_embd; ++j) {
            x_q8[j] = (int8_t) std::clamp((int) std::lround(x_vec[j] * x_inv), -127, 127);
        }
        const int8_t * xq = x_q8.data();

        for (int32_t e = 0; e < n_exp; ++e) {
            const int8_t * wq = rq.w_q.data() + (size_t) e * (size_t) n_embd;
            int32_t acc = 0;
            int64_t j = 0;
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
            int32x4_t v0 = vdupq_n_s32(0);
            int32x4_t v1 = vdupq_n_s32(0);
            int32x4_t v2 = vdupq_n_s32(0);
            int32x4_t v3 = vdupq_n_s32(0);
            for (; j + 63 < n_embd; j += 64) {
                v0 = vdotq_s32(v0, vld1q_s8(wq + j +  0), vld1q_s8(xq + j +  0));
                v1 = vdotq_s32(v1, vld1q_s8(wq + j + 16), vld1q_s8(xq + j + 16));
                v2 = vdotq_s32(v2, vld1q_s8(wq + j + 32), vld1q_s8(xq + j + 32));
                v3 = vdotq_s32(v3, vld1q_s8(wq + j + 48), vld1q_s8(xq + j + 48));
            }
            acc = vaddvq_s32(vaddq_s32(vaddq_s32(v0, v1), vaddq_s32(v2, v3)));
#endif
            for (; j < n_embd; ++j) {
                acc += (int32_t) wq[j] * (int32_t) xq[j];
            }
            out_logits[e] = (float) acc * rq.w_scale[e] * x_scale;
        }
    }

    // update online affine drift calibration in router logit space from true router input x_true
    static void update_pref_calib(pref_router_q8 & rq, const float * x_true, std::vector<int8_t> & x_q8, std::vector<float> & l_true) {
        if (!rq.has_lraw || (int32_t) rq.last_lraw.size() != rq.n_exp || rq.w_q.empty()) {
            return;
        }
        const int32_t n_exp = rq.n_exp;
        l_true.resize((size_t) n_exp);
        score_router_q8(rq, x_true, x_q8, l_true.data());

        const float * l_raw = rq.last_lraw.data();
        double mr = 0.0, mt = 0.0;
        for (int32_t e = 0; e < n_exp; ++e) {
            mr += l_raw[e];
            mt += l_true[e];
        }
        mr /= (double) n_exp;
        mt /= (double) n_exp;
        double cov = 0.0, var = 0.0;
        for (int32_t e = 0; e < n_exp; ++e) {
            const double dr = l_raw[e] - mr;
            const double dt = l_true[e] - mt;
            cov += dr * dt;
            var += dr * dr;
        }
        const float alpha = 0.12f;
        const float g_obs = var > 1e-6 ? std::clamp((float) (cov / var), 0.1f, 1.5f) : 0.5f;
        rq.gamma = rq.calib_init ? (1.0f - alpha) * rq.gamma + alpha * g_obs : g_obs;
        rq.b.resize((size_t) n_exp);
        const float g = rq.gamma;
        if (!rq.calib_init) {
            for (int32_t e = 0; e < n_exp; ++e) {
                rq.b[e] = l_true[e] - g * l_raw[e];
            }
            rq.calib_init = true;
        } else {
            const float keep = 1.0f - alpha;
            for (int32_t e = 0; e < n_exp; ++e) {
                rq.b[e] = keep * rq.b[e] + alpha * (l_true[e] - g * l_raw[e]);
            }
        }
        rq.has_lraw = false;
    }

    // locate an already-computed residual input in the split graph to predict the next layer's experts on CPU
    void maybe_start_prefetch(int32_t il, ggml_cgraph * graph, int64_t n_tokens) {
        const int32_t next_il = il + 1;
        if (pref_max_experts == 0 || split_expert || n_tokens <= 0 || n_tokens > 8 || !io_pool || io_pool->n_threads() <= 1) {
            return;
        }

        // check whether a tensor was produced before this split (so its data is valid right now)
        const int n_nodes = ggml_graph_n_nodes(graph);
        auto is_from_earlier_split = [&](const ggml_tensor * t, int before_idx) -> bool {
            if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
                return false;
            }
            const ggml_tensor * base = t->view_src ? t->view_src : t;
            for (int i = 0; i < before_idx; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (!ggml_is_view(node) && (node == base || node->view_src == base)) {
                    return false;
                }
            }
            return true;
        };

        // grab current layer's true router input (src[1] of first MUL_MAT_ID) for causal online drift calibration
        pref_cur_layer = -1;
        if (n_tokens == 1 && il >= 0 && il < (int32_t) pref_routers.size() && pref_routers[il].has_lraw) {
            const int64_t cur_embd = pref_routers[il].n_embd;
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_MUL_MAT_ID && node->src[1] &&
                        node->src[1]->ne[0] == cur_embd &&
                        node->src[1]->ne[1] == 1 &&
                        node->src[1]->ne[2] == 1 &&
                        is_from_earlier_split(node->src[1], i)) {
                    pref_cur_buf.resize((size_t) cur_embd);
                    ggml_backend_tensor_get(node->src[1], pref_cur_buf.data(), 0, (size_t) cur_embd * sizeof(float));
                    pref_cur_layer = il;
                    break;
                }
            }
        }

        if (next_il < 0 || next_il >= (int32_t) layers.size() || layers[next_il].parts.empty()) {
            if (pref_cur_layer == il) {
                update_pref_calib(pref_routers[il], pref_cur_buf.data(), pref_vec_q8, pref_cal_buf);
                pref_cur_layer = -1;
            }
            return;
        }
        const layer & nl = layers[next_il];
        if (nl.experts.empty() || nl.experts.size() > 32) {
            return;
        }
        const group  & ng = groups[nl.parts[0].ig];
        const device & nd = devices[ng.id];
        if (!nd.gate_safe) {
            return;
        }

        const llama_layer & next_ml = model.layers[next_il];
        const ggml_tensor * w_router = next_ml.ffn_gate_inp;
        if (!w_router || w_router->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_router) || w_router->data == nullptr) {
            return;
        }
        const int64_t n_embd = w_router->ne[0];
        const int32_t n_exp  = ng.lru.n_expert;
        if (w_router->ne[1] != n_exp || n_embd <= 0) {
            return;
        }

        const ggml_tensor * pred_in = nullptr;
        const ggml_tensor * w_norm  = nullptr;
        int64_t hc = 1;

        // HC architectures (e.g. qwen4exp): post-attention res_hc [n_embd, hc, nt] is src[1] of the first DSV4_HC_POST
        if (next_ml.hc_ffn_norm && next_ml.hc_ffn_norm->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(next_ml.hc_ffn_norm) && next_ml.hc_ffn_norm->data != nullptr &&
                next_ml.hc_ffn_norm->ne[0] == n_embd && next_ml.hc_ffn_norm->ne[1] > 1) {
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_DSV4_HC_POST && node->src[1] &&
                        node->src[1]->ne[0] == n_embd &&
                        node->src[1]->ne[1] == next_ml.hc_ffn_norm->ne[1] &&
                        node->src[1]->ne[2] == n_tokens &&
                        is_from_earlier_split(node->src[1], i)) {
                    pred_in = node->src[1];
                    w_norm  = next_ml.hc_ffn_norm;
                    hc      = pred_in->ne[1];
                    break;
                }
            }
        }

        // generic MoE fallback: cur [n_embd, 1, nt] is src[1] of the first MUL_MAT_ID
        if (!pred_in) {
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node->op == GGML_OP_MUL_MAT_ID && node->src[1] &&
                        node->src[1]->ne[0] == n_embd &&
                        node->src[1]->ne[1] == 1 &&
                        node->src[1]->ne[2] == n_tokens &&
                        is_from_earlier_split(node->src[1], i)) {
                    pred_in = node->src[1];
                    hc      = 1;
                    break;
                }
            }
        }
        if (!pred_in) {
            return;
        }

        ensure_pref_buf();
        if (pref_mem.empty()) {
            return;
        }

        // copy the tiny residual (32 KiB for nt=1) and snapshot cache occupancy before returning to open the GPU gate
        const size_t n_floats = (size_t) n_embd * (size_t) hc * (size_t) n_tokens;
        pref_res_buf.resize(n_floats);
        ggml_backend_tensor_get(pred_in, pref_res_buf.data(), 0, n_floats * sizeof(float));

        const int32_t * nslots = ng.lru.slot_map[nl.owner];
        pref_cached.resize(n_exp);
        for (int32_t e = 0; e < n_exp; ++e) {
            pref_cached[e] = nslots[e] < ng.lru.n_slots ? 1 : 0;
        }

        pref_tensor_offs.resize(nl.experts.size());
        size_t off = 0;
        for (size_t ie = 0; ie < nl.experts.size(); ++ie) {
            pref_tensor_offs[ie] = off;
            off += nl.experts[ie]->nb[2];
        }

        pref_layer = next_il;
        pref_count = 0;
        const float eps = model.hparams.f_norm_rms_eps;
        const float * w_router_ptr = (const float *) w_router->data;
        const float * w_norm_ptr   = w_norm ? (const float *) w_norm->data : nullptr;

        // lazily quantize this layer's router once to int8 (4x smaller DRAM traffic, ARM dotprod)
        if (pref_routers.size() != layers.size()) {
            pref_routers.resize(layers.size());
        }
        pref_router_q8 & rq = pref_routers[next_il];
        if (rq.w_q.empty()) {
            rq.n_embd = n_embd;
            rq.n_exp  = n_exp;
            rq.w_q.resize((size_t) n_exp * (size_t) n_embd);
            rq.w_scale.resize((size_t) n_exp);
            for (int32_t e = 0; e < n_exp; ++e) {
                const float * wr = w_router_ptr + (size_t) e * (size_t) n_embd;
                float amax = 0.0f;
                for (int64_t j = 0; j < n_embd; ++j) {
                    amax = std::max(amax, std::fabs(wr[j]));
                }
                const float sc = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv_sc = sc > 0.0f ? 1.0f / sc : 0.0f;
                rq.w_scale[e] = sc;
                int8_t * dst_q = rq.w_q.data() + (size_t) e * (size_t) n_embd;
                for (int64_t j = 0; j < n_embd; ++j) {
                    dst_q[j] = (int8_t) std::clamp((int) std::lround(wr[j] * inv_sc), -127, 127);
                }
            }
        }

        const double cache_frac = (ng.n_owners > 0 && nd.n_owned > 0)
            ? (double) ng.n_slots / ((double) ng.n_owners * (double) nd.n_owned)
            : 0.0;
        const int32_t max_lim = pref_max_experts > 0 ? pref_max_experts : (rq.calib_init ? 3 : (cache_frac >= 0.10 ? 2 : 3));
        const float   margin  = pref_margin_set ? pref_margin : (rq.calib_init ? 0.02f : pref_margin);
        const int32_t cal_il  = pref_cur_layer;

        io_pool->start_pref(
            [this, cal_il, next_il, n_embd, hc, n_tokens, n_exp, eps, max_lim, margin, w_norm_ptr]() -> size_t {
                if (cal_il >= 0 && cal_il < (int32_t) pref_routers.size()) {
                    update_pref_calib(pref_routers[cal_il], pref_cur_buf.data(), pref_vec_q8, pref_cal_buf);
                }

                const layer & nl = layers[next_il];
                pref_router_q8 & rq = pref_routers[next_il];
                pref_vec_buf.resize((size_t) n_embd);
                pref_cal_buf.resize((size_t) n_exp);
                pref_scores.resize((size_t) n_exp);

                int32_t n_cand = 0;
                const int32_t k_top   = std::min(n_exp, n_expert_used);
                const int32_t k_sort  = std::min(n_exp, k_top + 1);
                const float   inv_hc  = 1.0f / (float) hc;

                for (int64_t t = 0; t < n_tokens && n_cand < max_lim; ++t) {
                    const float * x_tok = pref_res_buf.data() + (size_t) t * (size_t) hc * (size_t) n_embd;
                    const float * x_raw = x_tok;
                    if (w_norm_ptr != nullptr) {
                        std::fill(pref_vec_buf.begin(), pref_vec_buf.end(), 0.0f);
                        for (int64_t s = 0; s < hc; ++s) {
                            const float * xs = x_tok + (size_t) s * (size_t) n_embd;
                            const float * ws = w_norm_ptr + (size_t) s * (size_t) n_embd;
                            float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
                            int64_t j = 0;
                            for (; j + 3 < n_embd; j += 4) {
                                ss0 += xs[j + 0] * xs[j + 0];
                                ss1 += xs[j + 1] * xs[j + 1];
                                ss2 += xs[j + 2] * xs[j + 2];
                                ss3 += xs[j + 3] * xs[j + 3];
                            }
                            float ss = (ss0 + ss1) + (ss2 + ss3);
                            for (; j < n_embd; ++j) {
                                ss += xs[j] * xs[j];
                            }
                            const float inv = inv_hc / std::sqrt(ss / (float) n_embd + eps);
                            for (int64_t i = 0; i < n_embd; ++i) {
                                pref_vec_buf[i] += xs[i] * inv * ws[i];
                            }
                        }
                        x_raw = pref_vec_buf.data();
                    }

                    score_router_q8(rq, x_raw, pref_vec_q8, pref_cal_buf.data());

                    if (n_tokens == 1) {
                        rq.last_lraw.assign(pref_cal_buf.data(), pref_cal_buf.data() + n_exp);
                        rq.has_lraw = true;
                    }

                    if (rq.calib_init && (int32_t) rq.b.size() == n_exp) {
                        const float g = rq.gamma;
                        const float * b = rq.b.data();
                        for (int32_t e = 0; e < n_exp; ++e) {
                            pref_scores[e] = { g * pref_cal_buf[e] + b[e], e };
                        }
                    } else {
                        for (int32_t e = 0; e < n_exp; ++e) {
                            pref_scores[e] = { pref_cal_buf[e], e };
                        }
                    }

                    std::partial_sort(pref_scores.begin(), pref_scores.begin() + k_sort, pref_scores.end(),
                            [](const auto & a, const auto & b) { return a.first > b.first; });
                    const float cutoff = (k_sort > k_top ? pref_scores[k_top].first : -INFINITY) + margin;

                    for (int32_t p = 0; p < k_top && n_cand < max_lim; ++p) {
                        if (margin > 0.0f && pref_scores[p].first < cutoff) {
                            break;
                        }
                        const int32_t e = pref_scores[p].second;
                        if (pref_cached[e]) {
                            continue;
                        }
                        bool dup = false;
                        for (int32_t k = 0; k < n_cand; ++k) {
                            if (pref_slots[k].expert == e) {
                                dup = true;
                                break;
                            }
                        }
                        if (dup) {
                            continue;
                        }
                        pref_slots[n_cand].expert = e;
                        pref_slots[n_cand].tensors_done.store(0, std::memory_order_relaxed);
                        n_cand++;
                    }
                }

                pref_jobs.clear();
                for (int32_t k = 0; k < n_cand; ++k) {
                    const int32_t e = pref_slots[k].expert;
                    for (size_t ie = 0; ie < nl.experts.size(); ++ie) {
                        const ggml_tensor * w = nl.experts[ie];
                        const size_t expert_size = w->nb[2];
                        pref_jobs.push_back({ w, (size_t) e * expert_size, expert_size, k, (int32_t) ie, (size_t) k * pref_expert_stride + pref_tensor_offs[ie] });
                    }
                }
                pref_count = n_cand;
                return pref_jobs.size();
            },
            [this](size_t j, int) {
                const pref_job & pj = pref_jobs[j];
                model.longhaul_read(pj.w, pref_mem.data() + pj.dst_offs, pj.offs_src, pj.size);
                pref_slots[pj.slot].tensors_done.fetch_or(1u << pj.ie, std::memory_order_release);
            });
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
        device & d = devices[g.id];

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

        size_t n_hit = 0;
        if (!g.lru.plan(l.owner, ids_d, n_ids_d, ids_n_tokens, il == l.owner, fills, n_hit)) {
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

        // cancel any speculative prefetch without blocking yet so thread 0 starts unpredicted misses immediately
        const int64_t t_start_us = ggml_time_us();
        io_pool->cancel_pref();

        const bool have_pref = (pref_layer == il && io_pool->is_pref_ready() && pref_count > 0 && !fills.empty());
        auto find_pref_k = [&](int32_t expert) -> int32_t {
            if (!have_pref) {
                return -1;
            }
            for (int32_t k = 0; k < pref_count; ++k) {
                if (pref_slots[k].expert == expert) {
                    return k;
                }
            }
            return -1;
        };

        auto run_jobs = [&](const std::vector<read_job> & batch) {
            if (batch.empty()) {
                return;
            }
            if (d.gate_safe) {
                io_pool->run(batch.size(), [&](size_t j, int) {
                    const read_job & job = batch[j];
                    uint8_t * dst_ptr = (uint8_t *) job.bank->data + job.offs_dst;
                    if (job.pref_src != nullptr) {
                        memcpy(dst_ptr, job.pref_src, job.size);
                    } else {
                        model.longhaul_read(job.w, dst_ptr, job.offs_src, job.size);
                    }
                });
            } else {
                io_pool->run(batch.size(), [&](size_t j, int thread) {
                    const read_job & job = batch[j];
                    const uint8_t * src_ptr = job.pref_src;
                    if (src_ptr == nullptr) {
                        uint8_t * buf = staging[thread];
                        model.longhaul_read(job.w, buf, job.offs_src, job.size);
                        src_ptr = buf;
                    }
                    std::lock_guard<std::mutex> lock(set_mtx);
                    ggml_backend_tensor_set(job.bank, src_ptr, job.offs_dst, job.size);
                });
            }
        };

        // read the missing experts from the model files, consecutive experts going to consecutive slots are read together
        size_t bytes = 0;
        size_t pref_hit_bytes = 0;
        jobs.clear();
        pref_pending.clear();
        for (size_t ie = 0; ie < l.experts.size(); ++ie) {
            const ggml_tensor * w    = l.experts[ie];
            ggml_tensor       * bank = g.banks[ie];
            const size_t expert_size = w->nb[2];
            const size_t max_run     = d.gate_safe ? fills.size() : std::max<size_t>(1, staging_thread_size/expert_size);
            for (size_t i = 0; i < fills.size();) {
                const int32_t pk = find_pref_k(fills[i].expert);
                if (pk >= 0) {
                    if (pref_slots[pk].tensors_done.load(std::memory_order_acquire) & (1u << ie)) {
                        const uint8_t * src_ptr = pref_mem.data() + (size_t) pk * pref_expert_stride + pref_tensor_offs[ie];
                        jobs.push_back({ w, bank, 0, fills[i].slot * expert_size, expert_size, src_ptr });
                        bytes          += expert_size;
                        pref_hit_bytes += expert_size;
                    } else {
                        pref_pending.push_back({ ie, fills[i].expert, fills[i].slot, pk });
                    }
                    i++;
                    continue;
                }
                size_t n = 1;
                while (i + n < fills.size() && n < max_run &&
                        fills[i + n].expert == fills[i].expert + (int32_t) n &&
                        fills[i + n].slot == fills[i].slot + (int32_t) n &&
                        find_pref_k(fills[i + n].expert) < 0) {
                    n++;
                }
                jobs.push_back({ w, bank, fills[i].expert*expert_size, fills[i].slot*expert_size, n*expert_size, nullptr });
                bytes += n*expert_size;
                i += n;
            }
        }

        // start unpredicted reads + ready prefetch copies immediately while finishing workers join
        run_jobs(jobs);
        io_pool->wait_pref();

        // reclaim any predicted tensors that completed while run_jobs ran, and read any that were canceled before starting
        if (!pref_pending.empty()) {
            jobs.clear();
            for (const pending_pref & pp : pref_pending) {
                const ggml_tensor * w    = l.experts[pp.ie];
                ggml_tensor       * bank = g.banks[pp.ie];
                const size_t expert_size = w->nb[2];
                if (pref_slots[pp.pref_k].tensors_done.load(std::memory_order_acquire) & (1u << pp.ie)) {
                    const uint8_t * src_ptr = pref_mem.data() + (size_t) pp.pref_k * pref_expert_stride + pref_tensor_offs[pp.ie];
                    jobs.push_back({ w, bank, 0, pp.slot * expert_size, expert_size, src_ptr });
                    pref_hit_bytes += expert_size;
                } else {
                    jobs.push_back({ w, bank, (size_t) pp.expert * expert_size, (size_t) pp.slot * expert_size, expert_size, nullptr });
                }
                bytes += expert_size;
            }
            run_jobs(jobs);
        }
        pref_layer = -1;
        pref_count = 0;

        const int64_t t_read_us = ggml_time_us() - t_start_us;
        st.bytes        += bytes;
        st.pref_bytes   += pref_hit_bytes;
        st.read_us      += t_read_us;
        d.st.bytes      += bytes;
        d.st.pref_bytes += pref_hit_bytes;
        d.st.read_us    += t_read_us;

        // the first part synchronized the backend, the later parts can run while it computes
        if (ip == 0) {
            ggml_backend_tensor_set(dst, map, 0, ggml_nbytes(p.slot_map));
            maybe_start_prefetch(il, graph, ids_n_tokens);
        } else {
            // the next copy synchronizes the backend before it changes the slot map again
            ggml_backend_tensor_set_async(backend, dst, map, 0, ggml_nbytes(p.slot_map));
        }

        return true;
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
        cancel_prefetch();
        for (auto & rq : pref_routers) {
            rq.has_lraw = false;
        }
        pref_cur_layer = -1;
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
                const moe_cache_lru & lru = groups[p->ig].lru;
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
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            const double mib       = st.bytes/1024.0/1024.0;
            const double mib_local = (st.bytes - st.bytes_server)/1024.0/1024.0;
            const double mib_pref  = st.pref_bytes/1024.0/1024.0;
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu, hit rate = %.2f%%, read = %.2f MiB, local %.2f MiB in %.2f s (%.1f MiB/s)%s\n",
                name, st.hits, st.misses, 100.0*st.hits/n, mib, mib_local, st.read_us/1e6, st.read_us > 0 ? mib_local/(st.read_us/1e6) : 0.0,
                st.pref_bytes > 0 ? format(", prefetched %.2f MiB (%.1f%%)", mib_pref, mib_local > 0 ? 100.0*mib_pref/mib_local : 0.0).c_str() : "");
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
    if (pimpl->buf_host) {
        size_t pref_router_bytes = 0;
        for (const auto & rq : pimpl->pref_routers) {
            pref_router_bytes += rq.w_q.size() + rq.w_scale.size() * sizeof(float);
        }
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size + pimpl->staging_mem.size() + pimpl->pref_mem.size() + pref_router_bytes;
    }
    if (pimpl->staging_buf) {
        res[ggml_backend_buffer_get_type(pimpl->staging_buf.get())] += ggml_backend_buffer_get_size(pimpl->staging_buf.get());
    }
    return res;
}
