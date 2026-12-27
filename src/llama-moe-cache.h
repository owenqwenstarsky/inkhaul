#pragma once

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

struct llama_model;
struct llm_graph_context;

// ClassLRU: one LRU list per frequency class, plus one ephemeral list (index n_class) for prefill fills
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each decode slot is in the LRU list of its class as of its last use
// victim priority: unused slot -> LRU unselected ephemeral slot -> max age/2^class across CRF lists
struct llama_moe_cache_lru {
    static constexpr int     n_class              = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr int     ephemeral_list       = n_class;
    static constexpr int     n_lists              = n_class + 1;
    static constexpr float   crf_half_life        = 128.0f; // tokens
    static constexpr int64_t prefill_token_thold  = 8;      // ubatches with more tokens use the ephemeral prefill tier

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class plus ephemeral_list, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_lists];
    int32_t tail[n_lists];
    std::vector<int8_t>  list_of; // [n_slots] list of the slot (0..n_class-1 or ephemeral_list)
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] decode tokens seen by the layer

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
        for (int c = 0; c < n_lists; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        n_filled = 0;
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
        list_of[s] = (int8_t) c;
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
        // 1. unused slots always live at the head of list 0
        if (head[0] >= 0 && key_of[head[0]] < 0) {
            return head[0];
        }

        // 2. least recently used unselected ephemeral prefill slot
        const int32_t eph = candidate(ephemeral_list, il);
        if (eph >= 0) {
            return eph;
        }

        // 3. CRF lists (0..n_class - 1)
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s;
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

        const bool is_prefill = n_tokens > prefill_token_thold;
        int32_t * slots = slot_map[il];

        misses.clear();
        if (!is_prefill) {
            // decode: update CRF of all selected experts and promote hits (including from ephemeral_list)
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
        } else {
            // prefill: leave decode CRF scores and clock untouched; refresh recency only for ephemeral hits
            for (int32_t e : uniq) {
                if (slots[e] < n_slots) {
                    if (list_of[slots[e]] == ephemeral_list) {
                        move(slots[e], ephemeral_list);
                    }
                    n_hit++;
                } else {
                    misses.push_back(e);
                }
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
            move(s, is_prefill ? ephemeral_list : class_of(key));
            fills.push_back({ e, s });
        }
        if (advance && !is_prefill) {
            clock[il] += n_tokens;
        }
        return true;
    }
};

// the experts of a MoE layer, as llm_graph_context::build_moe_ffn passes them to the MoE cache
struct llama_moe_cache_layer {
    int32_t       il;
    ggml_tensor * up_exps;
    ggml_tensor * gate_exps;
    ggml_tensor * down_exps;
    ggml_tensor * gate_up_exps;
};

// LLAMA_LONGHAUL_PRELOAD: true if all experts of a group can stay in the cache, so that its layers need no lookup
// remote: the device is not local, traced: LLAMA_MOE_CACHE_TRACE records the lookups
inline bool llama_moe_cache_can_preload(bool enabled, bool remote, bool split, bool traced, int32_t n_slots, int32_t n_owners, int32_t n_expert) {
    return enabled && !remote && !split && !traced && n_owners > 0 && n_expert > 0 && (int64_t) n_slots >= (int64_t) n_owners*n_expert;
}

// the first slot of each layer of a preloaded group, owners[i] is the layer that owns the experts of layer i of the group
// each owner gets n_expert consecutive slots, a loop pass shares the slots of its owner
inline std::vector<int32_t> llama_moe_cache_preload_slots(const std::vector<int32_t> & owners, int32_t n_expert) {
    std::vector<int32_t> res;
    std::map<int32_t, int32_t> first;
    for (const int32_t owner : owners) {
        res.push_back(first.emplace(owner, (int32_t) first.size()*n_expert).first->second);
    }
    return res;
}

// n_slots slots of a bank from slot first, the slot after them is in the bank too because some kernels read past the last expert
inline ggml_tensor * llama_moe_cache_view(ggml_context * ctx, ggml_tensor * bank, int32_t first, int32_t n_slots) {
    GGML_ASSERT(first >= 0 && n_slots > 0 && (int64_t) first + n_slots < bank->ne[2]);
    return ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], n_slots, bank->nb[1], bank->nb[2], first*bank->nb[2]);
}

// the ubatches of n_ids selected experts that count as prompt processing
inline bool llama_moe_cache_is_large(size_t n_ids, int32_t n_expert_used) {
    return n_ids > (size_t) llama_moe_cache_lru::prefill_token_thold*n_expert_used;
}

// LLAMA_LONGHAUL_ASYNC_UPLOAD: true if the uploads of n_jobs reads overlap with the reads, n_jobs_pf of them are guessed experts
// ready: the group is on the device of the asynchronous uploads; one read of a small ubatch has nothing to overlap with
inline bool llama_moe_cache_use_async(bool ready, bool is_large, size_t n_jobs, size_t n_jobs_pf) {
    return ready && n_jobs_pf == 0 && (is_large || n_jobs > 1);
}

// host buffers of the reads that go to a bank with an upload, each I/O thread uses its own
// with events, a thread alternates its buffers and an event per buffer tells when the device has read it
struct llama_moe_cache_staging {
    std::vector<uint8_t *>            bufs;                // [n_threads*n_bufs_per_thread]
    int                               n_bufs_per_thread = 1;
    std::vector<ggml_backend_event_t> events;              // [bufs.size()], empty without asynchronous uploads
    std::vector<uint8_t>              inflight;            // [bufs.size()]
    std::vector<uint8_t>              parity;              // [n_threads]
    std::mutex                        mtx;                 // the backends do not promise concurrent set_tensor

    // read(buf) fills a buffer, the bank has the data when this returns
    template <typename F>
    void upload(ggml_tensor * bank, size_t offs, size_t size, int thread, F && read) {
        uint8_t * buf = bufs[thread*n_bufs_per_thread];
        read(buf);
        std::lock_guard<std::mutex> lock(mtx);
        ggml_backend_tensor_set(bank, buf, offs, size);
    }

    // the bank has the data after drain()
    template <typename F>
    void upload_async(ggml_backend_t backend, ggml_tensor * bank, size_t offs, size_t size, int thread, F && read) {
        const int i = thread*n_bufs_per_thread + parity[thread];
        parity[thread] = (parity[thread] + 1) % n_bufs_per_thread;
        wait(i);
        read(bufs[i]);
        std::lock_guard<std::mutex> lock(mtx);
        ggml_backend_tensor_set_async(backend, bank, bufs[i], offs, size);
        ggml_backend_event_record(events[i], backend);
        inflight[i] = 1;
    }

    void wait(int i) {
        if (inflight[i]) {
            ggml_backend_event_synchronize(events[i]);
            inflight[i] = 0;
        }
    }

    // not while a thread uploads
    void drain() {
        for (size_t i = 0; i < inflight.size(); ++i) {
            wait((int) i);
        }
    }

    // drains at the end of a scope, also when a read throws
    struct drain_guard {
        llama_moe_cache_staging * staging; // nullptr: nothing to drain
        ~drain_guard() {
            if (staging != nullptr) {
                staging->drain();
            }
        }
    };
};

// the part of a lookup on one device
struct llama_moe_cache_part {
    int32_t       dev   = -1;      // the device of the cache, see llama_moe_cache::backend, -1 if the layer does not read the cache
    ggml_tensor * slots = nullptr; // [n_expert_used, n_tokens] slots of the selected experts, -1 for the experts of other devices (expert split)
                                   // nullptr if the experts are preloaded, the cached experts are then in the order of the ids
    ggml_tensor * ids      = nullptr; // [n_expert_used, n_tokens] the selected experts, if the backend can use them to group the rows of a deep bank
    int32_t       n_expert = 0;       // of ids
};

// the matmul of the experts in the cache (see llama_moe_cache::get_experts) that ids select
inline ggml_tensor * llama_moe_cache_mul_mat_id(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * cur, ggml_tensor * ids, const llama_moe_cache_part & part) {
    ggml_tensor * res = ggml_mul_mat_id(ctx, experts, cur, part.slots != nullptr ? part.slots : ids);
    if (part.slots != nullptr && part.ids != nullptr) {
        // hint of ggml_mul_mat_id: the numbers of the selected slots
        res->src[3]       = part.ids;
        res->op_params[4] = part.n_expert;
    }
    return res;
}

// the lookup of the selected experts of a layer in the MoE cache, see llama_moe_cache::build_lookup
struct llama_moe_cache_lookup {
    int32_t il = -1;
    std::vector<llama_moe_cache_part> parts; // empty if the layer does not read the cache, one per device with the expert split (the home device last)
};

// LongHaul: keeps recently and repeatedly used experts in a device buffer, the experts stay on disk (see TENSOR_LONGHAUL)
// each layer has a slot map in host memory: when the scheduler copies it to the device, the copy callback reads the missing experts from the model file
class llama_moe_cache {
public:
    // backends are all the backends of the context, each layer is cached on the GPU of the layer
    // with LLAMA_SPLIT_MODE_EXPERT the experts of every layer are split over the GPUs by the expert shares (see llama_model_params::tensor_split)
    // size is the total budget of the devices without a size in sizes ([n_devices] of the model, 0 = none, may be empty)
    llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts,
            size_t size, const std::vector<size_t> & sizes);
    ~llama_moe_cache();

    // the experts of w in the cache of device dev, nullptr if not cached there
    ggml_tensor * get_experts(const ggml_tensor * w, int32_t dev) const;

    // the backend of device dev of the cache
    ggml_backend_t backend(int32_t dev) const;

    // expert split: the backend of the layers, which adds the outputs of the devices; nullptr without the expert split
    ggml_backend_t home() const;

    // the largest ubatch whose selected experts always fit in the cache, INT64_MAX if any ubatch fits
    int64_t max_ubatch() const;

    // the lookup of the selected experts in the cache, built after the expert input and before the expert matmuls
    // the expert matmuls then read the cache with the slots in place of the expert ids, or with the ids if the layer is preloaded
    // returns no parts if the layer is not cached
    llama_moe_cache_lookup build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer, ggml_tensor * selected_experts) const;

    // aborts if device dev cannot compute op, an expert matmul that reads the cached experts of w
    void check_op(const ggml_tensor * w, const ggml_tensor * op, int32_t dev) const;

    // call before each graph compute: with the expert split, moves experts between the devices toward the target shares
    void begin_graph();

    // ggml_backend_sched gate callback: true if the copy of slot map src can run while its split waits in the queue of the backend
    bool can_gate(const ggml_tensor * src) const;

    // ggml_backend_sched copy callback, returns false if src is not a slot map
    // gated: the split waits in the queue of the backend, so the backend must not be synchronized (see ggml_backend_sched_copy_gated)
    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, bool gated);

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    llama_perf_moe_cache_data get_stats() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_moe_cache_ptr = std::unique_ptr<llama_moe_cache>;

// LongHaul RAM store: a copy of all experts on disk in host memory (llama_model_params::longhaul_ram)
// the expert caches fill their misses from it with uploads instead of disk reads
class llama_moe_store {
public:
    // reads all of tensors from the model files into host memory, pinned if a device of the model has a host buffer type (CUDA)
    // throws if the available RAM cannot hold them with some headroom
    // no_alloc: checks the size and sets dummy buffers, so the memory use can still be measured
    llama_moe_store(const llama_model & model, const std::vector<ggml_tensor *> & tensors, bool no_alloc);
    ~llama_moe_store();

    // the copy of w in the store, nullptr if none
    ggml_tensor * get(const ggml_tensor * w) const;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};
