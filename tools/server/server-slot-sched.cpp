#include "server-slot-sched.h"

#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

void server_prompt::prune_checkpoints(int id_task, int32_t max_checkpoints, int32_t min_step) {
    if (max_checkpoints <= 0) {
        checkpoints.clear();
        return;
    }

    // evict checkpoints within min_step of an earlier one, unless created by the current task
    int64_t last = -1;
    for (auto it = checkpoints.begin();
            checkpoints.size() + 1 >= (size_t) max_checkpoints &&
            it != checkpoints.end(); ) {
        const auto & cur = **it;
        if (cur.id_task != id_task && last >= 0 && cur.n_tokens <= last + min_step) {
            it = checkpoints.erase(it);
            continue;
        }
        last = cur.n_tokens;
        ++it;
    }

    while (checkpoints.size() >= (size_t) max_checkpoints) {
        // pin the first checkpoint (system + tools) when more than one slot is configured
        auto it_evict = checkpoints.begin();
        if (max_checkpoints > 1 && checkpoints.size() > 1) {
            ++it_evict;
        }
        checkpoints.erase(it_evict);
    }
}

//
// server_prompt_cache
//

namespace {

static constexpr uint32_t PCACHE_MAGIC   = 0x4843504c; // "LPCH"
static constexpr uint32_t PCACHE_VERSION = 1;
static constexpr uint32_t PCACHE_MAX_MODEL_KEY   = 4096;
static constexpr uint32_t PCACHE_MAX_LORA        = 256;
static constexpr uint32_t PCACHE_MAX_CHECKPOINTS = 4096;

static bool pcache_read(std::ifstream & ifs, void * dst, size_t n, size_t file_size, size_t & n_read) {
    if (n > file_size - n_read) {
        return false;
    }
    if (n > 0 && !ifs.read(reinterpret_cast<char *>(dst), n)) {
        return false;
    }
    n_read += n;
    return true;
}

static bool pcache_read_str(std::ifstream & ifs, std::string & out, size_t max_len, size_t file_size, size_t & n_read) {
    uint32_t len = 0;
    if (!pcache_read(ifs, &len, sizeof(len), file_size, n_read) || len > max_len || len > file_size - n_read) {
        return false;
    }
    out.resize(len);
    return pcache_read(ifs, out.data(), len, file_size, n_read);
}

template <typename Buf>
static bool pcache_read_buf(std::ifstream & ifs, Buf & buf, size_t file_size, size_t & n_read) {
    uint64_t len = 0;
    if (!pcache_read(ifs, &len, sizeof(len), file_size, n_read) || len > file_size - n_read) {
        return false;
    }
    buf.resize(len);
    return pcache_read(ifs, buf.data(), len, file_size, n_read);
}

static void pcache_write(std::ofstream & ofs, const void * src, size_t n) {
    if (n > 0) {
        ofs.write(reinterpret_cast<const char *>(src), n);
    }
}

static void pcache_write_str(std::ofstream & ofs, const std::string & s) {
    const uint32_t len = (uint32_t) s.size();
    pcache_write(ofs, &len, sizeof(len));
    pcache_write(ofs, s.data(), len);
}

template <typename Buf>
static void pcache_write_buf(std::ofstream & ofs, const Buf & buf) {
    const uint64_t len = buf.size();
    pcache_write(ofs, &len, sizeof(len));
    pcache_write(ofs, buf.data(), len);
}

static bool disk_lora_equal(
        const std::vector<common_adapter_lora_info> & l1,
        const std::vector<common_adapter_lora_info> & l2) {
    if (l1.size() != l2.size()) {
        return false;
    }
    for (size_t i = 0; i < l1.size(); ++i) {
        if (l1[i].path != l2[i].path || l1[i].scale != l2[i].scale) {
            return false;
        }
    }
    return true;
}

static bool disk_lora_should_clear(
        const std::vector<common_adapter_lora_info> & current,
        const std::vector<common_adapter_lora_info> & next) {
    if (disk_lora_equal(current, next)) {
        return false;
    }
    return (
        !(lora_get_enabled_ids(current).empty() || lora_all_alora(current)) ||
        !lora_all_alora(next));
}

} // namespace

server_prompt_cache::~server_prompt_cache() {
    flush_to_disk();
}

void server_prompt_cache::init_disk(const std::string & dir, int32_t limit_disk_mib, const std::string & model_key) {
    disk_entries.clear();
    disk_enabled = false;
    disk_dir.clear();
    disk_model_key = model_key;

    if (dir.empty() || limit_disk_mib == 0) {
        return;
    }

    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        SRV_WRN("failed to create prompt cache disk dir '%s': %s\n", dir.c_str(), ec.message().c_str());
        return;
    }

    disk_dir        = dir;
    limit_disk_size = limit_disk_mib < 0 ? 0 : 1024ull * 1024ull * (size_t) limit_disk_mib;
    disk_enabled    = true;

    struct scanned_file {
        std::filesystem::file_time_type mtime;
        server_prompt_cache_disk_entry  entry;
    };
    std::vector<scanned_file> found;

    for (const auto & de : std::filesystem::directory_iterator(disk_dir, ec)) {
        if (ec) {
            break;
        }
        if (!de.is_regular_file() || de.path().extension() != ".pcache") {
            continue;
        }
        const std::string path = de.path().string();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            continue;
        }
        const size_t file_size = (size_t) ifs.tellg();
        if (!ifs.seekg(0)) {
            continue;
        }

        size_t n_read = 0;
        uint32_t magic = 0;
        uint32_t version = 0;
        if (!pcache_read(ifs, &magic, sizeof(magic), file_size, n_read) || magic != PCACHE_MAGIC ||
            !pcache_read(ifs, &version, sizeof(version), file_size, n_read) || version != PCACHE_VERSION) {
            continue;
        }

        std::string file_model_key;
        if (!pcache_read_str(ifs, file_model_key, PCACHE_MAX_MODEL_KEY, file_size, n_read)) {
            continue;
        }
        if (file_model_key != disk_model_key) {
            continue;
        }

        uint8_t has_mtmd = 0;
        std::vector<char> tok_bytes;
        if (!pcache_read(ifs, &has_mtmd, sizeof(has_mtmd), file_size, n_read) ||
            !pcache_read_buf(ifs, tok_bytes, file_size, n_read) ||
            tok_bytes.size() % sizeof(llama_token) != 0) {
            continue;
        }

        llama_tokens packed(tok_bytes.size() / sizeof(llama_token));
        if (!tok_bytes.empty()) {
            std::memcpy(packed.data(), tok_bytes.data(), tok_bytes.size());
        }

        server_tokens tokens;
        try {
            tokens = server_tokens::deserialize(packed, has_mtmd != 0);
        } catch (const std::exception &) {
            continue;
        }
        if (tokens.empty()) {
            continue;
        }

        uint32_t n_lora = 0;
        if (!pcache_read(ifs, &n_lora, sizeof(n_lora), file_size, n_read) || n_lora > PCACHE_MAX_LORA) {
            continue;
        }
        std::vector<common_adapter_lora_info> lora(n_lora);
        bool lora_ok = true;
        for (uint32_t i = 0; i < n_lora; ++i) {
            lora[i].ptr = nullptr;
            if (!pcache_read_str(ifs, lora[i].path, PCACHE_MAX_MODEL_KEY, file_size, n_read) ||
                !pcache_read(ifs, &lora[i].scale, sizeof(lora[i].scale), file_size, n_read) ||
                !pcache_read_str(ifs, lora[i].task_name, PCACHE_MAX_MODEL_KEY, file_size, n_read) ||
                !pcache_read_str(ifs, lora[i].prompt_prefix, PCACHE_MAX_MODEL_KEY, file_size, n_read)) {
                lora_ok = false;
                break;
            }
        }
        if (!lora_ok) {
            continue;
        }

        server_prompt_cache_disk_entry entry;
        entry.tokens         = std::move(tokens);
        entry.lora           = std::move(lora);
        entry.filepath       = path;
        entry.file_size      = file_size;
        entry.payload_offset = n_read;

        std::error_code tec;
        const auto mtime = de.last_write_time(tec);
        found.push_back({ mtime, std::move(entry) });
    }

    // oldest first so LRU eviction removes oldest files first
    std::sort(found.begin(), found.end(), [](const scanned_file & a, const scanned_file & b) {
        return a.mtime < b.mtime;
    });
    for (auto & item : found) {
        disk_entries.push_back(std::move(item.entry));
    }

    evict_disk_to_limit(0);

    SRV_INF("prompt cache disk tier enabled at '%s' (%zu cached entry(s), %.2f MiB, limit %s)\n",
            disk_dir.c_str(), disk_entries.size(), disk_size() / (1024.0 * 1024.0),
            limit_disk_size == 0 ? "unlimited" : (std::to_string(limit_disk_size / (1024 * 1024)) + " MiB").c_str());
}

void server_prompt_cache::flush_to_disk() {
    if (!disk_enabled) {
        return;
    }
    while (!states.empty()) {
        spill_state_to_disk(states.front());
        states.pop_front();
    }
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::disk_size() const {
    size_t res = 0;
    for (const auto & entry : disk_entries) {
        res += entry.file_size;
    }
    return res;
}

void server_prompt_cache::remove_disk_entry(std::list<server_prompt_cache_disk_entry>::iterator it) {
    std::error_code ec;
    std::filesystem::remove(it->filepath, ec);
    disk_entries.erase(it);
}

void server_prompt_cache::evict_disk_to_limit(size_t extra_bytes) {
    if (limit_disk_size == 0) {
        return;
    }
    while (!disk_entries.empty() && disk_size() + extra_bytes > limit_disk_size) {
        SRV_TRC(" - evicting oldest disk prompt cache entry '%s' (%.3f MiB)\n",
                disk_entries.front().filepath.c_str(), disk_entries.front().file_size / (1024.0 * 1024.0));
        remove_disk_entry(disk_entries.begin());
    }
}

bool server_prompt_cache::spill_state_to_disk(const server_prompt_cache_state & state) {
    if (!disk_enabled || state.prompt.tokens.empty()) {
        return false;
    }

    const size_t est_size = state.size();
    if (limit_disk_size > 0 && est_size > limit_disk_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds disk cache limit %.3f MiB, skipping spill\n",
                est_size / (1024.0 * 1024.0), limit_disk_size / (1024.0 * 1024.0));
        return false;
    }

    // skip if an existing disk entry already contains this prompt
    for (const auto & de : disk_entries) {
        const int cur_lcp = de.tokens.get_common_prefix(state.prompt.tokens);
        if (cur_lcp == (int) state.prompt.tokens.size() && disk_lora_equal(de.lora, state.prompt.lora)) {
            return true;
        }
    }

    // remove obsolete disk entries fully contained in this prompt
    for (auto it = disk_entries.begin(); it != disk_entries.end();) {
        const int len = it->tokens.get_common_prefix(state.prompt.tokens);
        if (len == (int) it->tokens.size() && disk_lora_equal(it->lora, state.prompt.lora)) {
            auto to_rm = it++;
            remove_disk_entry(to_rm);
        } else {
            ++it;
        }
    }

    const std::vector<char> tok_bytes = state.prompt.tokens.serialize();

    // derive deterministic content-addressed filename from model key, tokens, and lora config
    std::string key_buf = disk_model_key;
    key_buf.push_back('\0');
    key_buf.append(tok_bytes.data(), tok_bytes.size());
    for (const auto & l : state.prompt.lora) {
        key_buf.append(l.path);
        key_buf.append(reinterpret_cast<const char *>(&l.scale), sizeof(l.scale));
    }
    const std::string hex = hash_sha256_hex(key_buf.data(), key_buf.size());
    const std::filesystem::path final_path = std::filesystem::path(disk_dir) / (hex + ".pcache");
    const std::filesystem::path tmp_path   = std::filesystem::path(disk_dir) / (hex + ".pcache.tmp");

    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        SRV_WRN(" - failed to open disk prompt cache file '%s'\n", tmp_path.string().c_str());
        return false;
    }

    const uint32_t magic   = PCACHE_MAGIC;
    const uint32_t version = PCACHE_VERSION;
    const uint8_t  has_mtmd = state.prompt.tokens.has_mtmd ? 1 : 0;
    const uint32_t n_lora  = (uint32_t) std::min<size_t>(state.prompt.lora.size(), PCACHE_MAX_LORA);

    pcache_write(ofs, &magic, sizeof(magic));
    pcache_write(ofs, &version, sizeof(version));
    pcache_write_str(ofs, disk_model_key);
    pcache_write(ofs, &has_mtmd, sizeof(has_mtmd));
    pcache_write_buf(ofs, tok_bytes);
    pcache_write(ofs, &n_lora, sizeof(n_lora));
    for (uint32_t i = 0; i < n_lora; ++i) {
        pcache_write_str(ofs, state.prompt.lora[i].path);
        pcache_write(ofs, &state.prompt.lora[i].scale, sizeof(state.prompt.lora[i].scale));
        pcache_write_str(ofs, state.prompt.lora[i].task_name);
        pcache_write_str(ofs, state.prompt.lora[i].prompt_prefix);
    }

    const size_t payload_offset = (size_t) ofs.tellp();

    pcache_write_buf(ofs, state.data.main);
    pcache_write_buf(ofs, state.data.drft);

    const uint32_t n_ckpts = (uint32_t) std::min<size_t>(state.prompt.checkpoints.size(), PCACHE_MAX_CHECKPOINTS);
    pcache_write(ofs, &n_ckpts, sizeof(n_ckpts));
    uint32_t ckpt_i = 0;
    for (const auto & ckpt : state.prompt.checkpoints) {
        if (ckpt_i++ >= n_ckpts) {
            break;
        }
        const auto & cur = *ckpt;
        pcache_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens));
        pcache_write(ofs, &cur.pos_min,  sizeof(cur.pos_min));
        pcache_write(ofs, &cur.pos_max,  sizeof(cur.pos_max));
        pcache_write_buf(ofs, cur.data_tgt);
        pcache_write_buf(ofs, cur.data_dft);
        pcache_write_buf(ofs, cur.data_spec);
    }

    ofs.flush();
    const size_t file_size = ofs ? (size_t) ofs.tellp() : 0;
    const bool ok = (bool) ofs;
    ofs.close();

    std::error_code ec;
    if (!ok || file_size == 0) {
        std::filesystem::remove(tmp_path, ec);
        SRV_WRN(" - failed to write disk prompt cache file '%s'\n", final_path.string().c_str());
        return false;
    }

    evict_disk_to_limit(file_size);

    std::filesystem::rename(tmp_path, final_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        SRV_WRN(" - failed to commit disk prompt cache file '%s': %s\n", final_path.string().c_str(), ec.message().c_str());
        return false;
    }

    server_prompt_cache_disk_entry entry;
    entry.tokens         = state.prompt.tokens.clone();
    entry.lora           = state.prompt.lora;
    entry.filepath       = final_path.string();
    entry.file_size      = file_size;
    entry.payload_offset = payload_offset;
    disk_entries.push_back(std::move(entry));

    SRV_TRC(" - spilled prompt cache entry (%zu tokens, %.3f MiB) to '%s'\n",
            state.prompt.tokens.size(), file_size / (1024.0 * 1024.0), final_path.string().c_str());
    return true;
}

bool server_prompt_cache::read_disk_entry(const server_prompt_cache_disk_entry & entry, server_prompt_cache_state & out) const {
    std::ifstream ifs(entry.filepath, std::ios::binary | std::ios::ate);
    if (!ifs) {
        return false;
    }
    const size_t file_size = (size_t) ifs.tellg();
    if (file_size < entry.payload_offset || !ifs.seekg(entry.payload_offset)) {
        return false;
    }

    size_t n_read = entry.payload_offset;
    if (!pcache_read_buf(ifs, out.data.main, file_size, n_read) ||
        !pcache_read_buf(ifs, out.data.drft, file_size, n_read)) {
        return false;
    }

    uint32_t n_ckpts = 0;
    if (!pcache_read(ifs, &n_ckpts, sizeof(n_ckpts), file_size, n_read) || n_ckpts > PCACHE_MAX_CHECKPOINTS) {
        return false;
    }

    out.prompt.tokens = entry.tokens.clone();
    out.prompt.lora   = entry.lora;
    out.prompt.checkpoints.clear();

    for (uint32_t i = 0; i < n_ckpts; ++i) {
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;
        cur.id_task = -1;
        if (!pcache_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), file_size, n_read) ||
            !pcache_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  file_size, n_read) ||
            !pcache_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  file_size, n_read) ||
            !pcache_read_buf(ifs, cur.data_tgt,  file_size, n_read) ||
            !pcache_read_buf(ifs, cur.data_dft,  file_size, n_read) ||
            !pcache_read_buf(ifs, cur.data_spec, file_size, n_read)) {
            return false;
        }
        out.prompt.checkpoints.push_back(std::move(ckpt));
    }

    return true;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache (unless disk tier can hold it)
    const bool can_spill = disk_enabled && (limit_disk_size == 0 || state_size_new <= limit_disk_size);
    if (!can_spill && (ram_disabled || (limit_size > 0 && state_size_new > limit_size))) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            spill_state_to_disk(states.front());
            states.pop_front();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

std::list<server_prompt_cache_disk_entry>::const_iterator server_prompt_cache::find_better_disk(
        const server_prompt & prompt,
        const server_tokens & tokens_new,
        const std::vector<common_adapter_lora_info> & lora_new,
        int & lcp,
        float & f_keep_out,
        float & f_sim_out) const {
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size();
    float f_sim_best  = float(lcp) / tokens_new.size();

    auto it_best = disk_entries.cend();

    for (auto it = disk_entries.cbegin(); it != disk_entries.cend(); ++it) {
        if (disk_lora_should_clear(it->lora, lora_new)) {
            continue;
        }

        const int lcp_cur = it->tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;
            it_best     = it;
        }
    }

    f_keep_out = f_keep_best;
    f_sim_out  = f_sim_best;
    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }

    float f_keep = 0.0f;
    float f_sim  = 0.0f;
    return find_better_disk(prompt, tokens_new, lora_new, lcp, f_keep, f_sim) != disk_entries.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_ram = 0;
    const auto it_found_ram = find_better(prompt, tokens_new, lora_new, lcp_ram);

    int lcp_disk = 0;
    float f_keep_disk = -1.0f;
    float f_sim_disk  = -1.0f;
    const auto it_found_disk = find_better_disk(prompt, tokens_new, lora_new, lcp_disk, f_keep_disk, f_sim_disk);

    bool use_disk = false;
    if (it_found_disk != disk_entries.cend()) {
        if (it_found_ram == states.cend()) {
            use_disk = true;
        } else {
            const float f_keep_ram = float(lcp_ram) / it_found_ram->prompt.tokens.size();
            const float f_sim_ram  = float(lcp_ram) / tokens_new.size();
            if (f_keep_disk > f_keep_ram && f_sim_disk > f_sim_ram) {
                use_disk = true;
            }
        }
    }

    if (use_disk) {
        const auto it_disk = disk_entries.erase(it_found_disk, it_found_disk);
        const int64_t t_start = ggml_time_us();

        server_prompt_cache_state loaded;
        if (!read_disk_entry(*it_disk, loaded)) {
            SRV_WRN("failed to read disk prompt cache entry '%s', removing\n", it_disk->filepath.c_str());
            remove_disk_entry(it_disk);
            return false;
        }

        {
            const auto & data = loaded.data.main;
            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore disk prompt state with size %zu\n", size);
                remove_disk_entry(it_disk);
                return false;
            }
        }

        if (!loaded.data.drft.empty()) {
            GGML_ASSERT(ctx_dft);
            const auto & data = loaded.data.drft;
            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_WRN("failed to restore disk draft prompt state with size %zu\n", size);
                remove_disk_entry(it_disk);
                return false;
            }
        }

        // restore runtime lora pointers from the matching incoming lora config
        loaded.prompt.lora = lora_new;

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        if (lcp_disk == (int) loaded.prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(loaded.prompt);
        remove_disk_entry(it_disk);

        SRV_INF("slot %d: disk prompt cache restore (%d tokens) took %.2f ms\n",
                id_slot, lcp_disk, (ggml_time_us() - t_start) / 1000.0);
        return true;
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found_ram, it_found_ram);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_ram == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (ram_disabled) {
        while (!states.empty()) {
            spill_state_to_disk(states.front());
            states.pop_front();
        }
        return;
    }

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            spill_state_to_disk(states.front());
            states.pop_front();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            spill_state_to_disk(states.front());
            states.pop_front();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
