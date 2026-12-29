#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#ifdef __linux__
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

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

//
// server_prompt_cache (Tier-2 RAM + Tier-3 NVMe Disk)
//

namespace {

constexpr uint64_t DISK_CACHE_MAGIC           = 0x4C434B5643414348ULL; // "LCKVCACH"
constexpr uint32_t DISK_CACHE_VERSION         = 2u;
constexpr int      PARTIAL_HIT_MIN_TOKENS_RAM = 512;
constexpr int      PARTIAL_HIT_MIN_GAIN_RAM   = 256;
constexpr int      DISK_CACHE_MIN_HIT_TOKENS  = 256;
constexpr int      PARTIAL_HIT_MIN_TOKENS_DSK = 1024;
constexpr int      PARTIAL_HIT_MIN_GAIN_DSK   = 512;
constexpr uint32_t DISK_CACHE_FLAG_HAS_MTMD   = 1u << 0;
constexpr uint32_t DISK_CACHE_FLAG_HAS_DFT    = 1u << 1;
constexpr size_t   DISK_CACHE_IO_BUF_BYTES    = 4u * 1024u * 1024u;
constexpr size_t   DISK_CACHE_CHUNK_BYTES     = 64u * 1024u * 1024u;
constexpr size_t   DISK_CACHE_MAX_PENDING     = 8ull * 1024ull * 1024ull * 1024ull;

struct disk_cache_header {
    uint64_t magic;
    uint32_t version;
    uint32_t flags;
    uint64_t entry_id;
    int64_t  last_used_us;
    uint64_t tokens_bytes;
    uint64_t main_bytes;
    uint64_t drft_bytes;
    uint32_t n_checkpoints;
    uint32_t reserved;
};

struct disk_ckpt_header {
    int64_t  n_tokens;
    int32_t  pos_min;
    int32_t  pos_max;
    uint64_t tgt_bytes;
    uint64_t dft_bytes;
    uint64_t spec_bytes;
};

static int64_t disk_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

static bool write_all(FILE * fp, const void * data, size_t nbytes) {
    const uint8_t * ptr = static_cast<const uint8_t *>(data);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(DISK_CACHE_CHUNK_BYTES, nbytes - done);
        if (std::fwrite(ptr + done, 1, chunk, fp) != chunk) {
            return false;
        }
        done += chunk;
    }
    return true;
}

#ifdef __linux__
static bool pread_all(int fd, void * data, size_t nbytes, off_t offset) {
    uint8_t * ptr = static_cast<uint8_t *>(data);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(DISK_CACHE_CHUNK_BYTES, nbytes - done);
        const ssize_t r = ::pread(fd, ptr + done, chunk, offset + (off_t) done);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) {
                continue;
            }
            return false;
        }
        done += (size_t) r;
    }
    return true;
}

static bool pread_parallel(int fd, uint8_t * dst, size_t nbytes, off_t offset, int n_threads) {
    if (nbytes == 0) {
        return true;
    }
    if (n_threads <= 1 || nbytes < 16u * 1024u * 1024u) {
        return pread_all(fd, dst, nbytes, offset);
    }
    const size_t stride = ((nbytes + (size_t) n_threads - 1) / (size_t) n_threads + 4095u) & ~size_t(4095u);
    std::vector<std::future<bool>> futs;
    futs.reserve((size_t) n_threads);
    for (int t = 0; t < n_threads; ++t) {
        const size_t pos = (size_t) t * stride;
        if (pos >= nbytes) {
            break;
        }
        const size_t len = std::min(stride, nbytes - pos);
        futs.push_back(std::async(std::launch::async, [=]() {
            return pread_all(fd, dst + pos, len, offset + (off_t) pos);
        }));
    }
    bool ok = true;
    for (auto & f : futs) {
        if (!f.get()) {
            ok = false;
        }
    }
    return ok;
}

struct disk_ckpt_desc {
    disk_ckpt_header ch {};
    off_t            tgt_off  = 0;
    off_t            dft_off  = 0;
    off_t            spec_off = 0;
};
#endif

static bool read_all(FILE * fp, void * data, size_t nbytes) {
    uint8_t * ptr = static_cast<uint8_t *>(data);
    size_t done = 0;
    while (done < nbytes) {
        const size_t chunk = std::min<size_t>(DISK_CACHE_CHUNK_BYTES, nbytes - done);
        if (std::fread(ptr + done, 1, chunk, fp) != chunk) {
            return false;
        }
        done += chunk;
    }
    return true;
}

static std::string disk_entry_filepath(const std::string & dir, uint64_t id) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%016llx.kvcache", (unsigned long long) id);
    return (std::filesystem::path(dir) / buf).string();
}

static bool lora_is_empty(const std::vector<common_adapter_lora_info> & lora) {
    return lora_get_enabled_ids(lora).empty();
}

} // anonymous namespace

server_prompt_cache::~server_prompt_cache() {
    stop_disk_writer(ggml_time_ms() + 5000);
    if (disk_cfg.enabled && !disk_cfg.persist) {
        std::error_code ec;
        for (const auto & entry : disk_entries) {
            std::filesystem::remove(entry.filepath, ec);
        }
    }
}

void server_prompt_cache::ensure_bg_worker() {
    if (!disk_writer_thread.joinable()) {
        disk_stop = false;
        disk_writer_thread = std::thread(&server_prompt_cache::disk_writer_loop, this);
    }
}

void server_prompt_cache::enqueue_unlinks(std::vector<std::string> && paths) {
    if (paths.empty()) {
        return;
    }
    ensure_bg_worker();
    bool fallback_sync = false;
    {
        std::lock_guard<std::mutex> lk(disk_mu);
        if (disk_stop) {
            fallback_sync = true;
        } else {
            for (auto & p : paths) {
                disk_unlink_queue.push_back(std::move(p));
            }
        }
    }
    if (fallback_sync) {
        std::error_code ec;
        for (const auto & p : paths) {
            std::filesystem::remove(p, ec);
        }
    } else {
        disk_cv.notify_one();
    }
}

void server_prompt_cache::defer_free(std::shared_ptr<server_prompt_data> data) {
    if (!data || data->size() < (4ull << 20)) {
        return;
    }
    ensure_bg_worker();
    {
        std::lock_guard<std::mutex> lk(disk_mu);
        if (disk_stop) {
            return;
        }
        reclaim_data_queue.push_back(std::move(data));
    }
    disk_cv.notify_one();
}

void server_prompt_cache::defer_free(std::shared_ptr<const common_prompt_checkpoint> ckpt) {
    if (!ckpt || ckpt->size() < (4ull << 20)) {
        return;
    }
    ensure_bg_worker();
    {
        std::lock_guard<std::mutex> lk(disk_mu);
        if (disk_stop) {
            return;
        }
        reclaim_ckpt_queue.push_back(std::move(ckpt));
    }
    disk_cv.notify_one();
}

bool server_prompt_cache::contains_prompt(const server_prompt & prompt) const {
    for (const auto & st : states) {
        const int cur_lcp_len = st.prompt.tokens.get_common_prefix(prompt.tokens);
        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(st.prompt.lora, prompt.lora)) {
            return true;
        }
    }
    return false;
}

void server_prompt_cache::init_disk(const server_prompt_disk_config & cfg) {
    if (!cfg.enabled || cfg.dir.empty()) {
        return;
    }

    std::error_code ec;
    std::filesystem::create_directories(cfg.dir, ec);
    if (ec) {
        SRV_ERR("Tier-3 disk prompt cache disabled: failed to create directory %s: %s\n",
                cfg.dir.c_str(), ec.message().c_str());
        return;
    }

    disk_cfg = cfg;
    disk_entries.clear();
    disk_total_bytes = 0;
    disk_next_id = 1;

    const int64_t t_start = ggml_time_us();
    size_t removed_stale = 0;
    std::vector<server_prompt_disk_entry> scanned;

    for (const auto & de : std::filesystem::directory_iterator(disk_cfg.dir, ec)) {
        if (!de.is_regular_file()) {
            continue;
        }
        const auto & p = de.path();
        const std::string ext = p.extension().string();
        if (ext == ".tmp") {
            std::filesystem::remove(p, ec);
            removed_stale++;
            continue;
        }
        if (ext != ".kvcache") {
            continue;
        }
        if (!disk_cfg.persist) {
            std::filesystem::remove(p, ec);
            removed_stale++;
            continue;
        }

        const size_t fsize = (size_t) de.file_size(ec);
        if (ec || fsize < sizeof(disk_cache_header)) {
            std::filesystem::remove(p, ec);
            removed_stale++;
            continue;
        }

        FILE * fp = std::fopen(p.string().c_str(), "rb");
        if (!fp) {
            continue;
        }

        disk_cache_header hdr {};
        bool ok = read_all(fp, &hdr, sizeof(hdr));
        const bool hdr_has_mtmd = (hdr.flags & DISK_CACHE_FLAG_HAS_MTMD) != 0;
        const bool hdr_has_dft  = (hdr.flags & DISK_CACHE_FLAG_HAS_DFT)  != 0;
        if (ok) {
            const uint64_t min_bytes = sizeof(disk_cache_header) + hdr.tokens_bytes + hdr.main_bytes + hdr.drft_bytes;
            if (hdr.magic != DISK_CACHE_MAGIC ||
                hdr.version != DISK_CACHE_VERSION ||
                hdr_has_mtmd != disk_cfg.has_mtmd ||
                hdr_has_dft != disk_cfg.has_dft ||
                hdr.tokens_bytes == 0 ||
                (hdr.tokens_bytes % sizeof(llama_token)) != 0 ||
                hdr.tokens_bytes > 256ull * 1024ull * 1024ull ||
                hdr.main_bytes == 0 ||
                fsize < min_bytes) {
                ok = false;
            }
        }

        server_tokens toks;
        std::vector<int64_t> ckpt_offs;
        if (ok) {
            llama_tokens packed(hdr.tokens_bytes / sizeof(llama_token));
            if (read_all(fp, packed.data(), hdr.tokens_bytes)) {
                try {
                    toks = server_tokens::deserialize(packed, disk_cfg.has_mtmd);
                    if (toks.empty()) {
                        ok = false;
                    }
                } catch (...) {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        if (ok && hdr.n_checkpoints > 0) {
            if (hdr.n_checkpoints > 4096) {
                ok = false;
            } else {
                ckpt_offs.resize(hdr.n_checkpoints);
                if (!read_all(fp, ckpt_offs.data(), ckpt_offs.size() * sizeof(int64_t))) {
                    ok = false;
                }
            }
        }
        std::fclose(fp);

        if (!ok) {
            std::filesystem::remove(p, ec);
            removed_stale++;
            continue;
        }

        server_prompt_disk_entry entry;
        entry.id            = hdr.entry_id;
        entry.filepath      = p.string();
        entry.tokens        = std::move(toks);
        entry.ckpt_n_tokens = std::move(ckpt_offs);
        entry.file_size     = fsize;
        entry.est_size     = fsize;
        entry.last_used_us = hdr.last_used_us;
        entry.pending      = false;
        scanned.push_back(std::move(entry));
        if (hdr.entry_id >= disk_next_id) {
            disk_next_id = hdr.entry_id + 1;
        }
    }

    std::sort(scanned.begin(), scanned.end(), [](const server_prompt_disk_entry & a, const server_prompt_disk_entry & b) {
        return a.last_used_us < b.last_used_us;
    });

    for (auto & e : scanned) {
        disk_total_bytes += e.file_size;
        disk_entries.push_back(std::move(e));
    }

    // enforce disk quota if it shrank since last run
    if (disk_cfg.limit_bytes > 0) {
        while (!disk_entries.empty() && disk_total_bytes > disk_cfg.limit_bytes) {
            std::filesystem::remove(disk_entries.front().filepath, ec);
            disk_total_bytes -= disk_entries.front().file_size;
            disk_entries.pop_front();
        }
    }

    ensure_bg_worker();

    SRV_INF("Tier-3 disk prompt cache initialized at %s (limit: %.1f MiB, persist: %s, restored: %zu entries / %.1f MiB in %.1f ms, cleaned: %zu)\n",
            disk_cfg.dir.c_str(),
            disk_cfg.limit_bytes / (1024.0 * 1024.0),
            disk_cfg.persist ? "on" : "off",
            disk_entries.size(),
            disk_total_bytes / (1024.0 * 1024.0),
            (ggml_time_us() - t_start) / 1000.0,
            removed_stale);
}

void server_prompt_cache::stop_disk_writer(int64_t deadline_ms) {
    if (!disk_writer_thread.joinable()) {
        return;
    }
    {
        std::lock_guard<std::mutex> lk(disk_mu);
        disk_stop = true;
        // if past deadline, drop unstarted queued writes so shutdown stays responsive
        if (ggml_time_ms() >= deadline_ms && !disk_write_queue.empty()) {
            for (const auto & job : disk_write_queue) {
                for (auto it = disk_entries.begin(); it != disk_entries.end(); ++it) {
                    if (it->id == job.id) {
                        disk_entries.erase(it);
                        break;
                    }
                }
            }
            disk_write_queue.clear();
            disk_pending_bytes = 0;
        }
    }
    disk_cv.notify_all();
    disk_writer_thread.join();
}

void server_prompt_cache::flush_to_disk(int64_t budget_ms) {
    if (!disk_cfg.enabled) {
        return;
    }

    const int64_t t_start    = ggml_time_us();
    const int64_t t_deadline = ggml_time_ms() + std::max<int64_t>(1000, budget_ms);

    // drain background writer thread first
    stop_disk_writer(t_deadline);

    if (!disk_cfg.persist) {
        return;
    }

    size_t n_flushed = 0;
    size_t bytes_flushed = 0;
    std::error_code ec;

    // write RAM states MRU-first (back to front) within shutdown time budget
    while (!states.empty()) {
        if (ggml_time_ms() >= t_deadline) {
            SRV_WRN("Tier-3 disk prompt cache flush reached time budget (%lld ms), %zu RAM entries skipped\n",
                    (long long) budget_ms, states.size());
            break;
        }

        server_prompt_cache_state st = std::move(states.back());
        states.pop_back();

        if (st.prompt.tokens.empty() || !lora_is_empty(st.prompt.lora)) {
            continue;
        }

        const size_t est_bytes = st.size();
        if (disk_cfg.limit_bytes > 0 && est_bytes > disk_cfg.limit_bytes) {
            continue;
        }

        // skip if already fully contained in an existing disk entry
        bool already_present = false;
        for (const auto & de : disk_entries) {
            if (!de.obsolete && !de.failed && !de.pending) {
                if (de.tokens.get_common_prefix(st.prompt.tokens) == st.prompt.tokens.size()) {
                    already_present = true;
                    break;
                }
            }
        }
        if (already_present) {
            continue;
        }

        // prune any existing disk entry that is a strict prefix of this longer state
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
            if (!it->pending && it->tokens.get_common_prefix(st.prompt.tokens) == it->tokens.size()) {
                std::filesystem::remove(it->filepath, ec);
                disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                it = disk_entries.erase(it);
            } else {
                ++it;
            }
        }

        if (disk_cfg.limit_bytes > 0) {
            while (!disk_entries.empty() && disk_total_bytes + est_bytes > disk_cfg.limit_bytes) {
                std::filesystem::remove(disk_entries.front().filepath, ec);
                disk_total_bytes = disk_total_bytes >= disk_entries.front().file_size ? (disk_total_bytes - disk_entries.front().file_size) : 0;
                disk_entries.pop_front();
            }
        }

        const uint64_t id = disk_next_id++;
        const int64_t now_us = disk_now_us();
        const std::string filepath = disk_entry_filepath(disk_cfg.dir, id);
        size_t written_bytes = 0;

        if (write_disk_file(filepath, id, now_us, st, written_bytes)) {
            server_prompt_disk_entry entry;
            entry.id           = id;
            entry.filepath     = filepath;
            entry.tokens       = std::move(st.prompt.tokens);
            entry.ckpt_n_tokens.reserve(st.prompt.checkpoints.size());
            for (const auto & ckpt : st.prompt.checkpoints) {
                entry.ckpt_n_tokens.push_back(ckpt->n_tokens);
            }
            entry.file_size    = written_bytes;
            entry.est_size     = written_bytes;
            entry.last_used_us = now_us;
            entry.pending      = false;
            disk_entries.push_back(std::move(entry));
            disk_total_bytes += written_bytes;
            n_flushed++;
            bytes_flushed += written_bytes;
        }
    }

    states.clear();

    SRV_INF("Tier-3 disk prompt cache flushed %zu entries (%.1f MiB) in %.1f ms (disk total: %zu entries, %.1f MiB, hits: %llu, spills: %llu)\n",
            n_flushed,
            bytes_flushed / (1024.0 * 1024.0),
            (ggml_time_us() - t_start) / 1000.0,
            disk_entries.size(),
            disk_total_bytes / (1024.0 * 1024.0),
            (unsigned long long) disk_hits,
            (unsigned long long) disk_spills);
}

void server_prompt_cache::disk_writer_loop() {
    while (true) {
        server_prompt_disk_write_job job;
        bool has_job = false;
        bool skip_obsolete = false;
        std::vector<std::string> pending_unlinks;
        std::vector<std::shared_ptr<server_prompt_data>>       free_data;
        std::vector<std::shared_ptr<const common_prompt_checkpoint>> free_ckpts;

        {
            std::unique_lock<std::mutex> lk(disk_mu);
            disk_cv.wait(lk, [&]() {
                return !disk_write_queue.empty() ||
                       !disk_unlink_queue.empty() ||
                       !reclaim_data_queue.empty() ||
                       !reclaim_ckpt_queue.empty() ||
                       disk_stop;
            });

            while (!disk_unlink_queue.empty()) {
                pending_unlinks.push_back(std::move(disk_unlink_queue.front()));
                disk_unlink_queue.pop_front();
            }
            while (!reclaim_data_queue.empty()) {
                free_data.push_back(std::move(reclaim_data_queue.front()));
                reclaim_data_queue.pop_front();
            }
            while (!reclaim_ckpt_queue.empty()) {
                free_ckpts.push_back(std::move(reclaim_ckpt_queue.front()));
                reclaim_ckpt_queue.pop_front();
            }

            if (!disk_write_queue.empty()) {
                job = std::move(disk_write_queue.front());
                disk_write_queue.pop_front();
                has_job = true;

                for (const auto & e : disk_entries) {
                    if (e.id == job.id && e.obsolete) {
                        skip_obsolete = true;
                        break;
                    }
                }
            } else if (disk_stop && pending_unlinks.empty() && free_data.empty() && free_ckpts.empty()) {
                break;
            }
        }

        // Release large RAM buffers and unlink obsolete disk files off the inference thread
        free_data.clear();
        free_ckpts.clear();
        if (!pending_unlinks.empty()) {
            std::error_code ec;
            for (const auto & p : pending_unlinks) {
                std::filesystem::remove(p, ec);
            }
        }

        if (!has_job) {
            continue;
        }

        const size_t job_bytes = job.state.size();
        size_t written_bytes = 0;
        bool ok = false;

        if (!skip_obsolete) {
            ok = write_disk_file(job.filepath, job.id, job.last_used_us, job.state, written_bytes);
        }

        std::vector<std::string> to_unlink;
        {
            std::lock_guard<std::mutex> lk(disk_mu);
            disk_pending_bytes = disk_pending_bytes >= job_bytes ? (disk_pending_bytes - job_bytes) : 0;

            for (auto it = disk_entries.begin(); it != disk_entries.end(); ++it) {
                if (it->id == job.id) {
                    if (!ok || it->obsolete) {
                        if (ok) {
                            to_unlink.push_back(job.filepath);
                        }
                        it->pending = false;
                        it->failed  = !ok;
                        disk_entries.erase(it);
                    } else {
                        it->pending   = false;
                        it->file_size = written_bytes;
                        it->est_size  = written_bytes;
                        disk_total_bytes += written_bytes;
                        disk_spills++;
                    }
                    break;
                }
            }

            if (disk_cfg.limit_bytes > 0) {
                for (auto it = disk_entries.begin(); it != disk_entries.end() && disk_total_bytes > disk_cfg.limit_bytes; ) {
                    if (it->pending) {
                        ++it;
                        continue;
                    }
                    to_unlink.push_back(it->filepath);
                    disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                    it = disk_entries.erase(it);
                }
            }
        }

        disk_cv.notify_all();

        std::error_code ec;
        for (const auto & p : to_unlink) {
            std::filesystem::remove(p, ec);
        }
    }
}

bool server_prompt_cache::write_disk_file(const std::string & filepath, uint64_t entry_id, int64_t last_used_us, const server_prompt_cache_state & st, size_t & out_file_size) const {
    std::vector<char> tok_blob;
    try {
        tok_blob = st.prompt.tokens.serialize();
    } catch (const std::exception & err) {
        SRV_WRN("Tier-3 disk prompt cache: skipping entry %llu, failed to serialize tokens: %s\n",
                (unsigned long long) entry_id, err.what());
        return false;
    }

    if (tok_blob.empty() || (tok_blob.size() % sizeof(llama_token)) != 0) {
        return false;
    }

    const std::string tmp_path = filepath + ".tmp";
    FILE * fp = std::fopen(tmp_path.c_str(), "wb");
    if (!fp) {
        SRV_ERR("Tier-3 disk prompt cache: failed to open %s for writing\n", tmp_path.c_str());
        return false;
    }
    std::setvbuf(fp, nullptr, _IOFBF, DISK_CACHE_IO_BUF_BYTES);

    disk_cache_header hdr {};
    hdr.magic         = DISK_CACHE_MAGIC;
    hdr.version       = DISK_CACHE_VERSION;
    hdr.flags         = (disk_cfg.has_mtmd ? DISK_CACHE_FLAG_HAS_MTMD : 0u) |
                        (disk_cfg.has_dft  ? DISK_CACHE_FLAG_HAS_DFT  : 0u);
    hdr.entry_id      = entry_id;
    hdr.last_used_us  = last_used_us;
    hdr.tokens_bytes  = tok_blob.size();
    const auto & main_vec = st.data->main;
    const auto & drft_vec = st.data->drft;
    hdr.main_bytes    = main_vec.size();
    hdr.drft_bytes    = drft_vec.size();
    hdr.n_checkpoints = (uint32_t) st.prompt.checkpoints.size();
    hdr.reserved      = 0;

    std::vector<int64_t> ckpt_offs;
    ckpt_offs.reserve(st.prompt.checkpoints.size());
    for (const auto & ckpt : st.prompt.checkpoints) {
        ckpt_offs.push_back(ckpt->n_tokens);
    }

    bool ok = write_all(fp, &hdr, sizeof(hdr)) &&
              write_all(fp, tok_blob.data(), tok_blob.size()) &&
              (ckpt_offs.empty() || write_all(fp, ckpt_offs.data(), ckpt_offs.size() * sizeof(int64_t))) &&
              write_all(fp, main_vec.data(), main_vec.size()) &&
              write_all(fp, drft_vec.data(), drft_vec.size());

    size_t total = sizeof(hdr) + tok_blob.size() + ckpt_offs.size() * sizeof(int64_t) + main_vec.size() + drft_vec.size();

    if (ok) {
        for (const auto & ckpt : st.prompt.checkpoints) {
            disk_ckpt_header ch {};
            ch.n_tokens   = ckpt->n_tokens;
            ch.pos_min    = ckpt->pos_min;
            ch.pos_max    = ckpt->pos_max;
            ch.tgt_bytes  = ckpt->data_tgt.size();
            ch.dft_bytes  = ckpt->data_dft.size();
            ch.spec_bytes = ckpt->data_spec.size();

            if (!write_all(fp, &ch, sizeof(ch)) ||
                !write_all(fp, ckpt->data_tgt.data(), ckpt->data_tgt.size()) ||
                !write_all(fp, ckpt->data_dft.data(), ckpt->data_dft.size()) ||
                !write_all(fp, ckpt->data_spec.data(), ckpt->data_spec.size())) {
                ok = false;
                break;
            }
            total += sizeof(ch) + ch.tgt_bytes + ch.dft_bytes + ch.spec_bytes;
        }
    }

    if (ok && (std::fflush(fp) != 0 || std::ferror(fp) != 0)) {
        ok = false;
    }
    if (std::fclose(fp) != 0) {
        ok = false;
    }

    std::error_code ec;
    if (!ok) {
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    std::filesystem::rename(tmp_path, filepath, ec);
    if (ec) {
        SRV_ERR("Tier-3 disk prompt cache: rename failed %s -> %s: %s\n",
                tmp_path.c_str(), filepath.c_str(), ec.message().c_str());
        std::filesystem::remove(tmp_path, ec);
        return false;
    }

    out_file_size = total;
    return true;
}

bool server_prompt_cache::read_disk_file(const std::string & filepath, server_prompt & out_prompt, server_prompt_data & out_data) const {
    FILE * fp = std::fopen(filepath.c_str(), "rb");
    if (!fp) {
        return false;
    }
    std::setvbuf(fp, nullptr, _IOFBF, DISK_CACHE_IO_BUF_BYTES);

    disk_cache_header hdr {};
    bool ok = read_all(fp, &hdr, sizeof(hdr));
    const bool hdr_has_mtmd = (hdr.flags & DISK_CACHE_FLAG_HAS_MTMD) != 0;
    const bool hdr_has_dft  = (hdr.flags & DISK_CACHE_FLAG_HAS_DFT)  != 0;
    if (!ok || hdr.magic != DISK_CACHE_MAGIC || hdr.version != DISK_CACHE_VERSION ||
        hdr_has_mtmd != disk_cfg.has_mtmd || hdr_has_dft != disk_cfg.has_dft ||
        hdr.tokens_bytes == 0 || (hdr.tokens_bytes % sizeof(llama_token)) != 0 ||
        hdr.main_bytes == 0) {
        std::fclose(fp);
        return false;
    }

    llama_tokens packed(hdr.tokens_bytes / sizeof(llama_token));
    if (!read_all(fp, packed.data(), hdr.tokens_bytes)) {
        std::fclose(fp);
        return false;
    }

    server_tokens toks;
    try {
        toks = server_tokens::deserialize(packed, disk_cfg.has_mtmd);
    } catch (...) {
        std::fclose(fp);
        return false;
    }

    if (hdr.n_checkpoints > 0) {
        if (hdr.n_checkpoints > 4096) {
            std::fclose(fp);
            return false;
        }
        std::vector<int64_t> ckpt_offs(hdr.n_checkpoints);
        if (!read_all(fp, ckpt_offs.data(), ckpt_offs.size() * sizeof(int64_t))) {
            std::fclose(fp);
            return false;
        }
    }

    common_state_data main_data;
    common_state_data drft_data;
    try {
        main_data.resize(hdr.main_bytes);
        drft_data.resize(hdr.drft_bytes);
    } catch (const std::bad_alloc &) {
        std::fclose(fp);
        return false;
    }

    if (!read_all(fp, main_data.data(), hdr.main_bytes) ||
        !read_all(fp, drft_data.data(), hdr.drft_bytes)) {
        std::fclose(fp);
        return false;
    }

    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    for (uint32_t i = 0; i < hdr.n_checkpoints; ++i) {
        disk_ckpt_header ch {};
        if (!read_all(fp, &ch, sizeof(ch))) {
            std::fclose(fp);
            return false;
        }
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = ch.n_tokens;
        ckpt->id_task  = -1;
        ckpt->pos_min  = ch.pos_min;
        ckpt->pos_max  = ch.pos_max;
        try {
            ckpt->data_tgt.resize(ch.tgt_bytes);
            ckpt->data_dft.resize(ch.dft_bytes);
            ckpt->data_spec.resize(ch.spec_bytes);
        } catch (const std::bad_alloc &) {
            std::fclose(fp);
            return false;
        }
        if (!read_all(fp, ckpt->data_tgt.data(), ch.tgt_bytes) ||
            !read_all(fp, ckpt->data_dft.data(), ch.dft_bytes) ||
            !read_all(fp, ckpt->data_spec.data(), ch.spec_bytes)) {
            std::fclose(fp);
            return false;
        }
        ckpts.push_back(std::move(ckpt));
    }

    std::fclose(fp);

    out_prompt.tokens      = std::move(toks);
    out_prompt.checkpoints = std::move(ckpts);
    out_prompt.lora.clear();
    out_data.main          = std::move(main_data);
    out_data.drft          = std::move(drft_data);
    return true;
}

void server_prompt_cache::prune_obsolete_disk_prefixes(const server_tokens & tokens_new) {
    if (!disk_cfg.enabled || tokens_new.empty()) {
        return;
    }

    std::vector<std::string> to_unlink;
    {
        std::lock_guard<std::mutex> lk(disk_mu);
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
            if (it->obsolete || it->failed) {
                ++it;
                continue;
            }
            const int len = it->tokens.get_common_prefix(tokens_new);
            // only prune strict prefixes (a longer conversation superseding its older prefix)
            if (len == (int) it->tokens.size() && tokens_new.size() > it->tokens.size()) {
                if (it->pending) {
                    it->obsolete = true;
                    ++it;
                } else {
                    to_unlink.push_back(it->filepath);
                    disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                    it = disk_entries.erase(it);
                }
            } else {
                ++it;
            }
        }
    }

    enqueue_unlinks(std::move(to_unlink));
}

void server_prompt_cache::evict_disk_lru_locked(size_t reserve_bytes) {
    // caller holds disk_mu; only marks/adjusts metadata if needed (disk_writer_loop unlinks)
    (void) reserve_bytes;
}

void server_prompt_cache::enqueue_write_through(const server_prompt_cache_state & st) {
    static const size_t min_tokens = []() -> size_t {
        const char * e = std::getenv("LLAMA_SERVER_DISK_WRITE_THROUGH_MIN_TOKENS");
        return e ? (size_t) std::max(0, std::atoi(e)) : 2048u;
    }();
    if (!disk_persist_enabled() || min_tokens == 0 || st.prompt.tokens.size() < min_tokens || !lora_is_empty(st.prompt.lora) || !st.data) {
        return;
    }

    const size_t est_bytes = st.size();
    if (disk_cfg.limit_bytes > 0 && est_bytes > disk_cfg.limit_bytes) {
        return;
    }

    ensure_bg_worker();

    std::vector<std::string> to_unlink;
    bool enqueued = false;
    uint64_t new_id = 0;

    {
        std::lock_guard<std::mutex> lk(disk_mu);
        if (disk_stop) {
            return;
        }

        // skip if already fully contained on disk or pending
        for (const auto & e : disk_entries) {
            if (!e.obsolete && !e.failed && e.tokens.get_common_prefix(st.prompt.tokens) == st.prompt.tokens.size()) {
                return;
            }
        }

        // respect async backpressure so write-through never piles up unbounded jobs
        if (disk_pending_bytes + est_bytes > DISK_CACHE_MAX_PENDING && !disk_write_queue.empty()) {
            return;
        }

        // prune any existing disk entry that is a strict prefix of this longer state
        for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
            if (!it->obsolete && !it->failed && it->tokens.get_common_prefix(st.prompt.tokens) == it->tokens.size()) {
                if (it->pending) {
                    it->obsolete = true;
                    ++it;
                } else {
                    to_unlink.push_back(it->filepath);
                    disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                    it = disk_entries.erase(it);
                }
            } else {
                ++it;
            }
        }

        new_id = disk_next_id++;
        const int64_t now_us = disk_now_us();
        const std::string filepath = disk_entry_filepath(disk_cfg.dir, new_id);

        server_prompt_disk_entry entry;
        entry.id           = new_id;
        entry.filepath     = filepath;
        entry.tokens       = st.prompt.tokens.clone();
        entry.ckpt_n_tokens.reserve(st.prompt.checkpoints.size());
        for (const auto & ckpt : st.prompt.checkpoints) {
            entry.ckpt_n_tokens.push_back(ckpt->n_tokens);
        }
        entry.file_size    = 0;
        entry.est_size     = est_bytes;
        entry.last_used_us = now_us;
        entry.pending      = true;
        disk_entries.push_back(std::move(entry));

        // zero-copy snapshot: shares immutable data + checkpoints via shared_ptr
        server_prompt_cache_state snap;
        snap.prompt.tokens      = st.prompt.tokens.clone();
        snap.prompt.checkpoints = st.prompt.checkpoints;
        snap.prompt.lora        = st.prompt.lora;
        snap.data               = st.data;

        disk_write_queue.push_back({
            new_id,
            filepath,
            now_us,
            std::move(snap),
        });
        disk_pending_bytes += est_bytes;
        enqueued = true;
    }

    if (enqueued) {
        SRV_TRC("Tier-3 disk prompt cache: write-through entry %llu (%zu tokens, %.1f MiB) queued asynchronously\n",
                (unsigned long long) new_id, st.prompt.tokens.size(), est_bytes / (1024.0 * 1024.0));
        disk_cv.notify_one();
    }

    enqueue_unlinks(std::move(to_unlink));
}

void server_prompt_cache::spill_front_to_disk() {
    if (states.empty()) {
        return;
    }

    server_prompt_cache_state evicted = std::move(states.front());
    states.pop_front();

    auto defer_evicted = [&]() {
        defer_free(std::move(evicted.data));
        for (auto & ckpt : evicted.prompt.checkpoints) {
            defer_free(std::move(ckpt));
        }
    };

    if (!disk_cfg.enabled || evicted.prompt.tokens.empty() || !lora_is_empty(evicted.prompt.lora)) {
        defer_evicted();
        return;
    }

    const size_t est_bytes = evicted.size();
    if (disk_cfg.limit_bytes > 0 && est_bytes > disk_cfg.limit_bytes) {
        SRV_WRN("Tier-3 disk prompt cache: evicted entry (%.1f MiB) exceeds disk limit (%.1f MiB), dropping\n",
                est_bytes / (1024.0 * 1024.0), disk_cfg.limit_bytes / (1024.0 * 1024.0));
        defer_evicted();
        return;
    }

    std::vector<std::string> to_unlink;
    bool enqueued = false;
    uint64_t new_id = 0;

    {
        std::lock_guard<std::mutex> lk(disk_mu);
        bool skip = disk_stop;

        // skip if already fully contained on disk
        if (!skip) {
            for (const auto & e : disk_entries) {
                if (!e.obsolete && !e.failed && e.tokens.get_common_prefix(evicted.prompt.tokens) == evicted.prompt.tokens.size()) {
                    skip = true;
                    break;
                }
            }
        }

        // drop backpressure if async queue is already saturated
        if (!skip && disk_pending_bytes + est_bytes > DISK_CACHE_MAX_PENDING && !disk_write_queue.empty()) {
            SRV_WRN("Tier-3 disk prompt cache: async write queue full (%.1f MiB pending), dropping spill\n",
                    disk_pending_bytes / (1024.0 * 1024.0));
            skip = true;
        }

        if (!skip) {
            // prune any disk entry that is a prefix of this spilled state
            for (auto it = disk_entries.begin(); it != disk_entries.end(); ) {
                if (!it->obsolete && !it->failed && it->tokens.get_common_prefix(evicted.prompt.tokens) == it->tokens.size()) {
                    if (it->pending) {
                        it->obsolete = true;
                        ++it;
                    } else {
                        to_unlink.push_back(it->filepath);
                        disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                        it = disk_entries.erase(it);
                    }
                } else {
                    ++it;
                }
            }

            new_id = disk_next_id++;
            const int64_t now_us = disk_now_us();
            const std::string filepath = disk_entry_filepath(disk_cfg.dir, new_id);

            server_prompt_disk_entry entry;
            entry.id           = new_id;
            entry.filepath     = filepath;
            entry.tokens       = evicted.prompt.tokens.clone();
            entry.ckpt_n_tokens.reserve(evicted.prompt.checkpoints.size());
            for (const auto & ckpt : evicted.prompt.checkpoints) {
                entry.ckpt_n_tokens.push_back(ckpt->n_tokens);
            }
            entry.file_size    = 0;
            entry.est_size     = est_bytes;
            entry.last_used_us = now_us;
            entry.pending      = true;
            disk_entries.push_back(std::move(entry));

            disk_write_queue.push_back({
                new_id,
                filepath,
                now_us,
                std::move(evicted),
            });
            disk_pending_bytes += est_bytes;
            enqueued = true;
        }
    }

    if (enqueued) {
        SRV_INF("Tier-3 disk prompt cache: spilling evicted RAM entry %llu (%.1f MiB) to NVMe asynchronously\n",
                (unsigned long long) new_id, est_bytes / (1024.0 * 1024.0));
        disk_cv.notify_one();
    } else {
        defer_evicted();
    }

    enqueue_unlinks(std::move(to_unlink));
}

int server_prompt_cache::effective_prefix_len(const server_tokens & cached_tokens, const std::vector<int64_t> & ckpt_n_tokens, int lcp, size_t new_size) const {
    if (lcp <= 0 || cached_tokens.empty() || new_size == 0) {
        return 0;
    }

    // Leave at least one token to evaluate logits if the entire prompt already matches
    const int max_reusable = (lcp >= (int) new_size) ? std::max(0, (int) new_size - 1) : lcp;

    // Full continuation (or full-attention model that supports arbitrary seq_rm rollback)
    if (!requires_ckpt_for_partial || lcp == (int) cached_tokens.size()) {
        if (!requires_ckpt_for_partial || max_reusable == (int) cached_tokens.size()) {
            return max_reusable;
        }
    }

    // Partial hit on a recurrent/checkpoint model: reuse up to the highest checkpoint <= max_reusable
    int best_ckpt = 0;
    for (int64_t n_tok : ckpt_n_tokens) {
        if (n_tok > best_ckpt && n_tok <= max_reusable) {
            best_ckpt = (int) n_tok;
        }
    }
    return best_ckpt;
}

int server_prompt_cache::effective_prefix_len(const server_prompt & cached_prompt, int lcp, size_t new_size) const {
    if (lcp <= 0 || cached_prompt.tokens.empty() || new_size == 0) {
        return 0;
    }
    const int max_reusable = (lcp >= (int) new_size) ? std::max(0, (int) new_size - 1) : lcp;
    if (!requires_ckpt_for_partial || (lcp == (int) cached_prompt.tokens.size() && max_reusable == (int) cached_prompt.tokens.size())) {
        return max_reusable;
    }

    int best_ckpt = 0;
    for (const auto & ckpt : cached_prompt.checkpoints) {
        if (ckpt->n_tokens > best_ckpt && ckpt->n_tokens <= max_reusable) {
            best_ckpt = (int) ckpt->n_tokens;
        }
    }
    return best_ckpt;
}

uint64_t server_prompt_cache::find_better_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int eff_lcp_best, float f_keep_best, float f_sim_best, int & lcp, int & eff_lcp_out) const {
    (void) prompt;
    eff_lcp_out = eff_lcp_best;
    if (!disk_cfg.enabled || tokens_new.empty() || !lora_is_empty(lora_new)) {
        return 0;
    }

    uint64_t best_id = 0;
    std::lock_guard<std::mutex> lk(disk_mu);
    for (const auto & entry : disk_entries) {
        if (entry.obsolete || entry.failed || entry.tokens.empty()) {
            continue;
        }
        const int lcp_cur = entry.tokens.get_common_prefix(tokens_new);
        if (lcp_cur <= 0) {
            continue;
        }
        const int eff_cur = effective_prefix_len(entry.tokens, entry.ckpt_n_tokens, lcp_cur, tokens_new.size());
        if (eff_cur <= 0) {
            continue;
        }

        const float f_keep_cur = float(eff_cur) / entry.tokens.size();
        const float f_sim_cur  = float(eff_cur) / tokens_new.size();

        const bool classic_win = (eff_cur >= DISK_CACHE_MIN_HIT_TOKENS) && (f_keep_cur >= 0.25f) &&
                                 (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur);
        const bool partial_win = (eff_cur >= PARTIAL_HIT_MIN_TOKENS_DSK) &&
                                 (eff_cur > eff_lcp_best + PARTIAL_HIT_MIN_GAIN_DSK);
        // Among two disk candidates with the same effective reuse, prefer the smaller file (higher f_keep)
        const bool tie_win     = (best_id != 0) && (eff_cur == eff_lcp_best) && (f_keep_cur > f_keep_best);

        if (classic_win || partial_win || tie_win) {
            eff_lcp_best = eff_cur;
            f_keep_best  = f_keep_cur;
            f_sim_best   = f_sim_cur;
            lcp          = lcp_cur;
            eff_lcp_out  = eff_cur;
            best_id      = entry.id;
        }
    }

    return best_id;
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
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

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            defer_free(std::move(it->data));
            for (auto & ckpt : it->prompt.checkpoints) {
                defer_free(std::move(ckpt));
            }
            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (lora_is_empty(prompt.lora)) {
        prune_obsolete_disk_prefixes(prompt.tokens);
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, spilling oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            spill_front_to_disk();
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

    auto state_data = std::make_shared<server_prompt_data>();
    state_data->main = std::move(state_data_tgt);
    state_data->drft = std::move(state_data_dft);

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ prompt.checkpoints,
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ std::move(state_data),
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);
    int eff_lcp_best = is_empty ? 0 : effective_prefix_len(prompt, lcp, tokens_new.size());

    float f_keep_best = is_empty ? -1.0f : float(eff_lcp_best) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = tokens_new.empty() ? 0.0f : float(eff_lcp_best) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base eff_lcp = %d, f_keep = %.3f, f_sim = %.3f\n", eff_lcp_best, f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the cached prompt that saves the most prefill work (supports both full and partial prefix hits)
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);
        if (lcp_cur <= 0) {
            continue;
        }
        const int eff_cur = effective_prefix_len(it->prompt, lcp_cur, tokens_new.size());
        if (eff_cur <= 0) {
            continue;
        }

        const float f_keep_cur = float(eff_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(eff_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, eff = %7d, f_keep = %.3f, f_sim = %.3f\n",
                it->prompt.tokens.size(), lcp_cur, eff_cur, f_keep_cur, f_sim_cur);

        const bool classic_win = (f_keep_cur >= 0.25f) && (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur);
        const bool partial_win = (eff_cur >= PARTIAL_HIT_MIN_TOKENS_RAM) &&
                                 (eff_cur > eff_lcp_best + PARTIAL_HIT_MIN_GAIN_RAM);
        const bool tie_win     = (it_best != states.cend()) && (eff_cur == eff_lcp_best) && (f_keep_cur > f_keep_best);

        if (classic_win || partial_win || tie_win) {
            eff_lcp_best = eff_cur;
            f_keep_best  = f_keep_cur;
            f_sim_best   = f_sim_cur;
            lcp          = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with eff_lcp = %d, f_keep = %.3f, f_sim = %.3f\n", eff_lcp_best, f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }

    if (!disk_cfg.enabled || tokens_new.empty()) {
        return false;
    }

    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
    const int base_lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);
    const int eff_base = is_empty ? 0 : effective_prefix_len(prompt, base_lcp, tokens_new.size());
    const float f_keep_base = is_empty ? -1.0f : float(eff_base) / prompt.tokens.size();
    const float f_sim_base  = float(eff_base) / tokens_new.size();

    int eff_disk = eff_base;
    return find_better_disk(prompt, tokens_new, lora_new, eff_base, f_keep_base, f_sim_base, lcp, eff_disk) != 0;
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool evict_on_tgt_fail) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // compute current best (eff_lcp, f_keep, f_sim) after RAM search so Tier-3 disk only wins if strictly better
    int   eff_lcp_best = 0;
    float f_keep_best  = -1.0f;
    float f_sim_best   = 0.0f;
    if (it_found != states.cend()) {
        eff_lcp_best = effective_prefix_len(it_found->prompt, lcp_best, tokens_new.size());
        f_keep_best  = float(eff_lcp_best) / it_found->prompt.tokens.size();
        f_sim_best   = float(eff_lcp_best) / tokens_new.size();
    } else if (!tokens_new.empty()) {
        const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
        const int base_lcp  = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);
        eff_lcp_best = is_empty ? 0 : effective_prefix_len(prompt, base_lcp, tokens_new.size());
        f_keep_best  = is_empty ? -1.0f : float(eff_lcp_best) / prompt.tokens.size();
        f_sim_best   = float(eff_lcp_best) / tokens_new.size();
    }

    int lcp_disk = lcp_best;
    int eff_disk = eff_lcp_best;
    const uint64_t disk_id = find_better_disk(prompt, tokens_new, lora_new, eff_lcp_best, f_keep_best, f_sim_best, lcp_disk, eff_disk);

    if (disk_id != 0) {
        const int64_t t_start = ggml_time_us();
        std::string filepath;
        size_t fsize = 0;

        {
            std::unique_lock<std::mutex> lk(disk_mu);
            disk_cv.wait(lk, [&]() {
                if (disk_stop) {
                    return true;
                }
                for (const auto & e : disk_entries) {
                    if (e.id == disk_id) {
                        return !e.pending;
                    }
                }
                return true;
            });

            for (const auto & e : disk_entries) {
                if (e.id == disk_id && !e.pending && !e.failed && !e.obsolete) {
                    filepath = e.filepath;
                    fsize    = e.file_size;
                    break;
                }
            }
        }

        if (!filepath.empty()) {
            server_prompt disk_prompt;
            bool          disk_restored = false;
            bool          disk_corrupt  = false;

#ifdef __linux__
            static const bool use_parallel_pread = []() {
                const char * e = std::getenv("LLAMA_SERVER_DISK_CACHE_PREAD");
                return !e || std::atoi(e) != 0;
            }();
            if (use_parallel_pread) {
                int fd = ::open(filepath.c_str(), O_RDONLY);
                struct stat st {};
                if (fd < 0 || ::fstat(fd, &st) != 0 || st.st_size < (off_t) sizeof(disk_cache_header)) {
                    if (fd >= 0) {
                        ::close(fd);
                    }
                    disk_corrupt = true;
                } else {
                    const size_t fbytes = (size_t) st.st_size;
                    ::posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
                    disk_cache_header hdr {};
                    bool hdr_ok = pread_all(fd, &hdr, sizeof(hdr), 0);
                    const bool hdr_has_mtmd = (hdr.flags & DISK_CACHE_FLAG_HAS_MTMD) != 0;
                    const bool hdr_has_dft  = (hdr.flags & DISK_CACHE_FLAG_HAS_DFT)  != 0;
                    if (!hdr_ok || hdr.magic != DISK_CACHE_MAGIC || hdr.version != DISK_CACHE_VERSION ||
                        hdr_has_mtmd != disk_cfg.has_mtmd || hdr_has_dft != disk_cfg.has_dft ||
                        hdr.tokens_bytes == 0 || (hdr.tokens_bytes % sizeof(llama_token)) != 0 ||
                        hdr.main_bytes == 0 || hdr.n_checkpoints > 4096) {
                        hdr_ok = false;
                    }
                    const size_t tokens_off      = sizeof(hdr);
                    const size_t ckpt_offs_bytes = (size_t) hdr.n_checkpoints * sizeof(int64_t);
                    size_t       main_off        = 0;
                    size_t       drft_off        = 0;
                    size_t       ckpts_off       = 0;
                    if (hdr_ok) {
                        if (hdr.tokens_bytes > fbytes - tokens_off ||
                            ckpt_offs_bytes  > fbytes - tokens_off - hdr.tokens_bytes) {
                            hdr_ok = false;
                        } else {
                            main_off = tokens_off + hdr.tokens_bytes + ckpt_offs_bytes;
                            if (hdr.main_bytes > fbytes - main_off ||
                                hdr.drft_bytes > fbytes - main_off - hdr.main_bytes) {
                                hdr_ok = false;
                            } else {
                                drft_off  = main_off + hdr.main_bytes;
                                ckpts_off = drft_off + hdr.drft_bytes;
                            }
                        }
                    }

                    server_tokens toks;
                    std::vector<disk_ckpt_desc> ckpt_descs;
                    if (hdr_ok) {
                        llama_tokens packed(hdr.tokens_bytes / sizeof(llama_token));
                        if (!pread_all(fd, packed.data(), hdr.tokens_bytes, (off_t) tokens_off)) {
                            hdr_ok = false;
                        } else {
                            try {
                                toks = server_tokens::deserialize(packed, disk_cfg.has_mtmd);
                            } catch (...) {
                                hdr_ok = false;
                            }
                        }
                    }

                    // Scan tiny 40-byte checkpoint headers to get exact file offsets for parallel pread
                    if (hdr_ok && hdr.n_checkpoints > 0) {
                        ckpt_descs.resize(hdr.n_checkpoints);
                        size_t off = ckpts_off;
                        for (uint32_t i = 0; i < hdr.n_checkpoints; ++i) {
                            if (off > fbytes || fbytes - off < sizeof(disk_ckpt_header)) {
                                hdr_ok = false;
                                break;
                            }
                            auto & d = ckpt_descs[i];
                            if (!pread_all(fd, &d.ch, sizeof(d.ch), (off_t) off)) {
                                hdr_ok = false;
                                break;
                            }
                            off += sizeof(d.ch);
                            if (d.ch.tgt_bytes > fbytes - off) { hdr_ok = false; break; }
                            d.tgt_off = (off_t) off; off += d.ch.tgt_bytes;
                            if (d.ch.dft_bytes > fbytes - off) { hdr_ok = false; break; }
                            d.dft_off = (off_t) off; off += d.ch.dft_bytes;
                            if (d.ch.spec_bytes > fbytes - off) { hdr_ok = false; break; }
                            d.spec_off = (off_t) off; off += d.ch.spec_bytes;
                        }
                    }

                    if (!hdr_ok) {
                        ::close(fd);
                        disk_corrupt = true;
                    } else {
                        // Start parallel checkpoint reads in background while reading + uploading main/drft state
                        std::vector<std::shared_ptr<common_prompt_checkpoint>> ckpt_vec(hdr.n_checkpoints);
                        std::vector<std::future<bool>> ckpt_futs;
                        const int n_ckpt_workers = std::min<int>(4, (int) hdr.n_checkpoints);
                        ckpt_futs.reserve((size_t) n_ckpt_workers);
                        for (int w = 0; w < n_ckpt_workers; ++w) {
                            ckpt_futs.push_back(std::async(std::launch::async, [&, fd, w, n_ckpt_workers]() {
                                for (size_t i = (size_t) w; i < ckpt_descs.size(); i += (size_t) n_ckpt_workers) {
                                    const auto & d = ckpt_descs[i];
                                    auto ckpt = std::make_shared<common_prompt_checkpoint>();
                                    ckpt->n_tokens = d.ch.n_tokens;
                                    ckpt->id_task  = -1;
                                    ckpt->pos_min  = d.ch.pos_min;
                                    ckpt->pos_max  = d.ch.pos_max;
                                    try {
                                        ckpt->data_tgt.resize(d.ch.tgt_bytes);
                                        ckpt->data_dft.resize(d.ch.dft_bytes);
                                        ckpt->data_spec.resize(d.ch.spec_bytes);
                                    } catch (const std::bad_alloc &) {
                                        return false;
                                    }
                                    if (!pread_all(fd, ckpt->data_tgt.data(), d.ch.tgt_bytes, d.tgt_off) ||
                                        !pread_all(fd, ckpt->data_dft.data(), d.ch.dft_bytes, d.dft_off) ||
                                        !pread_all(fd, ckpt->data_spec.data(), d.ch.spec_bytes, d.spec_off)) {
                                        return false;
                                    }
                                    ckpt_vec[i] = std::move(ckpt);
                                }
                                return true;
                            }));
                        }

                        // Allocate main/drft without zero-fill and read in parallel across 4 threads
                        std::unique_ptr<uint8_t[]> main_buf;
                        std::unique_ptr<uint8_t[]> drft_buf;
                        bool main_ok = true;
                        try {
                            main_buf.reset(new uint8_t[hdr.main_bytes]);
                            if (hdr.drft_bytes > 0) {
                                drft_buf.reset(new uint8_t[hdr.drft_bytes]);
                            }
                        } catch (const std::bad_alloc &) {
                            main_ok = false;
                        }
                        if (main_ok) {
                            main_ok = pread_parallel(fd, main_buf.get(), hdr.main_bytes, (off_t) main_off, 4) &&
                                      (hdr.drft_bytes == 0 || pread_all(fd, drft_buf.get(), hdr.drft_bytes, (off_t) drft_off));
                        }

                        size_t n_tgt  = 0;
                        bool   dft_ok = true;
                        if (main_ok) {
                            n_tgt = llama_state_seq_set_data_ext(ctx_tgt, main_buf.get(), hdr.main_bytes, id_slot, 0);
                            if (n_tgt == hdr.main_bytes && hdr.drft_bytes > 0) {
                                GGML_ASSERT(ctx_dft);
                                const size_t n_dft = llama_state_seq_set_data_ext(ctx_dft, drft_buf.get(), hdr.drft_bytes, id_slot, 0);
                                dft_ok = (n_dft == hdr.drft_bytes);
                            }
                        }

                        bool ckpts_ok = true;
                        for (auto & f : ckpt_futs) {
                            if (!f.get()) {
                                ckpts_ok = false;
                            }
                        }
                        ::close(fd);

                        if (!main_ok || !ckpts_ok) {
                            if (n_tgt == hdr.main_bytes) {
                                if (auto * mem = llama_get_memory(ctx_tgt)) {
                                    llama_memory_seq_rm(mem, id_slot, -1, -1);
                                }
                                if (ctx_dft) {
                                    if (auto * mem_d = llama_get_memory(ctx_dft)) {
                                        llama_memory_seq_rm(mem_d, id_slot, -1, -1);
                                    }
                                }
                            }
                            disk_corrupt = true;
                        } else if (n_tgt != hdr.main_bytes) {
                            SRV_ERR("Tier-3 disk prompt cache: failed to restore tgt state with size %zu\n", (size_t) hdr.main_bytes);
                            if (evict_on_tgt_fail) {
                                disk_corrupt = true;
                            } else {
                                return false;
                            }
                        } else {
                            if (!dft_ok) {
                                SRV_WRN("Tier-3 disk prompt cache: draft state incompatible (size %zu), clearing draft KV and keeping target cache\n", (size_t) hdr.drft_bytes);
                                if (ctx_dft) {
                                    if (auto * mem_d = llama_get_memory(ctx_dft)) {
                                        llama_memory_seq_rm(mem_d, id_slot, -1, -1);
                                    }
                                }
                                for (auto & c : ckpt_vec) {
                                    c->data_dft.clear();
                                }
                            }
                            std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
                            for (auto & c : ckpt_vec) {
                                ckpts.push_back(std::move(c));
                            }
                            disk_prompt.tokens      = std::move(toks);
                            disk_prompt.checkpoints = std::move(ckpts);
                            disk_prompt.lora.clear();
                            disk_restored = true;
                        }
                    }
                }
            } else
#endif
            {
                server_prompt_data disk_data;
                if (!read_disk_file(filepath, disk_prompt, disk_data)) {
                    disk_corrupt = true;
                } else {
                    {
                        const auto & data = disk_data.main;
                        const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), data.size(), id_slot, 0);
                        if (n != data.size()) {
                            SRV_ERR("Tier-3 disk prompt cache: failed to restore tgt state with size %zu\n", data.size());
                            if (evict_on_tgt_fail) {
                                disk_corrupt = true;
                            } else {
                                return false;
                            }
                        }
                    }

                    if (!disk_corrupt && !disk_data.drft.empty()) {
                        GGML_ASSERT(ctx_dft);
                        const auto & data = disk_data.drft;
                        const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), data.size(), id_slot, 0);
                        if (n != data.size()) {
                            SRV_WRN("Tier-3 disk prompt cache: draft state incompatible (size %zu), clearing draft KV and keeping target cache\n", data.size());
                            if (auto * mem_d = llama_get_memory(ctx_dft)) {
                                llama_memory_seq_rm(mem_d, id_slot, -1, -1);
                            }
                            for (auto & c : disk_prompt.checkpoints) {
                                const_cast<common_prompt_checkpoint &>(*c).data_dft.clear();
                            }
                        }
                    }
                    if (!disk_corrupt) {
                        disk_restored = true;
                    }
                }
            }

            if (disk_corrupt) {
                SRV_WRN("Tier-3 disk prompt cache: failed to read %s, removing corrupt entry\n", filepath.c_str());
                std::error_code ec;
                std::filesystem::remove(filepath, ec);
                std::lock_guard<std::mutex> lk(disk_mu);
                for (auto it = disk_entries.begin(); it != disk_entries.end(); ++it) {
                    if (it->id == disk_id) {
                        disk_total_bytes = disk_total_bytes >= it->file_size ? (disk_total_bytes - it->file_size) : 0;
                        disk_entries.erase(it);
                        break;
                    }
                }
                // fall through to RAM entry if one existed
            } else if (disk_restored) {
                SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
                if (lcp_disk == (int) disk_prompt.tokens.size()) {
                    SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
                }

                disk_prompt.lora = lora_new;
                const size_t n_toks  = disk_prompt.tokens.size();
                const size_t n_ckpts = disk_prompt.checkpoints.size();
                prompt = std::move(disk_prompt);

                {
                    std::lock_guard<std::mutex> lk(disk_mu);
                    disk_hits++;
                    for (auto it = disk_entries.begin(); it != disk_entries.end(); ++it) {
                        if (it->id == disk_id) {
                            it->last_used_us = disk_now_us();
                            disk_entries.splice(disk_entries.end(), disk_entries, it);
                            break;
                        }
                    }
                }

                SRV_INF("slot %d: Tier-3 disk cache HIT (%zu tokens, lcp=%d, %.1f MiB, %zu ckpts) in %.1f ms\n",
                        id_slot, n_toks, lcp_disk, fsize / (1024.0 * 1024.0), n_ckpts,
                        (ggml_time_us() - t_start) / 1000.0);
                return true;
            }
        }
    }

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data->main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data->drft;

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
        const bool is_full_hit = (lcp_best == (int) it_best->prompt.tokens.size());
        if (is_full_hit) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
            prompt = std::move(it_best->prompt);
            states.erase(it_best);
        } else {
            // partial prefix hit: keep parent session intact in RAM and clone lightweight metadata/checkpoint refs
            prompt = it_best->prompt.clone();
            states.splice(states.end(), states, it_best);
            SRV_INF("slot %d: Tier-2 RAM partial cache HIT (lcp=%d/%zu, eff=%d) in %.1f ms (parent preserved)\n",
                    id_slot, lcp_best, prompt.tokens.size(), eff_lcp_best, (ggml_time_us() - t_start) / 1000.0);
        }

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, spilling oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            spill_front_to_disk();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, spilling oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            spill_front_to_disk();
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

    // Evict empty slots first, then small ephemeral/helper slots (< 2048 tokens),
    // protecting multi-thousand-token warm agent sessions from being evicted by tiny bursts.
    static constexpr int32_t SMALL_SLOT_TOKEN_THOLD = 2048;
    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        auto tier = [](int32_t n) -> int {
            if (n == 0) return 0;
            if (n < SMALL_SLOT_TOKEN_THOLD) return 1;
            return 2;
        };
        const int ta = tier(a->prompt->n_tokens());
        const int tb = tier(b->prompt->n_tokens());
        if (ta != tb) {
            return ta < tb;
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

            const size_t lcp_matched = ret->prompt->tokens.get_common_prefix(task.tokens);
            const size_t n_lost = ret->prompt->tokens.size() > lcp_matched ? (ret->prompt->tokens.size() - lcp_matched) : 0;

            // If a partial LCP match would discard a warm session (>= 2048 tokens) and an empty slot
            // is available, preserve the warm slot in VRAM and launch into the empty slot instead
            // (where warm/live VRAM prefix cloning or Tier-2 restore supplies the shared prefix).
            if (task.id_slot == -1 && ret->prompt->tokens.size() >= 2048 && (f_keep < 0.5f || n_lost >= 1024)) {
                const auto free_slots = get_free_slot_infos(slots, 1, -1);
                if (!free_slots.empty() && free_slots[0]->prompt->n_tokens() == 0) {
                    const int warm_id = ret->id;
                    ret = free_slots[0];
                    SLT_INF(*ret, "redirecting partial match (f_keep = %.3f, n_lost = %zu) to empty slot to preserve warm slot %d\n",
                            f_keep, n_lost, warm_id);
                    update_cache = true;
                } else {
                    update_cache = true;
                }
            } else if (f_keep < 0.5f || n_lost >= 256) {
                // save the warm slot before truncating it on a partial hit so the other session is never lost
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

    // if the cache holds a strictly better start than this warm slot and an empty slot exists,
    // restore into the empty slot instead of evicting the warm slot
    const bool cache_has_better = prompt_cache->has_better(*ret->prompt, task.tokens, lora);
    if (cache_has_better && task.id_slot == -1 && ret->prompt->n_tokens() > 0) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);
        if (!free_slots.empty() && free_slots[0]->prompt->n_tokens() == 0) {
            ret = free_slots[0];
            SLT_INF(*ret, "%s", "redirecting cache restore to empty slot to preserve warm slot\n");
        }
    }

    update_cache = update_cache || cache_has_better;

    return { ret->id, update_cache };
}

// can the request of this slot be paused and recomputed later?
static bool can_preempt(const server_slot_info & slot) {
    // an idle slot holds no request, and only plain completions are replayed: the other task types are stateless (embedding, rerank) or run their own decode loop (TTS, realtime)
    if (!slot.is_processing || !slot.task || slot.task->type != SERVER_TASK_TYPE_COMPLETION) {
        return false;
    }

    // parallel completions (several outputs from one prompt): the children wait for the shared prefix of the parent and share its cells, pausing either side could break that hand-over
    // requests that only reuse a cached prefix are fine
    if (slot.task->is_parent() || slot.task->is_child() || slot.task->n_tokens_shared > 0) {
        return false;
    }

    // the tokens before the invocation of an aLoRA are processed without the adapter, the recompute does not
    if (slot.is_alora) {
        return false;
    }

    if (slot.is_paused) {
        // only when the recompute is under way, otherwise it holds no cells
        if (slot.prompt->n_tokens() == 0) {
            return false;
        }
    } else if (!slot.is_running) {
        return false;
    }

    return slot.is_text_only;
}

// is the request of this slot running and able to release cells when it ends?
static bool can_release_cells(const server_slot_info & slot) {
    if (!slot.is_processing || slot.audio_wait) {
        return false;
    }

    // they drive their own decode loop and may stay open, nothing is gained by waiting for them
    if (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
        return false;
    }

    // paused requests that are not recomputing yet do not run
    return !slot.is_paused || slot.prompt->n_tokens() > 0;
}

int server_slot_sched::select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const {
    GGML_ASSERT(slots.size() == n_undecoded.size());

    const server_slot_info * victim = nullptr;
    int32_t n_cached_victim = 0;
    int n_candidates = 0;

    for (size_t i = 0; i < slots.size(); i++) {
        const auto & slot = slots[i];

        if (!can_preempt(slot)) {
            continue;
        }

        // tokens of this slot with cells in the cache
        const int32_t n_cached = slot.prompt->n_tokens() - n_undecoded[i];
        GGML_ASSERT(n_cached >= 0);

        // a request with nothing in the cache frees nothing
        if (n_cached == 0) {
            continue;
        }

        n_candidates++;

        // pause the newest request
        if (!victim || slot.task->id > victim->task->id) {
            victim = &slot;
            n_cached_victim = n_cached;
        }
    }

    if (!victim) {
        return -1;
    }

    // the request that cannot get a cell is the only one that can be paused, it waits for the others that cannot be paused, unless they do not exist: then it does not fit on its own
    if (n_candidates == 1 && victim->id == id_failed) {
        const bool has_others = std::any_of(slots.begin(), slots.end(), [&](const server_slot_info & slot) {
            return slot.id != victim->id && can_release_cells(slot);
        });

        if (!has_others) {
            return -1;
        }
    }

    SLT_WRN(*victim, "KV cache is full, pausing the request to recompute it later, n_tokens = %d, n_slots_busy = %d\n", n_cached_victim, n_candidates);

    return victim->id;
}

bool server_slot_sched::can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const {
    const server_slot_info * slot = nullptr;
    for (const auto & other : slots) {
        if (other.id == id_slot) {
            slot = &other;
            break;
        }
    }

    GGML_ASSERT(slot);

    if (slot->prompt->n_tokens() > 0) {
        return true; // recompute under way
    }

    // tokens held by the running requests, each one also needs a cell for its next token
    int64_t n_others = 0;

    for (const auto & other : slots) {
        if (other.id != slot->id && can_release_cells(other)) {
            n_others += other.prompt->n_tokens() + 1;
        }
    }

    if (n_others == 0) {
        return true;
    }

    // the recompute would fill the cache and pause a request again, which wastes the work
    return slot->preempt_epoch != n_release &&
           n_others + (int64_t) slot->n_preempt_tokens + 1 <= (int64_t) n_ctx;
}
