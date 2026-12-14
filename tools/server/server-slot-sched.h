#pragma once

#include "server-common.h"
#include "server-task.h"

#include <condition_variable>
#include <deque>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    std::shared_ptr<server_prompt_data> data = std::make_shared<server_prompt_data>();

    size_t size() const {
        size_t res = data ? data->size() : 0;

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_disk_config {
    std::string dir;
    size_t      limit_bytes = 0; // 0 = no limit (when enabled)
    bool        enabled     = false;
    bool        persist     = false;
    bool        has_mtmd    = false;
    bool        has_dft     = false;
};

struct server_prompt_disk_entry {
    uint64_t             id           = 0;
    std::string          filepath;
    server_tokens        tokens;
    std::vector<int64_t> ckpt_n_tokens; // checkpoint token offsets for exact partial-hit scoring
    size_t               file_size    = 0;
    size_t               est_size     = 0;
    int64_t              last_used_us = 0;
    bool                 pending      = false;
    bool                 obsolete     = false;
    bool                 failed       = false;
};

struct server_prompt_disk_write_job {
    uint64_t                  id = 0;
    std::string               filepath;
    int64_t                   last_used_us = 0;
    server_prompt_cache_state state;
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    ~server_prompt_cache();

    server_prompt_cache(const server_prompt_cache &) = delete;
    server_prompt_cache & operator=(const server_prompt_cache &) = delete;

    std::list<server_prompt_cache_state> states;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    // true when partial prefix rollback requires a saved checkpoint (e.g. recurrent/GDN hybrid models)
    bool requires_ckpt_for_partial = false;

    void set_requires_ckpt_for_partial(bool v) { requires_ckpt_for_partial = v; }

    int effective_prefix_len(const server_tokens & cached_tokens, const std::vector<int64_t> & ckpt_n_tokens, int lcp, size_t new_size) const;
    int effective_prefix_len(const server_prompt & cached_prompt, int lcp, size_t new_size) const;

    // Tier-3 disk cache state
    server_prompt_disk_config                disk_cfg;
    mutable std::mutex                       disk_mu;
    std::condition_variable                  disk_cv;
    std::list<server_prompt_disk_entry>                   disk_entries;
    std::deque<server_prompt_disk_write_job>              disk_write_queue;
    std::deque<std::string>                               disk_unlink_queue;
    std::deque<std::shared_ptr<server_prompt_data>>       reclaim_data_queue;
    std::deque<std::shared_ptr<const common_prompt_checkpoint>> reclaim_ckpt_queue;
    std::thread                                           disk_writer_thread;
    bool                                                  disk_stop          = false;
    uint64_t                                 disk_next_id       = 1;
    size_t                                   disk_total_bytes   = 0;
    size_t                                   disk_pending_bytes = 0;
    uint64_t                                 disk_hits          = 0;
    uint64_t                                 disk_spills        = 0;

    void init_disk(const server_prompt_disk_config & cfg);

    bool disk_enabled() const { return disk_cfg.enabled; }
    bool disk_persist_enabled() const { return disk_cfg.enabled && disk_cfg.persist; }

    // drain background writer and (when persist is enabled) flush RAM states MRU-first to disk
    void flush_to_disk(int64_t budget_ms = 20000);

    // zero-copy async write-through to Tier-3 NVMe after a Tier-2 RAM save completes
    void enqueue_write_through(const server_prompt_cache_state & st);

    // offload large buffer munmap/destructions onto the background worker thread
    void defer_free(std::shared_ptr<server_prompt_data> data);
    void defer_free(std::shared_ptr<const common_prompt_checkpoint> ckpt);

    // fast check before calling llama_state_seq_get_size_ext
    bool contains_prompt(const server_prompt & prompt) const;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better (from RAM or Tier-3 disk) into the slot `id_slot`
    // when evict_on_tgt_fail is true, a target-state restore failure on a Tier-3 disk entry
    // treats the file as incompatible/corrupt, removes it from disk/index, and falls through to RAM.
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, bool evict_on_tgt_fail = false);

    void update();

private:
    void ensure_bg_worker();
    void enqueue_unlinks(std::vector<std::string> && paths);
    void disk_writer_loop();
    void stop_disk_writer(int64_t deadline_ms);
    void spill_front_to_disk();
    void prune_obsolete_disk_prefixes(const server_tokens & tokens_new);
    void evict_disk_lru_locked(size_t reserve_bytes);
    uint64_t find_better_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int eff_lcp_best, float f_keep_best, float f_sim_best, int & lcp, int & eff_lcp_out) const;
    bool write_disk_file(const std::string & filepath, uint64_t entry_id, int64_t last_used_us, const server_prompt_cache_state & st, size_t & out_file_size) const;
    bool read_disk_file(const std::string & filepath, server_prompt & out_prompt, server_prompt_data & out_data) const;
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // for logging and the KV preemption policy

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;

    // KV preemption
    bool is_running = false; // processes its prompt or generates
    bool is_paused = false; // paused because the KV cache was full, its cells are freed
    bool is_alora = false;
    bool is_text_only = true; // the tokens can be replayed from the history, media chunks cannot
    bool audio_wait = false;
    uint64_t preempt_epoch = 0; // number of released requests when it was paused
    int32_t n_preempt_tokens = 0; // tokens that a paused request has to recompute
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;

    // the KV cache is full: the request to pause so that the token of the slot `id_failed` can get a cell, -1 if none can be paused
    // n_undecoded: for each slot, the tokens in the batch that are not decoded yet, so they have no cells
    int select_preempt_victim(const std::vector<server_slot_info> & slots, int id_failed, const std::vector<int32_t> & n_undecoded) const;

    // a paused request resumes after another request is released and its tokens fit next to the running ones, or when no other request can release cells
    // n_release: number of released requests so far, n_ctx: size of the KV cache in tokens
    bool can_resume(const std::vector<server_slot_info> & slots, int id_slot, uint64_t n_release, int32_t n_ctx) const;
};
