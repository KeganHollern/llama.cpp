#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()),
    kpool_keys_bufs(no_alloc) {
    mem_idx_stale.fill(POS_CLEAN);

    if (mem_idx && get_kpool() > 0) {
        kpool_keys_init();
    }
}

void llama_memory_hybrid_idx::kpool_keys_init() {
    const auto layer_ids = mem_idx->get_layer_ids();

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    for (const uint32_t il : layer_ids) {
        const ggml_tensor * k = mem_idx->get_k_storage(il);

        auto & ctx = ctxs[ggml_backend_buffer_get_type(k->buffer)];
        if (!ctx) {
            ctx.reset(ggml_init({ layer_ids.size()*ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create ggml context for the pooled indexer keys");
            }
        }

        ggml_tensor * keys = ggml_new_tensor_3d(ctx.get(), k->type, hparams_idx.indexer_head_size, kpool_n_slots(), mem_idx->get_n_stream());
        ggml_format_name(keys, "cache_idx_pool_l%d", (int) il);
        kpool_keys[il] = keys;
    }

    for (auto & [buft, ctx] : ctxs) {
        ggml_backend_buffer_t buf = kpool_keys_bufs.emplace(std::move(ctx), buft, "pooled indexer keys");
        LLAMA_LOG_INFO("%s: %10s pooled key buffer size = %8.2f MiB (%u slots, %u streams)\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0, kpool_n_slots(), mem_idx->get_n_stream());
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        if (data) {
            for (auto & [_, buf] : kpool_keys_bufs) {
                ggml_backend_buffer_clear(buf.get(), 0);
            }
        }
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid_idx::seq_accept_tree_path(
        llama_seq_id seq_id, const int32_t * path_nodes, int32_t n_keep, llama_pos pos0) {
    if (!get_mem_recr()->seq_accept_tree_path(seq_id, path_nodes, n_keep, pos0)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, pos0);
        mem_idx->seq_accept_tree_path(seq_id, path_nodes, n_keep, pos0);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_accept_tree_path(seq_id, path_nodes, n_keep, pos0);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & [buft, size] : mem_idx->memory_breakdown()) {
            mb[buft] += size;
        }
        for (const auto & [buft, size] : kpool_keys_bufs.memory_breakdown()) {
            mb[buft] += size;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, and the slot that holds the key of the pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools; // First member of each pool, an index into cells.

        // cells[j].second and the slot of each pool, contiguous so the graph inputs copy them in bulk
        std::vector<int32_t> cell_ids;
        std::vector<int32_t> slot_ids;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;

        // Leading pools whose keys are in their slots, a layout change lowers it and a computed ubatch raises it.
        size_t n_pooled = 0;

        // Leading pools b with slot b and the cells b*kpool ... b*kpool + kpool - 1.
        size_t n_direct = 0;
    };

    // The slots of a stream. Sequences that share the cells of a pool share its slot and its key.
    struct slot_map {
        uint32_t kpool;

        std::vector<int32_t>  of_cell; // the slot of a pool that ends in the cell, or -1
        std::vector<int32_t>  cells;   // [kpool, n_slots], the pool of each slot
        std::vector<uint32_t> n_ref;   // sequences that use the slot, 0 for a free one
        std::vector<uint8_t>  listed;  // see new_pools

        uint32_t n_free;
        uint32_t first_free = 0; // no slot before it is free

        slot_map(uint32_t kpool, uint32_t n_cells, uint32_t n_slots) :
            kpool(kpool), of_cell(n_cells, -1), cells(kpool*n_slots), n_ref(n_slots, 0), listed(n_slots, 0), n_free(n_slots) {}

        int32_t acquire(const int32_t * pool) {
            int32_t & shared = of_cell[pool[kpool - 1]];
            int32_t   slot   = shared;
            // pools of two sequences can end in the same cell but start with other ones
            if (slot < 0 || !std::equal(pool, pool + kpool, cells.begin() + slot*kpool)) {
                GGML_ASSERT(n_free > 0);
                while (n_ref[first_free] > 0) {
                    ++first_free;
                }
                slot = (int32_t) first_free;
                std::copy_n(pool, kpool, cells.begin() + slot*kpool);
                --n_free;
                if (shared < 0) {
                    shared = slot;
                }
            }
            ++n_ref[slot];

            return slot;
        }

        void release(int32_t slot) {
            GGML_ASSERT(n_ref[slot] > 0);
            if (--n_ref[slot] == 0) {
                int32_t & shared = of_cell[cells[slot*kpool + kpool - 1]];
                if (shared == slot) {
                    shared = -1;
                }
                first_free = std::min(first_free, (uint32_t) slot);
                ++n_free;
            }
        }
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;
    std::vector<slot_map>          streams;

    // The pools without a key, as sequence and pool index, for the next ubatch to compute.
    std::vector<std::pair<llama_seq_id, uint32_t>> new_pools;

    uint32_t n_slots_free() const {
        uint32_t res = 0;
        for (const auto & slots : streams) {
            res += slots.n_free;
        }
        return res;
    }
};

namespace {

// Large steps, so that the graph keeps its shape for thousands of tokens: a new shape costs far more than the scan of unused pools.
// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool, bool wide_ctx = true) {
    if (!wide_ctx && n_pool < 512u) {
        return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
    }
    return n_pool < 512u ? 512u : GGML_PAD(n_pool + 1, 2048u);
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

ggml_tensor * llama_memory_hybrid_idx::get_kpool_keys(int32_t il) const {
    return kpool_keys.at(il);
}

uint32_t llama_memory_hybrid_idx::kpool_n_slots() const {
    const uint32_t n_seq = mem_idx->get_n_stream() == 1 ? mem_idx->get_n_seq_max() : 1;
    return kpool_pad(mem_idx->get_size() / get_kpool() * std::min(get_kpool(), n_seq), mem_idx->get_size() >= 4096);
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 2048);
    return (uint32_t) (n_pool_stream * mem_idx->get_n_stream());
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update(llama_seq_id tree_seq, llama_pos tree_pos0) {
    GGML_ASSERT(mem_idx != nullptr);

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
        kpool_lay->streams.assign(n_stream_kv, kpool_layout::slot_map(kpool, mem_idx->get_size(), kpool_n_slots()));
    }

    auto & lay = *kpool_lay;

    const llama_seq_id n_seq = unified ? LLAMA_MAX_SEQ : (llama_seq_id) n_stream_kv;

    for (llama_seq_id s = 0; s < n_seq; ++s) {
        auto & sq = lay.seqs[s];

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : (uint32_t) s;

        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        size_t n_cells_same = sq.cells.size();
        size_t n_pools_same = sq.pools.size();
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                n_cells_same = sq.cells.size();
                n_pools_same = sq.pools.size();
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next    = 0;
            n_cells_same = 0;
            n_pools_same = 0;
            sq.pos_min   = sp.empty() ? 0 : sp.begin()->first;
        }

        // During a tree decode, exclude tentative tree cells (>= tree_pos0) from forming pools
        size_t n_poolable = sq.cells.size();
        if (tree_seq == s && tree_pos0 != POS_CLEAN) {
            const auto cut_tree = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(tree_pos0, uint32_t(0)));
            n_poolable = (size_t) (cut_tree - sq.cells.begin());
            while (!sq.pools.empty() && sq.pools.back() + kpool > n_poolable) {
                sq.pools.pop_back();
            }
            n_pools_same = std::min(n_pools_same, sq.pools.size());
            sq.j_next    = std::min<size_t>(sq.j_next, sq.pools.empty() ? 0 : sq.pools.back() + kpool);
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            for (; j + kpool <= n_poolable; j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= n_poolable) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        sq.cell_ids.resize(n_cells_same);
        for (size_t i = n_cells_same; i < sq.cells.size(); ++i) {
            sq.cell_ids.push_back((int32_t) sq.cells[i].second);
        }

        auto & slots = lay.streams[sq.strm];
        for (size_t i = n_pools_same; i < sq.slot_ids.size(); ++i) {
            slots.release(sq.slot_ids[i]);
        }
        sq.slot_ids.resize(n_pools_same);
        for (size_t i = n_pools_same; i < sq.pools.size(); ++i) {
            sq.slot_ids.push_back(slots.acquire(&sq.cell_ids[sq.pools[i]]));
        }

        sq.n_pooled = std::min(sq.n_pooled, n_pools_same);
        sq.n_direct = std::min(sq.n_direct, n_pools_same);
        for (; sq.n_direct < sq.pools.size() && sq.slot_ids[sq.n_direct] == (int32_t) sq.n_direct; ++sq.n_direct) {
            const int32_t * ids = &sq.cell_ids[sq.pools[sq.n_direct]];
            uint32_t k = 0;
            while (k < kpool && ids[k] == (int32_t) (sq.n_direct*kpool + k)) {
                ++k;
            }
            if (k < kpool) {
                break;
            }
        }
    }
    mem_idx_stale.fill(POS_CLEAN);

    lay.new_pools.clear();
    for (llama_seq_id s = 0; s < n_seq; ++s) {
        const auto & sq = lay.seqs[s];
        for (size_t i = sq.n_pooled; i < sq.pools.size(); ++i) {
            uint8_t & listed = lay.streams[sq.strm].listed[sq.slot_ids[i]];
            if (!listed) {
                listed = 1;
                lay.new_pools.emplace_back(s, (uint32_t) i);
            }
        }
    }
    for (const auto & [s, i] : lay.new_pools) {
        lay.streams[lay.seqs[s].strm].listed[lay.seqs[s].slot_ids[i]] = 0;
    }

    return lay;
}

void llama_memory_hybrid_idx::kpool_layout_done() {
    if (!kpool_lay) {
        return;
    }
    for (auto & sq : kpool_lay->seqs) {
        sq.n_pooled = sq.pools.size();
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        // worst case for graph reservation: full cache; direct is false when n_seq_max > 1 so non-direct buffers are reserved
        kpool_st.n_pool = mem->kpool_n_max();
        kpool_st.n_new  = std::max(mem->kpool_n_max(), 1u);
        kpool_st.direct = mem->get_mem_idx()->get_n_seq_max() == 1;
        i_kpool = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {}

bool llama_memory_hybrid_idx_context::next() {
    // Only a computed ubatch gets here, the pools of a failed one stay new.
    if (kpool_track()) {
        mem->kpool_layout_done();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (res && kpool_track()) {
        const auto & ub = get_ubatch();
        if (ub.has_tree && ub.n_tokens > 0) {
            mem->kpool_layout_update(ub.seq_id[0][0], ub.pos[0]);
        } else {
            mem->kpool_layout_update();
        }
        kpool_st = kpool_build_state(ub);
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, ggml_tensor * keys) :
    ctx(ctx),
    rows  (ggml_view_2d(ctx, k,    k->ne[0],    k->ne[1]*k->ne[2],       k->nb[1],    0)),
    pooled(ggml_view_2d(ctx, keys, keys->ne[0], keys->ne[1]*keys->ne[2], keys->nb[1], 0)) {}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_rows(ggml_tensor * cells) const {
    return ggml_get_rows(ctx, rows, cells);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * slots) const {
    return ggml_set_rows(ctx, pooled, values, slots);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::get_pooled(int64_t n_pool, ggml_tensor * slots) const {
    if (slots == nullptr) {
        return ggml_view_3d(ctx, pooled, pooled->ne[0], 1, n_pool, pooled->nb[1], pooled->nb[1], 0);
    }

    return ggml_reshape_3d(ctx, ggml_get_rows(ctx, pooled, slots), pooled->ne[0], 1, n_pool);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(ggml_context * ctx, int32_t il) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), mem->get_kpool_keys(il));
}

llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;

    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    const uint32_t n_new = (uint32_t) lay.new_pools.size();
    const uint32_t bound = ubatch.n_tokens/mem->get_kpool() + ubatch.n_seqs_unq;
    st.n_new = std::max({n_new, 1u, std::min({bound, mem->kpool_n_max(), n_new + lay.n_slots_free()})});

    // Enable in-place direct mode dynamically whenever a single contiguous sequence runs on stream 0 (even under --parallel N --kv-unified)
    if (ubatch.n_seqs_unq == 1 && !ubatch.has_tree) {
        const auto & sq = lay.seqs[ubatch.seq_id_unq[0]];
        st.direct = (sq.strm == 0 && sq.n_direct == sq.pools.size());
    }

    return st;
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(i_kpool == i_cur && "k-pool state read before apply()");

    return kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool, mem->get_mem_idx()->get_size() >= 4096);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new;
}

bool llama_memory_hybrid_idx_context::get_kpool_direct() const {
    return kpool_cur().direct;
}

void llama_memory_hybrid_idx_context::set_input_kpool_prefix_mask(ggml_tensor * mask, const llama_ubatch * ubatch) const {
    GGML_ASSERT(mem->get_kpool_by_order() && ggml_backend_buffer_is_host(mask->buffer));
    const auto & sinfo = sinfos_kpool[i_cur];
    const auto & layout = mem->kpool_layout_get();
    const uint32_t n_tps = sinfo.size();

    const auto fill = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        if (ubatch->has_tree) {
            const llama_pos pos0 = ubatch->pos[0];
            for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
                const auto & cells = layout.seqs[ubatch->seq_id[i][0]].cells;
                T * row = data + i*mask->ne[0];
                std::fill(row, row + mask->ne[0], drop);
                for (const auto & pc : cells) {
                    if (pc.first < pos0) {
                        row[pc.second] = keep;
                    } else {
                        break;
                    }
                }
                int32_t cur = (int32_t) i;
                while (cur >= 0) {
                    row[sinfo.idxs[0][cur]] = keep;
                    cur = ubatch->tree_parent[cur];
                }
            }
            return;
        }
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            const auto & cells = layout.seqs[ubatch->seq_id[i][0]].cells;
            const int64_t rank = kpool_rank(cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank >= 0);

            T * row = data + i*mask->ne[0];
            std::fill(row, row + mask->ne[0], drop);
            for (int64_t j = 0; j <= rank; ++j) {
                row[cells[j].second] = keep;
            }
        }
    };

    if (mask->type == GGML_TYPE_F16) {
        fill(static_cast<ggml_fp16_t *>(mask->data));
    } else {
        fill(static_cast<float *>(mask->data));
    }
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_slots, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_slots,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    for (const ggml_tensor * t : { pool_slots, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_slots, new_pool_pos }) {
        GGML_ASSERT(t == nullptr || ggml_backend_buffer_is_host(t->buffer));
    }

    const auto & lay = mem->kpool_layout_get();

    const bool    by_order = mem->get_kpool_by_order();
    const int64_t kpool    = mem->get_kpool();
    const int64_t kv_size  = mem->get_mem_idx()->get_size();
    const int64_t n_slots  = mem->kpool_n_slots();
    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_pool   = get_n_kpool();
    const int64_t n_new    = get_n_kpool_new();
    const bool    has_sel  = (pool_mask != nullptr && tail_idxs != nullptr);

    GGML_ASSERT(ggml_nelements(new_pool_idxs) == kpool*n_new && new_pool_slots->ne[0] == n_new);
    GGML_ASSERT(new_pool_pos == nullptr || new_pool_pos->ne[0] == 4*n_new);
    if (has_sel) {
        GGML_ASSERT((pool_slots != nullptr && pool_idxs != nullptr) || get_kpool_direct());
        GGML_ASSERT(pool_slots == nullptr || pool_slots->ne[0] == n_pool);
        GGML_ASSERT(pool_idxs  == nullptr || (pool_idxs->ne[0] == kpool && pool_idxs->ne[1] == n_pool));
        GGML_ASSERT(pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : n_pool) && pool_mask->ne[1] == n_tokens);
        GGML_ASSERT(tail_idxs->ne[0] == (ubatch->has_tree ? (kpool - 1 + n_tokens) : (kpool - 1)) && tail_idxs->ne[1] == n_tokens);
    }

    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nslot = (int64_t *) new_pool_slots->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new, 0);
    }

    int64_t i_new = 0;
    for (const auto & [s, k] : lay.new_pools) {
        const auto & sq = lay.seqs[s];
        const uint32_t j = sq.pools[k];

        for (int64_t m = 0; m < kpool; ++m) {
            nidx[i_new*kpool + m] = (int32_t) (sq.strm*kv_size + sq.cell_ids[j + m]);
        }
        nslot[i_new] = sq.strm*n_slots + sq.slot_ids[k];
        if (npos != nullptr) {
            const auto & e = mem->get_mem_idx()->get_cells(s).ext_get(sq.cells[j].second);
            npos[0*n_new + i_new] = sq.cells[j].first;
            npos[1*n_new + i_new] = e.y;
            npos[2*n_new + i_new] = e.x;
            npos[3*n_new + i_new] = sq.cells[j].first;
        }
        ++i_new;
    }

    {
        const auto & sq = lay.seqs[ubatch->seq_id[0][0]];
        const auto   it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        std::fill(nidx + i_new*kpool, nidx + n_new*kpool, (int32_t) (sq.strm*kv_size + it->second));
    }
    for (size_t strm = 0; strm < lay.streams.size(); ++strm) {
        const auto & slots = lay.streams[strm];
        for (int64_t slot = slots.first_free; slot < n_slots && i_new < n_new; ++slot) {
            if (slots.n_ref[slot] == 0) {
                nslot[i_new++] = strm*n_slots + slot;
            }
        }
    }
    GGML_ASSERT(i_new == n_new);

    if (!has_sel) {
        return;
    }

    const int32_t sentinel = (int32_t) get_idx()->get_n_kv();

    int32_t * pslot = pool_slots != nullptr ? (int32_t *) pool_slots->data : nullptr;
    int32_t * pidx  = pool_idxs  != nullptr ? (int32_t *) pool_idxs->data  : nullptr;

    std::array<int64_t, LLAMA_MAX_SEQ> pool_start{};
    int64_t ip = 0;
    for (uint32_t i = 0; i < ubatch->n_seqs_unq; ++i) {
        const auto & sq = lay.seqs[ubatch->seq_id_unq[i]];
        const int64_t n = sq.pools.size();
        pool_start[ubatch->seq_id_unq[i]] = ip;

        if (pslot != nullptr) {
            const int32_t slot0 = (int32_t) (sq.strm*n_slots);
            for (int64_t k = 0; k < n; ++k) {
                pslot[ip + k] = slot0 + sq.slot_ids[k];
            }
        }
        if (pidx != nullptr && by_order) {
            std::copy_n(sq.cell_ids.begin(), n*kpool, pidx + ip*kpool);
        } else if (pidx != nullptr) {
            for (int64_t k = 0; k < n; ++k) {
                std::copy_n(sq.cell_ids.begin() + sq.pools[k], kpool, pidx + (ip + k)*kpool);
            }
        }
        ip += n;
    }
    GGML_ASSERT(ip < n_pool);

    if (pslot != nullptr) {
        std::fill(pslot + ip, pslot + n_pool, 0);
    }
    if (pidx != nullptr) {
        std::fill(pidx + ip*kpool, pidx + n_pool*kpool, sentinel);
    }

    float * gm    = nullptr;
    int64_t n_sel = 0;
    int64_t n_top = 0;
    if (sel_mask != nullptr) {
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = sel_mask->ne[0];
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    const ggml_fp16_t keep = llama_cast<ggml_fp16_t>(0.0f);
    const ggml_fp16_t drop = llama_cast<ggml_fp16_t>(-INFINITY);

    for (int64_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const int64_t n_tail_slots = tail_idxs->ne[0];
        int32_t * tail = (int32_t *) tail_idxs->data + i*n_tail_slots;
        std::fill(tail, tail + n_tail_slots, sentinel);

        int64_t n_vis;
        if (ubatch->has_tree) {
            n_vis = (int64_t) sq.pools.size();
            const llama_pos pos0 = ubatch->pos[0];
            const auto & sinfo   = sinfos_kpool[i_cur];
            const auto cut_tree  = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pos0, uint32_t(0)));
            const size_t n_pre   = (size_t) (cut_tree - sq.cells.begin());
            const size_t n_pld   = sq.pools.size() * (size_t) kpool;
            int64_t k = 0;
            for (size_t j = n_pld; j < n_pre && k < n_tail_slots; ++j) {
                tail[k++] = (int32_t) sq.cells[j].second;
            }
            int32_t cur = (int32_t) i;
            while (cur >= 0 && k < n_tail_slots) {
                tail[k++] = (int32_t) sinfo.idxs[0][cur];
                cur = ubatch->tree_parent[cur];
            }
        } else if (by_order) {
            const auto &  sinfo = sinfos_kpool[i_cur];
            const int64_t n_tps = sinfo.size();
            const int64_t rank  = kpool_rank(sq.cells, p, sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank >= 0);

            n_vis = std::min<int64_t>(sq.pools.size(), (rank + 1)/kpool);
            for (int64_t k = 0; k < (rank + 1) % kpool; ++k) {
                tail[k] = sq.cell_ids[rank - k];
            }
        } else {
            n_vis = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin();
            for (int64_t k = 0; k < (p - sq.pos_min + 1) % kpool; ++k) {
                const auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair((llama_pos) (p - k), 0u));
                if (it != sq.cells.end() && it->first == p - k) {
                    tail[k] = (int32_t) it->second;
                }
            }
        }

        const int64_t p0 = pool_start[s];
        const int64_t p1 = p0 + n_vis;
        if (pool_mask->type == GGML_TYPE_I32) {
            int32_t * range = (int32_t *) pool_mask->data + 2*i;
            range[0] = (int32_t) p0;
            range[1] = (int32_t) p1;
        } else {
            GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
            ggml_fp16_t * row = (ggml_fp16_t *) pool_mask->data + i*n_pool;
            std::fill(row,      row + p0,     drop);
            std::fill(row + p0, row + p1,     keep);
            std::fill(row + p1, row + n_pool, drop);
        }

        if (gm != nullptr) {
            const int64_t n_live = std::min(n_vis, n_top);
            float * row = gm + i*n_sel;
            std::fill(row,                row + n_live*kpool, 0.0f);
            std::fill(row + n_live*kpool, row + n_top*kpool,  -INFINITY);
            for (int64_t k = 0; k < n_sel - n_top*kpool; ++k) {
                row[n_top*kpool + k] = tail[k] != sentinel ? 0.0f : -INFINITY;
            }
        }
    }
}
