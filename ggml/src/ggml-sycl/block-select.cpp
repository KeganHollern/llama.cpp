#include "block-select.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "block-select-kernels.hpp"
#include "fusion.hpp"
#include "ggml-impl.h"

#include <cstring>

using namespace ggml_sycl_block_select;

namespace {
struct select_nodes {
    ggml_tensor * score;
    ggml_tensor * top_k;
    ggml_tensor * list;
    ggml_tensor * mask;
    int           n_nodes;
};
}

static bool is_top_k_rows(const ggml_tensor * t) {
    const char * id = t->op == GGML_OP_CUSTOM ? ggml_internal_op_id(t) : nullptr;
    return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0;
}

static bool find_nodes(const ggml_cgraph * cgraph, int i, select_nodes & n) {
    int at[4], end = i;
    for (int & idx : at) {
        while (end < cgraph->n_nodes && ggml_sycl_is_idle(cgraph->nodes[end])) {
            ++end;
        }
        if (end == cgraph->n_nodes) {
            return false;
        }
        idx = end++;
    }
    ggml_tensor * first = cgraph->nodes[at[2]], * second = cgraph->nodes[at[3]];
    const bool    list_first = first->type == GGML_TYPE_I32;
    n = { cgraph->nodes[at[0]], cgraph->nodes[at[1]], list_first ? first : second, list_first ? second : first, end - i };
    // the lists are the only readers of the scores and of the best blocks, which the launches do not store
    return n.score->op == GGML_OP_LIGHTNING_INDEXER && n.top_k->op == GGML_OP_TOP_K && n.top_k->src[0] == n.score && is_top_k_rows(first) && is_top_k_rows(second) &&
           ggml_node_has_n_uses(cgraph, at[0], 3) && ggml_node_has_n_uses(cgraph, at[1], 2);
}

static bool can_run(const ggml_backend_sycl_context & ctx, const select_nodes & n) {
    const ggml_tensor * q        = n.score->src[0];
    const ggml_tensor * keys     = n.score->src[1];
    const ggml_tensor * weight   = n.score->src[2];
    const ggml_tensor * visible  = n.score->src[3];
    const ggml_tensor * extra    = n.list->src[3];
    const int64_t       n_tokens = q->ne[2], n_blocks = keys->ne[2], n_best = n.top_k->ne[0], n_entries = n.list->ne[0];
    if (!g_ggml_sycl_k8_block_select || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device)) {
        return false;
    }
    if (q->ne[0] != DIM || q->ne[1] != HEADS || n_tokens > MAX_TOKENS || q->ne[3] != 1 || q->nb[0] != sizeof(float) || q->nb[1] % sizeof(float) != 0 || q->nb[2] % sizeof(float) != 0 || !ggml_is_contiguous(weight)) {
        return false;
    }
    if (keys->type != GGML_TYPE_Q8_0 || !ggml_is_contiguous(keys) || (uintptr_t) keys->data % 8 != 0 || n_blocks % CHUNK != 0 || n_blocks > MAX_BLOCKS || visible->type != GGML_TYPE_I32 || !ggml_is_contiguous(visible)) {
        return false;
    }
    for (const ggml_tensor * t : { n.list, n.mask }) {
        const int32_t * params = (const int32_t *) &t->op_params[GGML_INTERNAL_OP_PARAMS];
        if (params[0] != ggml_get_op_params_i32(n.list, GGML_INTERNAL_OP_PARAMS) || params[1] != 1 || params[2] != CELLS || t->src[0] != n.top_k || t->src[1] != n.score || t->src[2] != nullptr || t->src[3] != extra ||
                t->ne[0] != n_entries || t->ne[1] != n_tokens || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    return n.list->type == GGML_TYPE_I32 && n.mask->type == GGML_TYPE_F16 && extra != nullptr && extra->type == GGML_TYPE_I32 && ggml_is_contiguous(extra) &&
           n_best <= MAX_BEST && n_best % BATCH == 0 && n_entries >= n_best * CELLS + extra->ne[0] && (n_entries - n_best * CELLS) % (BATCH * CELLS) == 0;
}

static bool are_outputs_apart(const select_nodes & n) {
    const ggml_tensor * inputs[] = { n.score->src[0], n.score->src[1], n.score->src[2], n.score->src[3], n.list->src[3] };
    for (const ggml_tensor * out : { n.score, n.list, n.mask }) {
        for (const ggml_tensor * in : inputs) {
            if (!ggml_sycl_spans_disjoint(out, in)) {
                return false;
            }
        }
    }
    return ggml_sycl_spans_disjoint(n.score, n.list) && ggml_sycl_spans_disjoint(n.score, n.mask) && ggml_sycl_spans_disjoint(n.list, n.mask);
}

static bool match(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, select_nodes & n) {
    return find_nodes(cgraph, i, n) && can_run(ctx, n) && are_outputs_apart(n);
}

int ggml_sycl_match_block_select(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    select_nodes n;
    return match(ctx, cgraph, i, n) ? n.n_nodes : 0;
}

int ggml_sycl_try_fuse_block_select(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    select_nodes n;
    if (!match(ctx, cgraph, i, n)) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, n.mask, /*num_src=*/4);
    const ggml_tensor *         q = n.score->src[0];
    ggml_sycl_pool_alloc<float> maxima(ctx.pool(), REGIONS * MAX_TOKENS * MAX_SLOTS);

    selection s;
    s.n_tokens  = (int) q->ne[2];
    s.n_blocks  = (int) n.score->ne[0];
    s.n_best    = (int) n.top_k->ne[0];
    s.n_cells   = ggml_get_op_params_i32(n.list, GGML_INTERNAL_OP_PARAMS);
    s.n_extra   = (int) n.list->src[3]->ne[0];
    s.n_entries = (int) n.list->ne[0];
    s.q         = static_cast<const float *>(q->data);
    s.q_head    = q->nb[1] / sizeof(float);
    s.q_token   = q->nb[2] / sizeof(float);
    s.weight    = static_cast<const float *>(n.score->src[2]->data);
    s.keys      = static_cast<const uint8_t *>(n.score->src[1]->data);
    s.visible   = static_cast<const int32_t *>(n.score->src[3]->data);
    s.extra     = static_cast<const int32_t *>(n.list->src[3]->data);
    s.scores    = static_cast<float *>(n.score->data);
    s.maxima    = maxima.get();
    s.list      = static_cast<int32_t *>(n.list->data);
    s.mask      = static_cast<sycl::half *>(n.mask->data);
    launch_scores(*ctx.stream(), s);
    launch_select(*ctx.stream(), s);
    return n.n_nodes;
}

#else

int ggml_sycl_match_block_select(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

int ggml_sycl_try_fuse_block_select(ggml_backend_sycl_context &, ggml_cgraph *, int) {
    return 0;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
