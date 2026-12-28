#include "fusion.hpp"
#include "binbcast.hpp"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static size_t sycl_tensor_span_bytes(const ggml_tensor * t) {
    if (ggml_is_empty(t)) {
        return 0;
    }
    size_t span = ggml_type_size(t->type);
    const int64_t blck = ggml_blck_size(t->type);
    if (t->ne[0] > blck) {
        span += ((size_t) (t->ne[0] - 1) / (size_t) blck) * t->nb[0];
    }
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            span += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return std::max(span, ggml_nbytes(t));
}

bool ggml_sycl_spans_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return true;
    }
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b->data);
    return ab + sycl_tensor_span_bytes(a) <= bb || bb + sycl_tensor_span_bytes(b) <= ab;
}

const ggml_tensor * ggml_sycl_view_root(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

bool ggml_sycl_is_idle(const ggml_tensor * node) {
    return ggml_is_empty(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW ||
           node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE;
}

static int sycl_node_idx(const ggml_cgraph * cgraph, const ggml_tensor * t, int lo, int hi) {
    for (int j = std::max(lo, 0); j < std::min(hi, cgraph->n_nodes); ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_op op) {
    const ggml_tensor * t = node != nullptr && node->src[i] != nullptr ? ggml_sycl_view_root(node->src[i]) : nullptr;
    return t != nullptr && t->op == op ? t : nullptr;
}

const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_unary_op op) {
    const ggml_tensor * t = ggml_sycl_source(node, i, GGML_OP_UNARY);
    return t != nullptr && ggml_get_unary_op(t) == op ? t : nullptr;
}

bool ggml_sycl_is_whole(const ggml_tensor * t, const ggml_tensor * of) {
    return ggml_sycl_view_root(t) == of && t->view_offs == 0 && ggml_nelements(t) == ggml_nelements(of) && ggml_is_contiguous(t) && ggml_is_contiguous(of);
}

static bool sycl_is_store(const ggml_tensor * node) {
    return !ggml_sycl_is_idle(node) && node->view_src != nullptr;
}

int ggml_sycl_gather_run(ggml_cgraph * cgraph, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, ggml_backend_graph_optimize_params * params) {
    using tensor_set = std::unordered_set<const ggml_tensor *>;

    const int last  = sycl_node_idx(cgraph, nodes.back(), 0, cgraph->n_nodes);
    int       first = last;
    for (const ggml_tensor * t : nodes) {
        const int j = sycl_node_idx(cgraph, t, 0, last + 1);
        if (j < 0) {
            return -1;
        }
        first = std::min(first, j);
    }

    const auto reads = [](const ggml_tensor * t, const tensor_set & set) {
        return std::any_of(t->src, t->src + GGML_MAX_SRC, [&](const ggml_tensor * src) { return src != nullptr && set.count(src) > 0; });
    };
    const auto add_memory = [](const ggml_tensor * t, tensor_set & set) {
        for (const ggml_tensor * src : t->src) {
            if (src != nullptr) {
                set.insert(ggml_sycl_view_root(src));
            }
        }
    };
    tensor_set                 members(nodes.begin(), nodes.end()), readable(outputs.begin(), outputs.end()), late;
    tensor_set                 run_memory, late_memory;  // that the nodes so far have read
    std::vector<ggml_tensor *> before, run, after;
    for (int j = first; j <= last; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (members.count(t) == 0 && ggml_sycl_is_idle(t) && reads(t, members) && !reads(t, late)) {
            members.insert(t);
            if (reads(t, readable)) {
                readable.insert(t);
            }
        }
        if (members.count(t) > 0) {
            if (reads(t, late) || (sycl_is_store(t) && late_memory.count(ggml_sycl_view_root(t)) > 0)) {
                return -1;
            }
            run.push_back(t);
            add_memory(t, run_memory);
        } else if (reads(t, members) || reads(t, late)) {
            // this node reads a result of the run, so it moves behind it
            const bool allowed = std::all_of(t->src, t->src + GGML_MAX_SRC, [&](const ggml_tensor * src) { return src == nullptr || members.count(src) == 0 || readable.count(src) > 0; });
            if (!allowed || sycl_is_store(t)) {
                return -1;
            }
            after.push_back(t);
            late.insert(t);
            add_memory(t, late_memory);
        } else {
            if (sycl_is_store(t) && (run_memory.count(ggml_sycl_view_root(t)) > 0 || late_memory.count(ggml_sycl_view_root(t)) > 0)) {
                return -1;
            }
            before.push_back(t);
        }
    }

    ggml_tensor ** to = cgraph->nodes + first;
    for (const auto * part : { &before, &run, &after }) {
        to = std::copy(part->begin(), part->end(), to);
    }
    for (const ggml_tensor * t : run_memory) {
        if (members.count(t) == 0) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), run.back());
        }
    }
    return last - (int) after.size();
}

int ggml_sycl_match_run(const ggml_cgraph * cgraph, int i, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, const ggml_tensor * updated, const std::vector<const ggml_tensor *> & scratch) {
    std::vector<const ggml_tensor *> written = outputs;
    written.insert(written.end(), scratch.begin(), scratch.end());

    std::unordered_map<const ggml_tensor *, int> uses;  // of the nodes in the run
    size_t                                       n_found = 0;
    int                                          end     = i;
    while (n_found < nodes.size()) {
        if (end == cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * t       = cgraph->nodes[end++];
        const bool          is_idle = ggml_sycl_is_idle(t);
        if (!is_idle) {
            if (std::find(nodes.begin(), nodes.end(), t) == nodes.end()) {
                return 0;
            }
            ++n_found;
        }
        for (const ggml_tensor * src : t->src) {
            if (src == nullptr) {
                continue;
            }
            const auto it = uses.find(src);
            if (it != uses.end()) {
                ++it->second;
            }
            const ggml_tensor * memory    = ggml_sycl_view_root(src);
            const bool          is_target = sycl_is_store(t) && memory == ggml_sycl_view_root(t);
            if (is_idle || is_target || memory == updated || uses.count(memory) > 0) {
                continue;
            }
            if (!std::all_of(written.begin(), written.end(), [&](const ggml_tensor * out) { return ggml_sycl_spans_disjoint(out, src); })) {
                return 0;
            }
        }
        uses.emplace(t, 0);
    }
    for (size_t a = 0; a < written.size(); ++a) {
        for (size_t b = a + 1; b < written.size(); ++b) {
            if (!ggml_sycl_spans_disjoint(written[a], written[b])) {
                return 0;
            }
        }
    }
    const auto is_output = [&](const ggml_tensor * t) { return std::find(outputs.begin(), outputs.end(), t) != outputs.end(); };
    for (int j = i; j < end; ++j) {
        const ggml_tensor * t = cgraph->nodes[j], * memory = ggml_sycl_view_root(t);
        // the views of other tensors do not matter
        if (is_output(t) || is_output(memory) || (ggml_sycl_is_idle(t) && uses.count(memory) == 0)) {
            continue;
        }
        if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || uses[t] != ggml_node_get_use_count(cgraph, j)) {
            return 0;
        }
    }
    return end - i;
}

bool ggml_sycl_has_scale(const ggml_tensor * mul_mat) {
    return ggml_get_src_scale(mul_mat, 0) != nullptr || ggml_get_src_scale(mul_mat, 1) != nullptr;
}

bool ggml_sycl_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    return a->data == b->data || ggml_sycl_spans_disjoint(a, b);
}

// mul_mat(gate) + mul_mat(up) + GLU: graph shape and tensor properties only. Backend state
// (weight layout, split buffers, DMMV) is checked by ggml_sycl_op_mul_mat_glu_fused().

static const ggml_tensor * sycl_other_src(const ggml_tensor * bin, const ggml_tensor * known) {
    return bin->src[0] == known ? bin->src[1] : bin->src[1] == known ? bin->src[0] : nullptr;
}


static bool sycl_rope_params_ok(const ggml_tensor * rope, bool allow_f16_src, bool allow_q8_dst, const ggml_tensor * sr) {
    const int mode   = ggml_get_op_params_i32(rope, 2);
    const int n_dims = ggml_get_op_params_i32(rope, 1);
    const int n_offs = ggml_get_op_params_i32(rope, 15);
    if (rope->src[0]->ne[0] % 2 != 0 || n_dims % 2 != 0 || n_offs != 0 ||
            rope->src[1]->type != GGML_TYPE_I32 ||
            (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
             mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE)) {
        return false;
    }
    if (mode & GGML_ROPE_TYPE_MROPE) {
        const int32_t * sections = (const int32_t *) rope->op_params + 11;
        if ((sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) ||
                sections[0] + sections[1] + sections[2] + sections[3] <= 0) {
            return false;
        }
    }
    if (!allow_f16_src && rope->src[0]->type != GGML_TYPE_F32) {
        return false;
    }
    if (rope->src[0]->type != GGML_TYPE_F32 && rope->src[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (sr != nullptr) {
        if (rope->src[0]->ne[3] != 1 || sr->src[1]->type != GGML_TYPE_I64) {
            return false;
        }
        if (sr->type == GGML_TYPE_Q8_0) {
            return allow_q8_dst && rope->src[0]->ne[0] % QK8_0 == 0 && rope->src[0]->ne[0] <= 512 &&
                   sr->nb[1] % sizeof(block_q8_0) == 0;
        }
        return sr->type == GGML_TYPE_F32 || sr->type == GGML_TYPE_F16;
    }
    return rope->type == GGML_TYPE_F32 || rope->type == GGML_TYPE_F16;
}


int ggml_sycl_match_kpool_rope_set_rows(const ggml_cgraph * cgraph, int i, ggml_sycl_kpool_nodes & k) {
    if (!g_ggml_sycl_enable_fusion || i + 12 >= cgraph->n_nodes || cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return -1;
    }
    const ggml_tensor * rows   = cgraph->nodes[i];
    const ggml_tensor * pooled = cgraph->nodes[i + 1];
    const int64_t       n_dims = pooled->ne[0], n_members = pooled->ne[1], n_new = pooled->ne[2];
    if (pooled->op != GGML_OP_RESHAPE || pooled->src[0] != rows || pooled->ne[3] != 1 || n_members < 2 || n_members > 8 || n_dims != rows->ne[0] || n_members * n_new != rows->ne[1] ||
        rows->ne[2] != 1 || rows->ne[3] != 1 || !ggml_is_contiguous(pooled)) {
        return -1;
    }

    const int           first_view = i + 2, idx_scale = first_view + 2 * (int) n_members;
    const ggml_tensor * sum = nullptr;
    if (idx_scale + 6 >= cgraph->n_nodes) {
        return -1;
    }
    for (int m = 0; m < n_members; ++m) {
        const ggml_tensor * view = cgraph->nodes[first_view + 2 * m];
        const ggml_tensor * next = cgraph->nodes[first_view + 2 * m + 1];
        if (view->op != GGML_OP_VIEW || view->src[0] != pooled || view->view_offs != (size_t) m * pooled->nb[1] || view->ne[0] != n_dims || ggml_nrows(view) != n_new || view->nb[1] != pooled->nb[2] ||
            (m == 0 ? next->op != GGML_OP_CONT || next->src[0] != view : next->op != GGML_OP_ADD || sycl_other_src(next, sum) != view)) {
            return -1;
        }
        sum = next;
    }

    static constexpr ggml_op tail[] = { GGML_OP_SCALE, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE, GGML_OP_RESHAPE };
    for (int t = 0; t < 6; ++t) {
        const ggml_tensor * node = cgraph->nodes[idx_scale + t];
        if (node->op != tail[t] || node->type != GGML_TYPE_F32 || (node->src[0] != sum && (node->op != GGML_OP_MUL || node->src[1] != sum))) {
            return -1;
        }
        sum = node;
    }
    k.raw     = rows->src[0];
    k.members = rows->src[1];
    k.scale   = cgraph->nodes[idx_scale];
    k.norm    = cgraph->nodes[idx_scale + 1];
    k.gamma   = sycl_other_src(cgraph->nodes[idx_scale + 2], k.norm);
    k.rope    = cgraph->nodes[idx_scale + 4];

    int idx_store = idx_scale + 6;
    while (idx_store < cgraph->n_nodes - 1 && ggml_sycl_is_idle(cgraph->nodes[idx_store]) && idx_store < idx_scale + 8) {
        ++idx_store;
    }
    k.store = cgraph->nodes[idx_store];
    if (k.store->op != GGML_OP_SET_ROWS || k.store->src[0] != sum) {
        return -1;
    }
    const ggml_tensor * slots = k.store->src[1];
    const auto is_table = [&](const ggml_tensor * t) { return t->ne[0] == n_dims && t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == ggml_type_size(t->type); };
    const bool are_types_ok = k.raw->type == k.store->type && (k.raw->type == GGML_TYPE_F16 || (k.raw->type == GGML_TYPE_Q8_0 && n_dims % QK8_0 == 0 && k.raw->nb[1] % sizeof(block_q8_0) == 0 && k.store->nb[1] % sizeof(block_q8_0) == 0));
    if (!are_types_ok || !is_table(k.raw) || !is_table(k.store) || ggml_get_op_params_f32(k.scale, 1) != 0.0f || k.gamma == nullptr || k.gamma == k.norm || k.gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(k.gamma) ||
        k.gamma->ne[0] != n_dims || ggml_nrows(k.gamma) != 1 || k.rope->ne[0] != n_dims || k.rope->ne[1] != 1 || k.rope->ne[2] != n_new || !sycl_rope_params_ok(k.rope, false, true, nullptr) ||
        k.members->type != GGML_TYPE_I32 || !ggml_is_contiguous(k.members) || ggml_nelements(k.members) != n_members * n_new || slots->type != GGML_TYPE_I64 || !ggml_is_contiguous(slots) || ggml_nelements(slots) != n_new ||
        n_dims > 512 || n_new > 65535) {
        return -1;
    }

    std::vector<const ggml_tensor *> nodes;
    for (int j = i; j <= idx_store; ++j) {
        if (!ggml_sycl_is_idle(cgraph->nodes[j])) {
            nodes.push_back(cgraph->nodes[j]);
        }
    }
    return ggml_sycl_match_run(cgraph, i, nodes, { k.store }) > 0 ? idx_store : -1;
}



// mul_mat(gate) + mul_mat(up) + GLU: graph shape and tensor properties only. Backend state
// (weight layout, split buffers, DMMV) is checked by ggml_sycl_op_mul_mat_glu_fused().
static bool ggml_sycl_should_fuse_mul_mat_glu(const ggml_tensor * gate, const ggml_tensor * up,
                                              const ggml_tensor * glu) {
    // the fused epilogue implements these two; the rest fall back to the standalone GLU kernels
    const ggml_glu_op glu_op = ggml_get_glu_op(glu);
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    // the kernel always treats src[0] as the activated operand and src[1] as the multiplier
    if (ggml_get_op_params_i32(glu, 1) /* swapped */) {
        return false;
    }

    if (ggml_get_src_scale(gate, 0) != nullptr || ggml_get_src_scale(up, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * wu  = up->src[0];
    const ggml_tensor * wg  = gate->src[0];
    const ggml_tensor * act = up->src[1];

    // one activation and one output indexing must serve both weights; the block types
    // may differ, since the plain-layout fused kernel runs each operand's own vec_dot
    // (different types then imply different byte strides, so only the shape must agree)
    if (!ggml_are_same_shape(wu, wg)) {
        return false;
    }
    if (act != gate->src[1]) {
        return false;
    }

    // fused K-quant GEMVs walk whole QK_K super-blocks: the reorder kernel covers same-type
    // q4_K, the plain-layout kernel covers q5_K / iq4_xs pairs incl. mixed gate/up types
    const bool reorder_pair = wu->type == GGML_TYPE_Q4_K && wg->type == GGML_TYPE_Q4_K;
    const bool plain_pair   = (wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_IQ4_XS) &&
                            (wg->type == GGML_TYPE_Q5_K || wg->type == GGML_TYPE_IQ4_XS);
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    // same-type pairs of the types of the XMX kernels, which also take a few more columns
    // (the XMX kernels walk whole QK_K super-blocks, so they need rows of a multiple of QK_K)
    const bool xmx_pair = wu->type == wg->type && ggml_sycl_xmx_supports_type(wu->type) && wu->ne[0] % QK_K == 0;
#else
    const bool xmx_pair = false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
    // the ESIMD kernel covers same-type q2_K..q6_K and q8_0, single column only (as unfused DMMV)
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    const bool esimd_pair   = g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
                            (wu->type == GGML_TYPE_Q2_K || wu->type == GGML_TYPE_Q3_K || wu->type == GGML_TYPE_Q4_K ||
                             wu->type == GGML_TYPE_Q5_K || wu->type == GGML_TYPE_Q6_K || wu->type == GGML_TYPE_Q8_0);
#else
    const bool esimd_pair   = false;
#endif
#ifdef GGML_SYCL_HAS_BF16
    const bool bf16_pair = wu->type == GGML_TYPE_BF16 && wg->type == GGML_TYPE_BF16 && act->ne[1] <= 32;
#else
    const bool bf16_pair = false;
#endif
    // q8_0 rows are walked in 32-wide blocks, bf16 in 16-wide blocks
    const int64_t row_align = bf16_pair ? 16 : (esimd_pair && wu->type == GGML_TYPE_Q8_0 ? QK8_0 : QK_K);
    if ((!reorder_pair && !plain_pair && !xmx_pair && !esimd_pair && !bf16_pair) || wu->ne[0] % row_align != 0) {
        return false;
    }

    // one 2D reorder-layout matrix in, a plain column stride out: no broadcast or padding
    if (!ggml_is_contiguous(wu) || !ggml_is_contiguous(wg) || !ggml_is_contiguous(act) ||
        !ggml_is_contiguous(glu)) {
        return false;
    }
    if (act->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32) {
        return false;
    }
    if (act->ne[2] != 1 || act->ne[3] != 1 || wu->ne[2] != 1 || wu->ne[3] != 1) {
        return false;
    }
    // the kernel writes rows [0, wu->ne[1]) of each glu column, strided by glu->ne[0]
    if (glu->ne[0] != wu->ne[1] || glu->ne[1] != act->ne[1]) {
        return false;
    }
    // mat-vec only: one column per decoded token, up to the batch the reorder kernels cover
    const int max_cols = bf16_pair ? 32 : (xmx_pair ? std::max(MMVQ_MAX_BATCH_SIZE, g_ggml_sycl_xmx_glu_max_cols) : MMVQ_MAX_BATCH_SIZE);
    if (act->ne[1] > max_cols) {
        return false;
    }

    return true;
}

// the unary ops the fused unary chains in element_wise.cpp have a functor for
static bool ggml_sycl_fused_unary_has_kernel(ggml_unary_op unary_op) {
    return unary_op == GGML_UNARY_OP_SILU || unary_op == GGML_UNARY_OP_SIGMOID ||
           unary_op == GGML_UNARY_OP_SOFTPLUS;
}

bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    if (!g_ggml_sycl_enable_fusion) {
        return false;
    }

    // gate and up are siblings, not a chain, so ggml_can_fuse cannot express this: use the
    // subgraph form with the GLU as the only materialised output.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_MUL_MAT && ops.begin()[1] == GGML_OP_MUL_MAT &&
        ops.begin()[2] == GGML_OP_GLU) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * glu  = cgraph->nodes[node_idx + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];

        // don't assume which of the two mat-muls is the gate; infer it from the GLU's operands
        const bool ok = (gate == cgraph->nodes[node_idx] && up == cgraph->nodes[node_idx + 1]) ||
                        (gate == cgraph->nodes[node_idx + 1] && up == cgraph->nodes[node_idx]);
        if (!ok) {
            return false;
        }

        return ggml_sycl_should_fuse_mul_mat_glu(gate, up, glu);
    }

    // the residual sum stays materialised (a later residual add reads it), so ggml_can_fuse cannot
    // express this either: the add and the mul are the subgraph's outputs
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_RMS_NORM &&
        ops.begin()[2] == GGML_OP_MUL) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }

        const ggml_tensor * add = cgraph->nodes[node_idx];
        if (cgraph->nodes[node_idx + 1]->src[0] != add) {
            return false;
        }

        // the fused kernel does not broadcast the add
        if (add->src[0]->type != GGML_TYPE_F32 || add->src[1]->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(add->src[0], add) || !ggml_are_same_shape(add->src[1], add)) {
            return false;
        }

        return ggml_sycl_can_fuse(cgraph, node_idx + 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {});
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3 || ops.size() == 4) &&
        ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        if (ops.size() >= 3 && ops.begin()[2] != GGML_OP_ADD) {
            return false;
        }
        if (ops.size() == 4 && ops.begin()[3] != GGML_OP_MUL) {
            return false;
        }

        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * add      = ops.size() >= 3 ? cgraph->nodes[node_idx + 2] : nullptr;
        const ggml_tensor * mul2     = ops.size() == 4 ? cgraph->nodes[node_idx + 3] : nullptr;

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        // if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        const ggml_tensor * mul_w = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];
        // the fused kernel indexes the weight as mul[col], so it must span ncols contiguously
        if (mul_w->ne[0] != rms_norm->ne[0] || mul_w->nb[0] != ggml_type_size(mul_w->type)) {
            return false;
        }

        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add != nullptr) {
            if (add->src[0]->type != GGML_TYPE_F32 ||
                add->src[1]->type != GGML_TYPE_F32 ||
                add->type != GGML_TYPE_F32) {
                return false;
            }

            // the fused kernel indexes the residual as add[col] and does not broadcast it
            const ggml_tensor * add_w = (add->src[0] == mul) ? add->src[1] : add->src[0];
            if (!ggml_are_same_shape(add_w, add)) {
                return false;
            }

            if (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1])) {
                return false;
            }
        }

        if (mul2 != nullptr) {
            if (mul2->src[0]->type != GGML_TYPE_F32 || mul2->src[1]->type != GGML_TYPE_F32 ||
                mul2->type != GGML_TYPE_F32) {
                return false;
            }
            const ggml_tensor * os = (mul2->src[0] == add) ? mul2->src[1] : mul2->src[0];
            if (os == add || ggml_nelements(os) != 1 || !ggml_are_same_shape(add, mul2) || !ggml_is_contiguous(mul2)) {
                return false;
            }
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE &&
        ops.begin()[2] == GGML_OP_MUL) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 2];
        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32) {
            return false;
        }
        float bias = 0.0f;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
        if (bias != 0.0f) {
            return false;
        }
        if (scale == mul->src[1] && !ggml_are_same_shape(mul->src[0], scale)) {
            return false;
        }
        const ggml_tensor * mul_w = (mul->src[0] == scale) ? mul->src[1] : mul->src[0];
        if (mul_w->ne[0] != rms_norm->ne[0] || mul_w->nb[0] != ggml_type_size(mul_w->type)) {
            return false;
        }
        if (!ggml_is_contiguous_rows(rms_norm->src[0]) || !ggml_is_contiguous_rows(mul->src[0]) ||
            !ggml_is_contiguous_rows(mul->src[1]) || !ggml_is_contiguous_rows(mul)) {
            return false;
        }
        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_ADD) {
        const ggml_tensor * add0 = cgraph->nodes[node_idx];
        const ggml_tensor * add1 = cgraph->nodes[node_idx + 1];
        // ggml_can_fuse already guarantees add1 consumes add0 and that add0 has a single use.
        // Keep the CUDA association: the running sum is src0 of the next ADD so the fused
        // float fold matches two sequential add() launches.
        if (add1->src[0] != add0) {
            return false;
        }

        const ggml_tensor * c = add1->src[1];
        if (!ggml_sycl_add_kernel_supports(add0->src[0]->type, add0->src[1]->type, add0->type) ||
            !ggml_sycl_add_kernel_supports(add0->type, c->type, add1->type)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL &&
        unary_ops.size() == 1) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 1];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }

        // one row stride per source comes from nb[1], so rows must be contiguous and equally
        // shaped; the destination is written flat, so it must be fully contiguous
        if (!ggml_is_contiguous_1(unary->src[0]) || !ggml_is_contiguous_1(other) ||
            !ggml_are_same_shape(other, unary) || !ggml_is_contiguous(mul)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY &&
        unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 1];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        const bool type_ok = ssm_conv->type == GGML_TYPE_F32
#ifdef GGML_SYCL_HAS_BF16
            || ssm_conv->type == GGML_TYPE_BF16
#endif
            ;
        if (!type_ok || silu->type != ssm_conv->type) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        return true;
    }

    // ADD(bias) + UNARY + MUL(scale): the delta-net alpha gate, softplus(alpha + dt) * a.
    // The broadcast is what stops the same-shape UNARY + MUL branch above firing past one token.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_UNARY &&
        ops.begin()[2] == GGML_OP_MUL && unary_ops.size() == 1) {
        const ggml_tensor * add   = cgraph->nodes[node_idx];
        const ggml_tensor * unary = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul   = cgraph->nodes[node_idx + 2];

        const ggml_unary_op unary_op = ggml_get_unary_op(unary);
        if (unary_op != unary_ops.begin()[0]) {
            return false;
        }

        if (!ggml_sycl_fused_unary_has_kernel(unary_op)) {
            return false;
        }

        // ggml_can_fuse() has already pinned the chain: unary consumes add, mul consumes
        // unary, add and unary have one use each, and all three have the same shape
        const ggml_tensor * a     = add->src[0];
        const ggml_tensor * bias  = add->src[1];
        const ggml_tensor * scale = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];

        if (a->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }

        // the activation and the destination are indexed flat
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(mul) || !ggml_are_same_shape(a, mul)) {
            return false;
        }

        // the kernel reads the bias and the scale as v[col], so each must be a single
        // contiguous row spanning ne0
        if (bias->ne[0] != a->ne[0] || scale->ne[0] != a->ne[0] ||
            ggml_nrows(bias) != 1 || ggml_nrows(scale) != 1 ||
            !ggml_is_contiguous(bias) || !ggml_is_contiguous(scale)) {
            return false;
        }

        // the 32-bit fastdiv is inexact past 2^31; decline, the unfused path handles it
        if (ggml_nelements(mul) >= ((int64_t) 1 << 31)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD &&
        ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx + 2];

        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }
        const bool type_ok = ssm_conv->type == GGML_TYPE_F32
#ifdef GGML_SYCL_HAS_BF16
            || ssm_conv->type == GGML_TYPE_BF16
#endif
            ;
        if (!type_ok || add->type != ssm_conv->type || silu->type != ssm_conv->type) {
            return false;
        }
        // the fused kernel writes the SiLU output with dense strides, so it must be contiguous
        if (!ggml_is_contiguous(silu)) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx + 1];
        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }
        // the fused kernel reads/writes rows flat like the unfused pair
        if (!ggml_is_contiguous_rows(rms_norm) || !ggml_is_contiguous_rows(scale)) {
            return false;
        }
        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_L2_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * l2_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * src0    = l2_norm->src[0];
        if (src0->type != GGML_TYPE_F32 || l2_norm->type != GGML_TYPE_F32 ||
            scale->src[0] != l2_norm || scale->type != GGML_TYPE_F32) {
            return false;
        }
        float bias = 0.0f;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
        if (bias != 0.0f) {
            return false;
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (src0->nb[d] % sizeof(float) != 0 || scale->nb[d] % sizeof(float) != 0) {
                return false;
            }
        }
        return true;
    }

    if ((ops.size() == 3 || ops.size() == 4) && ops.begin()[0] == GGML_OP_MUL && ops.begin()[1] == GGML_OP_L2_NORM &&
        ops.begin()[2] == GGML_OP_SCALE && (ops.size() == 3 || ops.begin()[3] == GGML_OP_MUL)) {
        const ggml_tensor * mul      = cgraph->nodes[node_idx];
        const ggml_tensor * l2_norm  = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale    = cgraph->nodes[node_idx + 2];
        const ggml_tensor * post_mul = ops.size() == 4 ? cgraph->nodes[node_idx + 3] : nullptr;
        const ggml_tensor * out      = post_mul ? post_mul : scale;
        if (l2_norm->src[0] != mul || scale->src[0] != l2_norm ||
            mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || l2_norm->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
            out->type != GGML_TYPE_F32) {
            return false;
        }
        float bias = 0.0f;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
        if (bias != 0.0f) {
            return false;
        }
        const ggml_tensor * x = ggml_are_same_shape(mul->src[0], mul) ? mul->src[0] :
                                ggml_are_same_shape(mul->src[1], mul) ? mul->src[1] : nullptr;
        if (x == nullptr) {
            return false;
        }
        const ggml_tensor * w = (x == mul->src[0]) ? mul->src[1] : mul->src[0];
        const ggml_tensor * tau = nullptr;
        if (post_mul != nullptr) {
            if (post_mul->src[0] != scale && post_mul->src[1] != scale) {
                return false;
            }
            tau = (post_mul->src[0] == scale) ? post_mul->src[1] : post_mul->src[0];
            if (tau->type != GGML_TYPE_F32 || tau->ne[0] != 1 || tau->ne[1] != 1 || tau->ne[3] != 1 ||
                (tau->ne[2] != 1 && tau->ne[2] != scale->ne[2]) || tau->nb[2] % sizeof(float) != 0 ||
                !ggml_are_same_shape(post_mul, scale)) {
                return false;
            }
        }
        const ggml_tensor * ob = out;
        while (ob->view_src != nullptr) ob = ob->view_src;
        const ggml_tensor * wb = w;
        while (wb->view_src != nullptr) wb = wb->view_src;
        if (ob == wb) {
            return false;
        }
        if (tau != nullptr) {
            const ggml_tensor * tb = tau;
            while (tb->view_src != nullptr) tb = tb->view_src;
            if (ob == tb) {
                return false;
            }
        }
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (w->ne[d] <= 0 || mul->ne[d] % w->ne[d] != 0 ||
                x->nb[d] % sizeof(float) != 0 || w->nb[d] % sizeof(float) != 0 || out->nb[d] % sizeof(float) != 0) {
                return false;
            }
        }
        return true;
    }
    return false;
}
