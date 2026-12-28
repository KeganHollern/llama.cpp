#include "delta-net.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "delta-net-kernels.hpp"
#include "fusion.hpp"
#include "ggml-backend-impl.h"

using namespace ggml_sycl_delta_net;

static constexpr int SEARCH = 128;  // nodes in front of and behind the delta net

// the nodes of the core, see llm_build_delta_net_base and the linear attention of qwen4exp
struct core_nodes {
    const ggml_tensor * net;

    const ggml_tensor * window;    // the last tokens in the history of the convolution
    const ggml_tensor * columns;   // the window and the new tokens
    const ggml_tensor * conv_in;
    const ggml_tensor * conv;
    const ggml_tensor * qkv;
    const ggml_tensor * q_norm;
    const ggml_tensor * q;
    const ggml_tensor * k_norm;
    const ggml_tensor * k;

    const ggml_tensor * beta_alpha;
    const ggml_tensor * beta;
    const ggml_tensor * alpha;
    const ggml_tensor * alpha_softplus;
    const ggml_tensor * gate;

    const ggml_tensor * pending_k;
    const ggml_tensor * pending_v;
    const ggml_tensor * pending_gate;

    const ggml_tensor * store_history;
    const ggml_tensor * store_state;
    const ggml_tensor * store_k;
    const ggml_tensor * store_v;
    const ggml_tensor * store_gate;
    const ggml_tensor * store_beta;

    const ggml_tensor * out_norm;
    const ggml_tensor * out_weighted;
    const ggml_tensor * z;
    const ggml_tensor * out;

    std::vector<const ggml_tensor *> all() const {
        return { net, window, columns, conv_in, conv, qkv, q_norm, q, k_norm, k, beta_alpha, beta, alpha, alpha_softplus, gate, pending_k, pending_v, pending_gate,
                 store_history, store_state, store_k, store_v, store_gate, store_beta, out_norm, out_weighted, z, out };
    }
};

static bool find_nodes(const ggml_cgraph * cgraph, int i_net, core_nodes & c) {
    c                = {};
    c.net            = cgraph->nodes[i_net];
    c.q              = ggml_sycl_source(c.net, 0, GGML_OP_SCALE);
    c.q_norm         = ggml_sycl_source(c.q, 0, GGML_OP_RMS_NORM);
    c.k              = ggml_sycl_source(c.net, 1, GGML_OP_SCALE);
    c.k_norm         = ggml_sycl_source(c.k, 0, GGML_OP_RMS_NORM);
    c.qkv            = ggml_sycl_source(c.net, 2, GGML_UNARY_OP_SILU);
    c.conv           = ggml_sycl_source(c.qkv, 0, GGML_OP_SSM_CONV);
    c.conv_in        = ggml_sycl_source(c.conv, 0, GGML_OP_CONT);
    c.columns        = ggml_sycl_source(c.conv_in, 0, GGML_OP_CONCAT);
    c.window         = ggml_sycl_source(c.columns, 0, GGML_OP_GET_ROWS);
    c.gate           = ggml_sycl_source(c.net, 3, GGML_OP_MUL);
    c.alpha_softplus = ggml_sycl_source(c.gate, 0, GGML_UNARY_OP_SOFTPLUS);
    c.alpha          = ggml_sycl_source(c.alpha_softplus, 0, GGML_OP_ADD);
    c.beta           = ggml_sycl_source(c.net, 4, GGML_UNARY_OP_SIGMOID);
    c.beta_alpha     = ggml_sycl_source(c.beta, 0, GGML_OP_MUL_MAT);
    c.pending_k      = ggml_sycl_source(c.net, 6, GGML_OP_GET_ROWS);
    c.pending_v      = ggml_sycl_source(c.net, 7, GGML_OP_GET_ROWS);
    c.pending_gate   = ggml_sycl_source(c.net, 8, GGML_OP_GET_ROWS);

    // the readers of the results
    for (int j = std::max(0, i_net - SEARCH); j < std::min(cgraph->n_nodes, i_net + SEARCH); ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_CPY && node->op != GGML_OP_RMS_NORM && node->op != GGML_OP_MUL) {
            continue;
        }
        const ggml_tensor * t = ggml_sycl_view_root(node->src[0]);
        if (node->op == GGML_OP_CPY) {
            const ggml_tensor *& store = t == c.columns ? c.store_history : t == c.net ? c.store_state : t == c.k ? c.store_k : t == c.qkv ? c.store_v : t == c.gate ? c.store_gate : c.store_beta;
            if (&store != &c.store_beta || t == c.beta) {
                store = node;
            }
        } else if (node->op == GGML_OP_RMS_NORM && t == c.net) {
            c.out_norm = node;
        } else if (node->op == GGML_OP_MUL && t == c.out_norm) {
            c.out_weighted = node;
        } else if (node->op == GGML_OP_MUL && t == c.out_weighted) {
            c.out = node;
        }
    }
    c.z = ggml_sycl_source(c.out, 1, GGML_UNARY_OP_SIGMOID);

    const auto nodes = c.all();
    return std::find(nodes.begin(), nodes.end(), nullptr) == nodes.end();
}

// t has floats, the rows of a dimension follow each other without gaps except for the last dimension: `stride` floats from one to the next
static bool has_shape(const ggml_tensor * t, std::array<int64_t, 3> ne, size_t stride) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == ne[0] && t->ne[1] == ne[1] && t->ne[2] == ne[2] && t->ne[3] == 1 && t->nb[0] == sizeof(float) &&
           (ne[1] == 1 || t->nb[1] == ne[0] * sizeof(float)) && (ne[2] == 1 || t->nb[2] == stride * sizeof(float));
}

// a part of the results of t, from float `first` on
static bool is_part(const ggml_tensor * part, const ggml_tensor * t, size_t first, std::array<int64_t, 3> ne, size_t stride) {
    return ggml_sycl_view_root(part) == t && part->view_offs == first * sizeof(float) && has_shape(part, ne, stride);
}

static bool can_run(const ggml_backend_sycl_context & ctx, const core_nodes & c) {
    const ggml_tensor * v          = c.net->src[2];
    const ggml_tensor * x          = c.columns->src[1];
    const ggml_tensor * history    = c.window->src[0];
    const int64_t       n_heads    = v->ne[1], n_k_heads = n_heads / 2, n_tokens = v->ne[2];
    const int64_t       n_channels = 2 * n_heads * DIM;
    const int64_t       n_slots    = ggml_get_op_params_i32(c.net, 1);
    const int64_t       n_stored   = std::min(n_tokens, n_slots);
    const bool          keep       = ggml_get_op_params_i32(c.net, 2) != 0;
    if (!g_ggml_sycl_k8_delta_net || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device) || n_heads % 2 != 0 ||
            n_k_heads > (int64_t) std::size(ggml_sycl_group_counters{}.delta_net_readers) || n_tokens > MAX_TOKENS || n_slots > MAX_TOKENS || (keep && n_stored != n_tokens)) {
        return false;
    }

    // the convolution
    const ggml_tensor * tail      = c.store_history->src[0];
    const ggml_tensor * next      = c.store_history->src[1];
    const int64_t       n_columns = WINDOW + n_tokens, n_kept = keep ? n_columns : WINDOW;
    if (!has_shape(c.qkv, { n_channels, n_tokens, 1 }, 0) || !has_shape(c.conv->src[1], { WINDOW + 1, n_channels, 1 }, 0) || !has_shape(c.columns, { n_channels, n_columns, 1 }, 0) ||
            ggml_get_op_params_i32(c.columns, 0) != 1 || c.columns->src[0] != c.window || c.conv_in->src[0]->op != GGML_OP_TRANSPOSE || c.conv_in->src[0]->src[0] != c.columns ||
            x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || !has_shape(history, { n_channels, history->ne[1], 1 }, 0) || c.window->src[1]->type != GGML_TYPE_I32 ||
            ggml_nelements(c.window->src[1]) != WINDOW || !is_part(tail, c.columns, (n_columns - n_kept) * n_channels, { n_channels, n_kept, 1 }, 0) ||
            !has_shape(next, { n_channels, n_kept, 1 }, 0) || !ggml_sycl_same_or_disjoint(next, history)) {
        return false;
    }

    // q, k and v
    const auto is_heads = [&](const ggml_tensor * t, int64_t first, int64_t n) { return is_part(t, c.qkv, first * DIM, { DIM, n, n_tokens }, n_channels); };
    if (!is_heads(c.q_norm->src[0], 0, n_k_heads) || !is_heads(c.k_norm->src[0], n_k_heads, n_k_heads) || !is_heads(v, n_heads, n_heads) || c.net->src[0] != c.q || c.net->src[1] != c.k ||
            c.q->src[0] != c.q_norm || c.k->src[0] != c.k_norm || ggml_get_op_params_f32(c.q_norm, 0) != ggml_get_op_params_f32(c.k_norm, 0) ||
            ggml_get_op_params_f32(c.q, 0) != ggml_get_op_params_f32(c.k, 0) || ggml_get_op_params_f32(c.q, 1) != 0.0f || ggml_get_op_params_f32(c.k, 1) != 0.0f) {
        return false;
    }

    // beta and alpha
    const ggml_tensor * w      = c.beta_alpha->src[0];
    const ggml_tensor * inputs = c.beta_alpha->src[1];
    if (w->type != GGML_TYPE_Q8_0 || w->ne[0] != PROJECTORS * INPUTS || w->ne[1] != 2 * n_heads || ggml_nrows(w) != w->ne[1] || !ggml_is_contiguous(w) ||
            inputs->type != GGML_TYPE_F32 || inputs->nb[0] != sizeof(float) || inputs->ne[1] != n_tokens || ggml_nrows(inputs) != n_tokens ||
            !is_part(c.beta->src[0], c.beta_alpha, 0, { 1, n_heads, n_tokens }, 2 * n_heads) || c.alpha->src[0]->nb[1] != c.beta_alpha->nb[1] ||
            ggml_sycl_view_root(c.alpha->src[0]) != c.beta_alpha || c.alpha->src[0]->view_offs != n_heads * sizeof(float) || c.alpha->src[0]->ne[0] != n_heads ||
            c.alpha->src[0]->ne[1] != n_tokens || !has_shape(c.alpha->src[1], { n_heads, 1, 1 }, 0) || !has_shape(c.gate->src[1], { n_heads, 1, 1 }, 0) || c.net->src[3]->ne[0] != 1) {
        return false;
    }

    // the pending tokens
    const ggml_tensor * cell = c.pending_k->src[1];
    for (const ggml_tensor * rows : { c.pending_k, c.pending_v, c.pending_gate }) {
        const int64_t size = rows == c.pending_k ? n_k_heads * DIM * n_slots : rows == c.pending_v ? n_heads * DIM * n_slots : 2 * n_heads * n_slots;
        if (rows->src[1]->type != GGML_TYPE_I32 || ggml_nelements(rows->src[1]) != 1 || rows->src[1]->data != cell->data || !has_shape(rows->src[0], { size, rows->src[0]->ne[1], 1 }, 0)) {
            return false;
        }
    }
    for (int s = 6; s <= 8; ++s) {
        if (c.net->src[s]->view_offs != 0) {
            return false;
        }
    }
    const auto is_store = [&](const ggml_tensor * store, const ggml_tensor * of, std::array<int64_t, 3> ne) {
        return is_part(store->src[0], ggml_sycl_view_root(of), of->view_offs / sizeof(float), ne, of->nb[2] / sizeof(float)) && has_shape(store->src[1], ne, ne[0] * ne[1]);
    };
    if (!is_store(c.store_k, c.net->src[1], { DIM, n_k_heads, n_stored }) || !is_store(c.store_v, v, { DIM, n_heads, n_stored }) ||
            !is_store(c.store_gate, c.net->src[3], { 1, n_heads, n_stored }) || !is_store(c.store_beta, c.net->src[4], { 1, n_heads, n_stored }) ||
            ggml_sycl_view_root(c.store_beta->src[1]) != ggml_sycl_view_root(c.store_gate->src[1]) ||
            c.store_beta->src[1]->view_offs != c.store_gate->src[1]->view_offs + n_slots * n_heads * sizeof(float)) {
        return false;
    }

    // the state
    const ggml_tensor * state = c.net->src[5];
    const size_t        n_out = n_tokens * n_heads * DIM;
    if (state->type != GGML_TYPE_F32 || !ggml_is_contiguous(state) || c.store_state->src[1]->type != GGML_TYPE_F32 || !ggml_is_contiguous(c.store_state->src[1]) ||
            c.store_state->src[0]->view_offs != n_out * sizeof(float) || ggml_nelements(c.store_state) != n_heads * DIM * DIM || !ggml_sycl_same_or_disjoint(c.store_state->src[1], state)) {
        return false;
    }

    // the output
    const ggml_tensor * weight = c.out_weighted->src[1];
    const ggml_tensor * z      = c.z->src[0];
    return is_part(c.out_norm->src[0], c.net, 0, { DIM, n_heads, n_tokens }, n_heads * DIM) && c.out_weighted->src[0] == c.out_norm && c.out->src[0] == c.out_weighted &&
           (weight->ne[1] == 1 || weight->ne[1] == n_heads) && has_shape(weight, { DIM, weight->ne[1], 1 }, 0) && has_shape(z, { DIM, n_heads, n_tokens }, z->nb[2] / sizeof(float)) &&
           has_shape(c.out, { DIM, n_heads, n_tokens }, n_heads * DIM);
}

int ggml_sycl_gather_delta_net(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    core_nodes c;
    return cgraph->nodes[i]->op == GGML_OP_GATED_DELTA_NET && find_nodes(cgraph, i, c) && can_run(ctx, c) ? ggml_sycl_gather_run(cgraph, c.all(), { c.out }, params) : -1;
}

static int match_core(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, core_nodes & c) {
    // the run starts with the history of the convolution
    if (cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j < i + SEARCH && cgraph->nodes[j]->op != GGML_OP_GATED_DELTA_NET) {
        ++j;
    }
    return j < cgraph->n_nodes && j < i + SEARCH && find_nodes(cgraph, j, c) && can_run(ctx, c) ? ggml_sycl_match_run(cgraph, i, c.all(), { c.out }) : 0;
}

int ggml_sycl_match_delta_net(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    core_nodes c;
    return match_core(ctx, cgraph, i, c);
}

int ggml_sycl_try_fuse_delta_net(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    core_nodes c;
    const int  n = match_core(ctx, cgraph, i, c);
    if (n == 0) {
        return 0;
    }
    const ggml_tensor * w      = c.beta_alpha->src[0];
    const ggml_tensor * inputs = c.beta_alpha->src[1];
    const auto *        extra  = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    ggml_sycl_opt_for_reorder_dmmv(ctx, w, inputs, const_cast<ggml_tensor *>(c.beta_alpha));
    if (extra == nullptr || !extra->optimized_feature.reorder) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, c.out, /*num_src=*/2);

    delta_net net     = {};
    net.n_k_heads     = (int) c.net->src[1]->ne[1];
    net.n_tokens      = (int) c.net->src[2]->ne[2];
    net.x             = ggml_sycl_data_of<const float>(c.columns->src[1]);
    net.x_stride      = c.columns->src[1]->nb[1] / sizeof(float);
    net.conv          = ggml_sycl_data_of<const float>(c.conv->src[1]);
    net.history       = ggml_sycl_data_of<const float>(c.window->src[0]);
    net.window        = ggml_sycl_data_of<const int32_t>(c.window->src[1]);
    net.next_history  = ggml_sycl_data_of<float>(c.store_history->src[1]);
    net.beta_alpha    = ggml_sycl_dense::q8_0_matrix(w->data, (int) w->ne[0], (int) w->ne[1]);
    net.inputs        = { ggml_sycl_data_of<const float>(inputs), inputs->nb[1] / sizeof(float), net.n_tokens };
    net.alpha_bias    = ggml_sycl_data_of<const float>(c.alpha->src[1]);
    net.alpha_factor  = ggml_sycl_data_of<const float>(c.gate->src[1]);
    net.eps           = ggml_get_op_params_f32(c.q_norm, 0);
    net.unit          = ggml_get_op_params_f32(c.q, 0);
    net.cell          = ggml_sycl_data_of<const int32_t>(c.pending_k->src[1]);
    net.n_replay      = ggml_sycl_data_of<const int32_t>(c.net->src[9]);
    net.n_slots       = ggml_get_op_params_i32(c.net, 1);
    net.pending_k     = ggml_sycl_data_of<const float>(c.pending_k->src[0]);
    net.pending_v     = ggml_sycl_data_of<const float>(c.pending_v->src[0]);
    net.pending_gate  = ggml_sycl_data_of<const float>(c.pending_gate->src[0]);
    net.next_k        = ggml_sycl_data_of<float>(c.store_k->src[1]);
    net.next_v        = ggml_sycl_data_of<float>(c.store_v->src[1]);
    net.next_gate     = ggml_sycl_data_of<float>(c.store_gate->src[1]);
    net.state         = ggml_sycl_data_of<const float>(c.net->src[5]);
    net.next_state    = ggml_sycl_data_of<float>(c.store_state->src[1]);
    net.keep          = ggml_get_op_params_i32(c.net, 2) != 0;
    net.weight        = ggml_sycl_data_of<const float>(c.out_weighted->src[1]);
    net.weight_stride = c.out_weighted->src[1]->ne[1] > 1 ? DIM : 0;
    net.out_eps       = ggml_get_op_params_f32(c.out_norm, 0);
    net.z             = ggml_sycl_data_of<const float>(c.z->src[0]);
    net.z_stride      = c.z->src[0]->nb[2] / sizeof(float);
    net.out           = ggml_sycl_data_of<float>(c.out);
    net.readers       = ctx.get_group_counters(ctx.stream())->delta_net_readers;

    with_constant<MAX_TOKENS>(net.n_tokens, [&](auto tokens) { launch_delta_net<tokens>(*ctx.stream(), net); });
    return n;
}

#else

int ggml_sycl_gather_delta_net(const ggml_backend_sycl_context &, ggml_cgraph *, int, ggml_backend_graph_optimize_params *) {
    return -1;
}

int ggml_sycl_match_delta_net(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

int ggml_sycl_try_fuse_delta_net(ggml_backend_sycl_context &, ggml_cgraph *, int) {
    return 0;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
