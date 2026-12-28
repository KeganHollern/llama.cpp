#include "hyper-connection.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "fusion.hpp"
#include "ggml-backend-impl.h"
#include "hyper-connection-kernels.hpp"
#include "moe-tiles.hpp"

using namespace ggml_sycl_hyper_connection;

static constexpr int SEARCH = 32;  // nodes from the first one of a connection to the last one

// see build_hc_combine and build_hc_mix of qwen4exp
struct connection_nodes {
    // the update of the residual, null if it comes from other nodes
    const ggml_tensor * sigmoid;
    const ggml_tensor * weight;
    const ggml_tensor * x;

    const ggml_tensor * norm;
    const ggml_tensor * xn;
    const ggml_tensor * down;
    const ggml_tensor * low;
    const ggml_tensor * silu;
    const ggml_tensor * up;
    const ggml_tensor * mixed;

    bool has_rest() const { return down->ne[0] > N_LOW; }

    void leave_out_update() { sigmoid = weight = x = nullptr; }

    std::vector<const ggml_tensor *> all() const {
        std::vector<const ggml_tensor *> nodes = { norm, xn, down, low, silu, up, mixed };
        if (x != nullptr) {
            nodes.insert(nodes.begin(), { sigmoid, weight, x });
        }
        return nodes;
    }

    std::vector<const ggml_tensor *> outputs() const {
        std::vector<const ggml_tensor *> nodes = { mixed };
        if (x != nullptr) {
            nodes.push_back(x);
        }
        if (has_rest()) {
            nodes.push_back(low);
        }
        return nodes;
    }
};

static bool find_nodes(const ggml_tensor * mixed, connection_nodes & c) {
    c = {};
    if (mixed->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    c.mixed   = mixed;
    c.xn      = ggml_sycl_source(mixed, 0, GGML_OP_MUL);
    c.norm    = ggml_sycl_source(c.xn, 0, GGML_OP_RMS_NORM);
    c.up      = ggml_sycl_source(mixed, 1, GGML_OP_MUL_MAT);
    c.silu    = ggml_sycl_source(c.up, 1, GGML_UNARY_OP_SILU);
    c.low     = ggml_sycl_source(c.silu, 0, GGML_OP_SCALE);
    c.down    = ggml_sycl_source(c.low, 0, GGML_OP_MUL_MAT);
    c.x       = ggml_sycl_source(c.norm, 0, GGML_OP_DSV4_HC_POST);
    c.weight  = ggml_sycl_source(c.x, 2, GGML_OP_SCALE);
    c.sigmoid = ggml_sycl_source(c.weight, 0, GGML_UNARY_OP_SIGMOID);
    if (c.sigmoid == nullptr) {
        c.leave_out_update();
    }
    return c.norm != nullptr && c.down != nullptr && ggml_sycl_source(c.down, 1, GGML_OP_MUL) == c.xn;
}

static bool is_dense(const ggml_tensor * t, std::array<int64_t, 3> ne) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == ne[0] && t->ne[1] == ne[1] && t->ne[2] == ne[2] && t->ne[3] == 1;
}

// rows of n floats for each token
static bool is_rows(const ggml_tensor * t, int64_t n, int64_t n_tokens) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == n && t->ne[1] == n_tokens && ggml_nrows(t) == n_tokens;
}

static bool is_weight(const ggml_backend_sycl_context & ctx, const ggml_tensor * mul_mat, int64_t n_inputs, int64_t n_rows) {
    const ggml_tensor * w = mul_mat->src[0];
    return w->type == GGML_TYPE_Q8_0 && w->ne[0] == n_inputs && w->ne[1] == n_rows && ggml_nrows(w) == n_rows && ggml_get_src_scale(mul_mat, 0) == nullptr && ggml_get_src_scale(mul_mat, 1) == nullptr &&
           ggml_sycl_can_be_tiles(ctx, w);
}

static bool has_scale(const ggml_tensor * scale, float factor) {
    return ggml_get_op_params_f32(scale, 0) == factor && ggml_get_op_params_f32(scale, 1) == 0.0f;
}

static bool can_update(const connection_nodes & c, int64_t n_tokens) {
    const ggml_tensor * out = c.x->src[0], * post = c.sigmoid->src[0];
    return c.norm->src[0] == c.x && is_rows(out, N_EMBD, n_tokens) && is_dense(c.x->src[1], { N_EMBD, STREAMS, n_tokens }) && c.x->src[2] == c.weight && c.x->src[3] == nullptr &&
           c.weight->src[0] == c.sigmoid && ggml_get_op_params_f32(c.weight, 1) == 0.0f && is_rows(post, STREAMS, n_tokens);
}

// for any number of tokens
static bool is_connection(const ggml_backend_sycl_context & ctx, const connection_nodes & c) {
    if (!g_ggml_sycl_k8_hc || !g_ggml_sycl_enable_fusion || !g_ggml_sycl_enable_esimd || !ggml_sycl_xmx_enabled(ctx.device)) {
        return false;
    }
    const ggml_tensor * low      = c.silu->src[0];
    const int64_t       n_tokens = c.norm->ne[2], n_wide = STREAMS * N_EMBD;
    const float         scale    = ggml_get_op_params_f32(c.mixed, 0);
    return is_dense(c.norm, { N_EMBD, STREAMS, n_tokens }) && is_dense(c.norm->src[0], { N_EMBD, STREAMS, n_tokens }) && c.xn->src[0] == c.norm && is_dense(c.xn->src[1], { N_EMBD, STREAMS, 1 }) &&
           is_dense(c.down->src[1], { n_wide, n_tokens, 1 }) && is_weight(ctx, c.down, n_wide, c.has_rest() ? N_LOW + N_REST : N_LOW) && c.low->src[0] == c.down && has_scale(c.low, scale) &&
           is_rows(low, N_LOW, n_tokens) && low->view_offs == 0 && low->nb[1] == c.low->nb[1] && c.up->src[1] == c.silu && is_weight(ctx, c.up, N_LOW, n_wide) &&
           ggml_get_op_params_i32(c.mixed, 1) != 0 && is_dense(c.mixed->src[0], { N_EMBD, STREAMS, n_tokens }) && is_dense(c.mixed->src[1], { N_EMBD, STREAMS, n_tokens }) && is_rows(c.mixed, N_EMBD, n_tokens);
}

int ggml_sycl_gather_hyper_connection(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    connection_nodes c;
    if (!find_nodes(cgraph->nodes[i], c) || !is_connection(ctx, c) || c.norm->ne[2] > MAX_TOKENS) {
        return -1;
    }
    if (c.x != nullptr && !can_update(c, c.norm->ne[2])) {
        c.leave_out_update();
    }
    return ggml_sycl_gather_run(cgraph, c.all(), c.outputs(), params);
}

// the connection that starts at node i
static bool find_connection(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, connection_nodes & c) {
    const ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_RMS_NORM && first->op != GGML_OP_UNARY) {
        return false;
    }
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + SEARCH); ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_DSV4_HC_PRE) {
            if (!find_nodes(cgraph->nodes[j], c) || (first != c.norm && first != c.sigmoid) || !is_connection(ctx, c)) {
                return false;
            }
            if (first == c.norm) {
                c.leave_out_update();
            }
            return c.x == nullptr || can_update(c, c.norm->ne[2]);
        }
    }
    return false;
}

static int match(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, connection_nodes & c) {
    return find_connection(ctx, cgraph, i, c) && c.norm->ne[2] <= MAX_TOKENS ? ggml_sycl_match_run(cgraph, i, c.all(), c.outputs()) : 0;
}

int ggml_sycl_match_hyper_connection(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    connection_nodes c;
    return match(ctx, cgraph, i, c);
}

void ggml_sycl_prepare_hyper_connection(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    connection_nodes c;
    if (find_connection(ctx, cgraph, i, c)) {
        ggml_sycl_make_tiles(ctx, c.down->src[0]);
        ggml_sycl_make_tiles(ctx, c.up->src[0]);
    }
}

int ggml_sycl_try_fuse_hyper_connection(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_sycl_prepare_hyper_connection(ctx, cgraph, i);
    connection_nodes c;
    const int        n = match(ctx, cgraph, i, c);
    if (n == 0) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, c.mixed, /*num_src=*/2);

    hyper_connection hc = {};
    hc.n_tokens         = (int) c.norm->ne[2];
    if (c.x != nullptr) {
        const ggml_tensor * out = c.x->src[0], * post = c.sigmoid->src[0];
        hc.residual    = ggml_sycl_data_of<const float>(c.x->src[1]);
        hc.out         = ggml_sycl_data_of<const float>(out);
        hc.out_stride  = out->nb[1] / sizeof(float);
        hc.post        = ggml_sycl_data_of<const float>(post);
        hc.post_stride = post->nb[1] / sizeof(float);
        hc.factor      = ggml_get_op_params_f32(c.weight, 0);
        hc.x           = ggml_sycl_data_of<float>(c.x);
    } else {
        hc.residual = ggml_sycl_data_of<const float>(c.norm->src[0]);
        hc.x        = ggml_sycl_data_of<float>(c.norm->src[0]);
    }
    hc.gamma    = ggml_sycl_data_of<const float>(c.xn->src[1]);
    hc.eps      = ggml_get_op_params_f32(c.norm, 0);
    hc.scale    = ggml_get_op_params_f32(c.mixed, 0);
    hc.down     = ggml_sycl_data_of<const uint8_t>(c.down->src[0]);
    hc.has_rest = c.has_rest();
    hc.up       = ggml_sycl_data_of<const uint8_t>(c.up->src[0]);
    if (hc.has_rest) {
        hc.low        = ggml_sycl_data_of<float>(c.low);
        hc.low_stride = c.low->nb[1] / sizeof(float);
    }
    hc.mixed        = ggml_sycl_data_of<float>(c.mixed);
    hc.mixed_stride = c.mixed->nb[1] / sizeof(float);

    ggml_sycl_pool_alloc<float> inverse_rms(ctx.pool(), STREAMS * MAX_TOKENS);
    ggml_sycl_pool_alloc<float> low_sums(ctx.pool(), LOW_STRIDE * STREAMS * MAX_TOKENS);
    hc.inverse_rms = inverse_rms.get();
    hc.low_sums    = low_sums.get();

    with_constant<MAX_TOKENS>(hc.n_tokens, [&](auto tokens) {
        launch_down<tokens>(*ctx.stream(), hc);
        launch_up<tokens>(*ctx.stream(), hc);
    });
    return n;
}

#else

int ggml_sycl_gather_hyper_connection(const ggml_backend_sycl_context &, ggml_cgraph *, int, ggml_backend_graph_optimize_params *) {
    return -1;
}

int ggml_sycl_match_hyper_connection(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

int ggml_sycl_try_fuse_hyper_connection(ggml_backend_sycl_context &, ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_prepare_hyper_connection(ggml_backend_sycl_context &, const ggml_cgraph *, int) {}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
