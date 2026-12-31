#include "dflash.hpp"

#include "ggml-impl.h"

#include <algorithm>
#include <vector>

bool ggml_sycl_internal_dflash2_conv_supported(const ggml_tensor * op) {
    if (!op || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) || op->ne[2] != 1 || op->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * hidden  = op->src[0];
    const ggml_tensor * dynamic = op->src[1];
    const ggml_tensor * base    = op->src[2];
    if (!hidden || !dynamic || !base ||
            hidden->type != GGML_TYPE_F32 || dynamic->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(hidden) || !ggml_is_contiguous(dynamic) || !ggml_is_contiguous(base)) {
        return false;
    }
    const int32_t * params = (const int32_t *) (&op->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = params[0];
    const int64_t kernel_size = params[1];
    const int64_t group_size  = params[2];
    const int64_t side        = params[3];
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    if (block_size <= 0 || kernel_size <= 0 || group_size <= 0 || side < 0 || side > 1 ||
            hidden_size <= 0 || n_tokens <= 0 || (n_tokens % block_size) != 0 || (hidden_size % group_size) != 0) {
        return false;
    }
    const int64_t n_groups = hidden_size / group_size;
    return dynamic->ne[0] == n_groups * kernel_size * 2 && dynamic->ne[1] == n_tokens &&
           base->ne[0] == hidden_size && base->ne[1] == kernel_size && base->ne[2] == 2 &&
           op->ne[0] == hidden_size && op->ne[1] == n_tokens;
}

void ggml_sycl_op_dflash2_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    const ggml_tensor * hidden  = dst->src[0];
    const ggml_tensor * dynamic = dst->src[1];
    const ggml_tensor * base    = dst->src[2];

    const int32_t * params = (const int32_t *) (&dst->op_params[GGML_INTERNAL_OP_PARAMS]);
    const int64_t block_size  = params[0];
    const int64_t kernel_size = params[1];
    const int64_t group_size  = params[2];
    const int64_t side        = params[3];

    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_groups    = hidden_size / group_size;
    const int64_t n_taps      = std::min(kernel_size, block_size);
    const int64_t s_base2     = (int64_t) (base->nb[2] / sizeof(float));

    const float * hidden_p = (const float *) hidden->data;
    const float * dyn_p    = (const float *) dynamic->data;
    const float * base_p   = (const float *) base->data;
    float *       dst_p    = (float *) dst->data;

    dpct::queue_ptr stream = ctx.stream();
    constexpr size_t wg_size = 256;

    if ((hidden_size & 3) == 0 && (group_size & 3) == 0 &&
            (((uintptr_t) hidden_p & 15u) == 0) &&
            (((uintptr_t) base_p & 15u) == 0) &&
            (((uintptr_t) dst_p & 15u) == 0) &&
            ((s_base2 & 3) == 0)) {
        const int64_t n_vec = hidden_size / 4;
        const int64_t group_vec = group_size / 4;
        const size_t  gx = ((size_t) n_vec + wg_size - 1) / wg_size * wg_size;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gx), sycl::range<2>(1, wg_size)),
            [=](sycl::nd_item<2> it) {
                const int64_t tok = (int64_t) it.get_group(0);
                const int64_t c4  = (int64_t) it.get_global_id(1);
                if (c4 >= n_vec) {
                    return;
                }
                const int64_t t = tok % block_size;
                const int64_t active_taps = t + 1 < n_taps ? t + 1 : n_taps;
                const int64_t g = c4 / group_vec;
                const sycl::float4 * base_4   = (const sycl::float4 *) (base_p + side * s_base2) + c4;
                const sycl::float4 * hidden_4 = (const sycl::float4 *) hidden_p + c4;
                const float *        dyn_tok  = dyn_p + ((tok * 2 + side) * kernel_size) * n_groups + g;
                sycl::float4 acc(0.0f);
                for (int64_t tap = 0; tap < active_taps; ++tap) {
                    const sycl::float4 b = base_4[tap * n_vec];
                    const float        d = dyn_tok[tap * n_groups];
                    const sycl::float4 h = hidden_4[(tok - tap) * n_vec];
                    acc += (b + sycl::float4(d)) * h;
                }
                ((sycl::float4 *) dst_p)[tok * n_vec + c4] = acc;
            });
    } else {
        const size_t gx = ((size_t) hidden_size + wg_size - 1) / wg_size * wg_size;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gx), sycl::range<2>(1, wg_size)),
            [=](sycl::nd_item<2> it) {
                const int64_t tok = (int64_t) it.get_group(0);
                const int64_t c   = (int64_t) it.get_global_id(1);
                if (c >= hidden_size) {
                    return;
                }
                const int64_t t = tok % block_size;
                const int64_t active_taps = t + 1 < n_taps ? t + 1 : n_taps;
                const int64_t g = c / group_size;
                float acc = 0.0f;
                for (int64_t tap = 0; tap < active_taps; ++tap) {
                    const float w = base_p[side * s_base2 + tap * hidden_size + c] +
                                    dyn_p[((tok * 2 + side) * kernel_size + tap) * n_groups + g];
                    acc += w * hidden_p[(tok - tap) * hidden_size + c];
                }
                dst_p[tok * hidden_size + c] = acc;
            });
    }
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "dflash-kernels.hpp"
#include "fusion.hpp"
#include "head-nodes.hpp"
#include "moe-tiles.hpp"
#include "tile-weights.hpp"

using namespace ggml_sycl_dflash;
using ggml_sycl_heads::branch_nodes;
using ggml_sycl_heads::head_branch;

static constexpr int64_t N_EMBD   = WIDTH * QK_K;
static constexpr int     MAX_JOBS = 10;  // k and v of 5 layers

// a matrix and the steps of the heads that it computes
struct projection_nodes {
    const ggml_tensor * matrix;
    branch_nodes        heads;

    bool add(const ggml_tensor * node) {
        branch_nodes more = heads;
        if (!more.add(node) || !ggml_sycl_is_whole(more.input(), matrix)) {
            return false;
        }
        heads = more;
        return true;
    }
};

// The nodes of a run, null if it does not have them. See build_inject and build_layers of the dflash models.
struct layer_nodes {
    // hidden state of the target to the one of the drafter
    const ggml_tensor * features;
    const ggml_tensor * merged;

    const ggml_tensor * norm;
    const ggml_tensor * x;

    const ggml_tensor * dynamic;  // weights of both convolutions
    const ggml_tensor * conv_in;

    std::vector<projection_nodes> projections;

    const ggml_tensor * gate;
    const ggml_tensor * up;
    const ggml_tensor * glu;

    const ggml_tensor * back;
    const ggml_tensor * conv_out;
    const ggml_tensor * sum;

    int64_t n_tokens() const { return sum != nullptr ? sum->ne[1] : x->ne[1]; }

    // the input of the projections
    const ggml_tensor * packed() const { return conv_in != nullptr ? conv_in : x; }

    std::vector<const ggml_tensor *> matrices() const {
        std::vector<const ggml_tensor *> list = { merged, dynamic, gate, up, back };
        for (const projection_nodes & p : projections) {
            list.push_back(p.matrix);
        }
        return without_null(list);
    }

    std::vector<const ggml_tensor *> all() const {
        std::vector<const ggml_tensor *> list = { features, merged, norm, x, dynamic, conv_in, gate, up, glu, back, conv_out, sum };
        for (const projection_nodes & p : projections) {
            list.push_back(p.matrix);
            list.insert(list.end(), p.heads.step.begin(), p.heads.step.end());
        }
        return without_null(list);
    }

    std::vector<const ggml_tensor *> outputs() const {
        std::vector<const ggml_tensor *> list = { sum, glu == nullptr ? dynamic : nullptr };
        for (const projection_nodes & p : projections) {
            list.push_back(p.heads.output());
        }
        return without_null(list);
    }

    // they hold integers for the next launch, and the weights that nobody needs behind a FFN
    std::vector<const ggml_tensor *> scratch() const {
        return without_null({ features, features != nullptr ? x : nullptr, conv_in, glu, glu != nullptr ? dynamic : nullptr });
    }

  private:
    static std::vector<const ggml_tensor *> without_null(std::vector<const ggml_tensor *> list) {
        list.erase(std::remove(list.begin(), list.end(), nullptr), list.end());
        return list;
    }
};

// takes the nodes of a graph that compute something, one after the other
struct node_reader {
    const ggml_cgraph * cgraph;
    int                 i;

    const ggml_tensor * peek() {
        while (i < cgraph->n_nodes && ggml_sycl_is_idle(cgraph->nodes[i])) {
            ++i;
        }
        return i < cgraph->n_nodes ? cgraph->nodes[i] : nullptr;
    }

    // the next node if it has this operation, else null
    const ggml_tensor * take(ggml_op op) {
        const ggml_tensor * t = peek();
        if (t == nullptr || t->op != op) {
            return nullptr;
        }
        ++i;
        return t;
    }

    // the same, only if it reads x
    const ggml_tensor * take(ggml_op op, const ggml_tensor * x) {
        const ggml_tensor * t = peek();
        return x != nullptr && t != nullptr && t->src[op == GGML_OP_MUL_MAT ? 1 : 0] == x ? take(op) : nullptr;
    }
};

static bool take_projections(node_reader & next, const ggml_tensor * x, layer_nodes & n) {
    while (const ggml_tensor * node = next.peek()) {
        if (const ggml_tensor * matrix = next.take(GGML_OP_MUL_MAT, x)) {
            n.projections.push_back({ matrix, {} });
        } else if (std::any_of(n.projections.begin(), n.projections.end(), [&](projection_nodes & p) { return p.add(node); })) {
            next.take(node->op);
        } else {
            break;
        }
    }
    return !n.projections.empty();
}

static bool take_back(node_reader & next, layer_nodes & n) {
    n.conv_out = next.take(GGML_OP_CUSTOM, n.back);
    n.sum      = next.take(GGML_OP_ADD, n.conv_out);
    return n.sum != nullptr;
}

static bool find_nodes(const ggml_cgraph * cgraph, int i, layer_nodes & n) {
    n = {};
    node_reader next{ cgraph, i };
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_GET_ROWS:
            n.features = next.take(GGML_OP_GET_ROWS);
            n.merged   = next.take(GGML_OP_MUL_MAT, n.features);
            n.norm     = next.take(GGML_OP_RMS_NORM, n.merged);
            n.x        = next.take(GGML_OP_MUL, n.norm);
            return n.x != nullptr && take_projections(next, n.x, n);
        case GGML_OP_RMS_NORM:
            n.norm    = next.take(GGML_OP_RMS_NORM);
            n.x       = next.take(GGML_OP_MUL, n.norm);
            n.dynamic = next.take(GGML_OP_MUL_MAT, n.x);
            n.conv_in = next.take(GGML_OP_CUSTOM, n.x);
            if (n.dynamic == nullptr || n.conv_in == nullptr || !take_projections(next, n.conv_in, n)) {
                return false;
            }
            n.glu = next.take(GGML_OP_GLU, n.projections[0].matrix);
            if (n.glu == nullptr) {
                return true;
            }
            if (n.projections.size() != 2 || n.glu->src[1] != n.projections[1].matrix) {
                return false;
            }
            n.gate = n.projections[0].matrix;
            n.up   = n.projections[1].matrix;
            n.projections.clear();
            n.back = next.take(GGML_OP_MUL_MAT, n.glu);
            return take_back(next, n);
        case GGML_OP_MUL_MAT:
            n.back = next.take(GGML_OP_MUL_MAT);
            return take_back(next, n);
        default:
            return false;
    }
}

static bool is_dense(const ggml_tensor * t, int64_t n, int64_t n_tokens) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == n && t->ne[1] == n_tokens && ggml_nrows(t) == n_tokens && (uintptr_t) t->data % 8 == 0;
}

static constexpr int SELECTOR_RANK = 256;

bool ggml_sycl_internal_dflash2_selector_supported(const ggml_tensor * op, int device) {
    const ggml_tensor * tokens = op->src[0], * candidates = op->src[1], * logits = op->src[2], * gate = op->src[3], * previous = op->src[4], * next = op->src[5];
    const int64_t       tokens_per_block = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS);
    const int64_t       pos_off          = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t       n_tokens         = ggml_nelements(tokens);
    if (tokens_per_block <= 0 || n_tokens <= 0 || n_tokens % tokens_per_block != 0 || pos_off < 0 || pos_off > 1) {
        return false;
    }
    const int64_t n_blocks = n_tokens / tokens_per_block;
    const int64_t top_k    = candidates->ne[0];
    const int64_t n_rows   = candidates->ne[1];
    if ((top_k != 16 && top_k != 32) || n_rows <= 0 || n_rows % n_blocks != 0) {
        return false;
    }
    const int64_t n_used   = top_k + top_k * top_k;
    const auto    is_table = [](const ggml_tensor * t) { return t->type == GGML_TYPE_Q8_0 && t->ne[0] == SELECTOR_RANK && ggml_is_contiguous(t) && ggml_nrows(t) == t->ne[1] && (uintptr_t) t->data % 8 == 0; };
    return g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(device) && tokens->type == GGML_TYPE_I32 && ggml_is_contiguous(tokens) && candidates->type == GGML_TYPE_I32 && ggml_is_contiguous(candidates) &&
           is_dense(logits, top_k, n_rows) && is_dense(gate, SELECTOR_RANK, n_rows) && is_table(previous) && is_table(next) && is_dense(op, op->ne[0], op->ne[1]) && op->ne[1] % n_blocks == 0 && op->ne[0] >= n_used &&
           (op->ne[0] - n_used) % 16 == 0;
}

void ggml_sycl_op_dflash2_selector(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/6);
    selector s;
    s.tokens           = ggml_sycl_data_of<const int32_t>(dst->src[0]);
    s.candidates       = ggml_sycl_data_of<const int32_t>(dst->src[1]);
    s.logits           = ggml_sycl_data_of<const float>(dst->src[2]);
    s.gate             = ggml_sycl_data_of<const float>(dst->src[3]);
    s.previous         = ggml_sycl_data_of<const uint8_t>(dst->src[4]);
    s.next             = ggml_sycl_data_of<const uint8_t>(dst->src[5]);
    s.out              = ggml_sycl_data_of<float>(dst);
    s.width            = dst->ne[0];
    s.tokens_per_block = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS);
    s.pos_off          = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    s.n_blocks         = ggml_nelements(dst->src[0]) / s.tokens_per_block;
    s.n_positions      = dst->ne[1] / s.n_blocks;
    s.pos_per_block    = dst->src[1]->ne[1] / s.n_blocks;
    if (dst->src[1]->ne[0] == 32) {
        launch_selector<32, SELECTOR_RANK>(*ctx.stream(), s);
    } else {
        launch_selector<16, SELECTOR_RANK>(*ctx.stream(), s);
    }
}

static bool is_matrix(const ggml_backend_sycl_context & ctx, const ggml_tensor * mul_mat, int64_t n_inputs, int64_t n_rows) {
    const ggml_tensor * w = mul_mat->src[0];
    return has_tile_type(w->type) && w->ne[0] == n_inputs && w->ne[1] == n_rows && n_rows % ROWS == 0 && ggml_nrows(w) == n_rows && ggml_get_src_scale(mul_mat, 0) == nullptr && ggml_get_src_scale(mul_mat, 1) == nullptr &&
           ggml_sycl_can_be_tiles(ctx, w);
}

// params: tokens of a block, tokens of a window, channels of a group, side
static const int32_t * conv_params(const ggml_tensor * conv) {
    return conv->op_params + GGML_INTERNAL_OP_PARAMS;
}

static bool is_conv(const ggml_tensor * t, int side) {
    const char * id = ggml_internal_op_id(t);
    return id != nullptr && strcmp(id, "ggml_internal_dflash2_conv") == 0 && ggml_sycl_internal_dflash2_conv_supported(t) && t->ne[0] == N_EMBD && conv_params(t)[1] == 2 && conv_params(t)[2] == ROWS && conv_params(t)[3] == side;
}

static bool is_norm(const layer_nodes & n) {
    return is_dense(n.norm->src[0], N_EMBD, n.n_tokens()) && is_dense(n.x->src[1], N_EMBD, 1);
}

// the hidden activations of a FFN that a group of threads computes, in tiles
static int tiles_of_group(const ggml_tensor * gate) {
    const int64_t n_tiles = gate->ne[0] / ROWS;
    for (int n : { 12, 8 }) {
        if (n_tiles % n == 0) {
            return n;
        }
    }
    return 4;
}

static bool is_projection(const ggml_backend_sycl_context & ctx, const projection_nodes & p, int64_t n_tokens, ggml_type & type) {
    head_branch b;
    if (!is_matrix(ctx, p.matrix, N_EMBD, p.matrix->ne[0]) || p.heads.last_step() < 0 || !describe(p.heads, b, head_projection::DIM) || b.n_dims != head_projection::DIM ||
        b.n_heads * b.n_dims != p.matrix->ne[0] || b.n_tokens != n_tokens) {
        return false;
    }
    // one launch has kernels for Q8_0 and for one other type
    const ggml_type t = p.matrix->src[0]->type;
    if (t != GGML_TYPE_Q8_0) {
        if (type != GGML_TYPE_COUNT && type != t) {
            return false;
        }
        type = t;
    }
    return true;
}

// for any number of tokens
static bool is_supported(const ggml_backend_sycl_context & ctx, const layer_nodes & n) {
    const int64_t n_tokens = n.n_tokens();
    if (n.norm != nullptr && !is_norm(n)) {
        return false;
    }
    if (n.features != nullptr) {
        const ggml_tensor * from = n.features->src[0], * rows = n.features->src[1];
        const int64_t       n_inputs = from->ne[0], n_blocks = n_inputs / QK_K;
        if (from->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(from) || from->nb[1] % 8 != 0 || ggml_nrows(from) != from->ne[1] || (uintptr_t) from->data % 8 != 0 || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) ||
            !is_dense(n.features, n_inputs, n_tokens) || !is_matrix(ctx, n.merged, n_inputs, N_EMBD) || n_blocks % 8 != 0 || n_blocks > MAX_FEATURE_BLOCKS) {
            return false;
        }
    }
    if (n.dynamic != nullptr && (!is_matrix(ctx, n.dynamic, N_EMBD, 4 * N_EMBD / ROWS) || !is_conv(n.conv_in, 0) || n.conv_in->src[1] != n.dynamic)) {
        return false;
    }
    ggml_type type = GGML_TYPE_COUNT;
    if (n.projections.size() > MAX_JOBS || !std::all_of(n.projections.begin(), n.projections.end(), [&](const projection_nodes & p) { return is_projection(ctx, p, n_tokens, type); })) {
        return false;
    }
    int64_t n_inputs = N_EMBD;  // of the last matrix
    if (n.glu != nullptr) {
        n_inputs = n.gate->ne[0];
        if (ggml_get_glu_op(n.glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(n.glu, 1) != 0 || !is_matrix(ctx, n.gate, N_EMBD, n_inputs) || !is_matrix(ctx, n.up, N_EMBD, n_inputs) || n.gate->src[0]->type != n.up->src[0]->type ||
            n_inputs % (8 * QK_K) != 0 || n_inputs > MAX_HIDDEN_BLOCKS * QK_K) {
            return false;
        }
    }
    return n.back == nullptr || (is_matrix(ctx, n.back, n_inputs, N_EMBD) && is_dense(n.back->src[1], n_inputs, n_tokens) && is_conv(n.conv_out, 1) && (n.dynamic == nullptr || n.conv_out->src[1] == n.dynamic) &&
                                 is_dense(n.sum->src[1], N_EMBD, n_tokens) && is_dense(n.sum, N_EMBD, n_tokens));
}

// true if the launches can take all tokens at once
static bool is_one_block(const layer_nodes & n) {
    const ggml_tensor * conv = n.conv_out != nullptr ? n.conv_out : n.conv_in;
    return conv == nullptr || (n.n_tokens() <= TOKENS && conv_params(conv)[0] == n.n_tokens());
}

static bool find_run(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, layer_nodes & n) {
    return g_ggml_sycl_dflash_fuse && g_ggml_sycl_moe_tiles && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(ctx.device) && find_nodes(cgraph, i, n) && is_supported(ctx, n);
}

static int match(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, layer_nodes & n) {
    if (!find_run(ctx, cgraph, i, n) || !is_one_block(n)) {
        return 0;
    }
    const std::vector<const ggml_tensor *> scratch  = n.scratch();
    const ggml_tensor *                    residual = nullptr;
    if (n.sum != nullptr) {
        // the last launch reads a part of the residual and writes the same part of the sum
        residual = n.sum->src[1];
        if ((n.sum->data != residual->data && !ggml_sycl_spans_disjoint(n.sum, residual)) || !std::all_of(scratch.begin(), scratch.end(), [&](const ggml_tensor * t) { return ggml_sycl_spans_disjoint(t, residual); })) {
            return 0;
        }
        residual = ggml_sycl_view_root(residual);
    }
    return ggml_sycl_match_run(cgraph, i, n.all(), n.outputs(), residual, scratch);
}

int ggml_sycl_match_dflash(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    layer_nodes n;
    return match(ctx, cgraph, i, n);
}

void ggml_sycl_prepare_dflash(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    layer_nodes n;
    if (find_run(ctx, cgraph, i, n)) {
        for (const ggml_tensor * matrix : n.matrices()) {
            ggml_sycl_make_tiles(ctx, matrix->src[0]);
        }
    }
}

template <int N> static void run_projections(ggml_backend_sycl_context & ctx, const layer_nodes & n, const packed_inputs & x) {
    head_projection jobs[N] = {};
    ggml_type       type    = GGML_TYPE_Q4_K;
    for (size_t j = 0; j < n.projections.size(); ++j) {
        const projection_nodes & p = n.projections[j];
        const ggml_tensor *      w = p.matrix->src[0];
        head_branch              b;
        describe(p.heads, b, head_projection::DIM);
        if (const ggml_tensor * rope = p.heads.step[ggml_sycl_heads::STEP_ROPE]) {
            set_rope(ctx, rope, b.steps);
        }
        jobs[j] = { tiles_of(w), b.steps, b.out, b.n_heads, w->type == GGML_TYPE_Q8_0 };
        if (w->type != GGML_TYPE_Q8_0) {
            type = w->type;
        }
    }
    with_expert_type(type, [&](auto tag) { launch_projections<typename decltype(tag)::type>(*ctx.stream(), jobs, x); });
}

int ggml_sycl_try_fuse_dflash(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_prepare_dflash(ctx, cgraph, i);
    layer_nodes n;
    const int   n_nodes = match(ctx, cgraph, i, n);
    if (n_nodes == 0) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, cgraph->nodes[i], /*num_src=*/2);
    sycl::queue & q        = *ctx.stream();
    const int     n_tokens = n.n_tokens();
    packed_inputs x{ nullptr, n_tokens };
    if (n.features != nullptr) {
        const ggml_tensor * from     = n.features->src[0];
        const expert_tiles  w        = tiles_of(n.merged->src[0]);
        auto *              features = ggml_sycl_data_of<packed_segments>(n.features);
        auto *              hidden   = ggml_sycl_data_of<packed_segments>(n.x);
        auto *              squares  = reinterpret_cast<float *>(hidden + n_tokens * WIDTH);
        launch_pack_rows(q, ggml_sycl_data_of<const float>(from), from->nb[1] / sizeof(float), ggml_sycl_data_of<const int32_t>(n.features->src[1]), n_tokens, w.n_blocks, features);
        with_tile_type(n.merged->src[0]->type, [&](auto tag) { launch_features<typename decltype(tag)::type>(q, w, features, n_tokens, ggml_sycl_data_of<const float>(n.x->src[1]), hidden, squares); });
        x = { hidden, n_tokens, squares, ggml_get_op_params_f32(n.norm, 0) };
    }
    if (n.conv_in != nullptr) {
        conv_front c;
        c.projection = tiles_of(n.dynamic->src[0]);
        c.x          = ggml_sycl_data_of<const float>(n.norm->src[0]);
        c.gamma      = ggml_sycl_data_of<const float>(n.x->src[1]);
        c.base       = ggml_sycl_data_of<const float>(n.conv_in->src[2]);
        c.dynamic    = ggml_sycl_data_of<float>(n.dynamic);
        c.out        = ggml_sycl_data_of<packed_segments>(n.conv_in);
        c.eps        = ggml_get_op_params_f32(n.norm, 0);
        c.n_tokens   = n_tokens;
        with_tile_type(n.dynamic->src[0]->type, [&](auto tag) { launch_front<typename decltype(tag)::type>(q, c); });
        x = { c.out, n_tokens };
    }
    if (!n.projections.empty()) {
        n.projections.size() <= 3 ? run_projections<3>(ctx, n, x) : run_projections<MAX_JOBS>(ctx, n, x);
    }
    if (n.glu != nullptr) {
        with_tile_type(n.gate->src[0]->type, [&](auto tag) { launch_gated<typename decltype(tag)::type>(q, tiles_of(n.gate->src[0]), tiles_of(n.up->src[0]), tiles_of_group(n.gate), x.data, n_tokens, ggml_sycl_data_of<packed_segments>(n.glu)); });
    }
    if (n.back != nullptr) {
        conv_back c;
        c.w        = tiles_of(n.back->src[0]);
        c.dynamic  = ggml_sycl_data_of<const float>(n.conv_out->src[1]);
        c.base     = ggml_sycl_data_of<const float>(n.conv_out->src[2]);
        c.residual = ggml_sycl_data_of<const float>(n.sum->src[1]);
        c.out      = ggml_sycl_data_of<float>(n.sum);
        c.n_tokens = n_tokens;
        if (n.glu != nullptr) {
            c.packed = ggml_sycl_data_of<const packed_segments>(n.glu);
        } else {
            c.x = ggml_sycl_data_of<const float>(n.back->src[1]);
        }
        with_tile_type(n.back->src[0]->type, [&](auto tag) { launch_back<typename decltype(tag)::type>(q, c); });
    }
    return n_nodes;
}

#else

bool ggml_sycl_internal_dflash2_selector_supported(const ggml_tensor *, int) {
    return false;
}

void ggml_sycl_op_dflash2_selector(ggml_backend_sycl_context &, ggml_tensor *) {
    GGML_ABORT("not supported");
}

int ggml_sycl_match_dflash(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

int ggml_sycl_try_fuse_dflash(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_prepare_dflash(ggml_backend_sycl_context &, const ggml_cgraph *, int) {}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
