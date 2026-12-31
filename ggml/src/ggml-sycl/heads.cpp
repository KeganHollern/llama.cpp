#include "heads.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "fusion.hpp"
#include "ggml-impl.h"
#include "head-nodes.hpp"

#include <algorithm>
#include <vector>

namespace ggml_sycl_heads {

int step_of(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_RMS_NORM: return STEP_NORM;
        case GGML_OP_MUL:      return STEP_GAMMA;
        case GGML_OP_ROPE:     return STEP_ROPE;
        case GGML_OP_MUL_MAT:  return ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD ? STEP_HADAMARD : N_STEPS;
        case GGML_OP_SET_ROWS: return STEP_STORE;
        default:               return N_STEPS;
    }
}

static const ggml_tensor * input_of(const ggml_tensor * node) {
    return node->src[node->op == GGML_OP_MUL_MAT ? 1 : 0];
}

int branch_nodes::first_step() const {
    return std::find_if(step.begin(), step.end(), [](const ggml_tensor * t) { return t != nullptr; }) - step.begin();
}

int branch_nodes::last_step() const {
    return N_STEPS - 1 - (std::find_if(step.rbegin(), step.rend(), [](const ggml_tensor * t) { return t != nullptr; }) - step.rbegin());
}

const ggml_tensor * branch_nodes::input() const {
    return input_of(step[first_step()]);
}

bool branch_nodes::add(const ggml_tensor * node) {
    const int next = step_of(node), last = last_step();
    if (next == N_STEPS || next <= last || (last == STEP_NORM) != (next == STEP_GAMMA) || (last >= 0 && !ggml_sycl_is_whole(input_of(node), output()))) {
        return false;
    }
    step[next] = node;
    return true;
}

static bool is_block_load(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->nb[1] % 8 == 0 && t->nb[2] % 8 == 0 && (uintptr_t) t->data % 8 == 0;
}

static bool is_norm_supported(const ggml_tensor * norm, const ggml_tensor * gamma) {
    return gamma != nullptr && gamma != norm && gamma->type == GGML_TYPE_F32 && gamma->ne[0] == norm->ne[0] && ggml_nrows(gamma) == 1 && ggml_is_contiguous(gamma) && (uintptr_t) gamma->data % 8 == 0;
}

static bool is_rope_supported(const ggml_tensor * rope) {
    const int n_dims = ggml_get_op_params_i32(rope, 1), mode = ggml_get_op_params_i32(rope, 2), offset = ggml_get_op_params_i32(rope, 15);
    if ((mode != GGML_ROPE_TYPE_NEOX && mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) || (n_dims != 64 && n_dims != 128) || n_dims > rope->ne[0] || offset != 0) {
        return false;
    }
    if (mode != GGML_ROPE_TYPE_NEOX) {
        int n_pairs = 0;
        for (int s = 0; s < 4; ++s) {
            n_pairs += ggml_get_op_params_i32(rope, 11 + s);
        }
        if (n_pairs <= 0) {
            return false;
        }
    }
    const float ext_factor = ggml_get_op_params_f32(rope, 7), attn_factor = ggml_get_op_params_f32(rope, 8);
    return ext_factor == 0.0f && attn_factor == 1.0f && rope->type == GGML_TYPE_F32 && rope->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(rope->src[1]) && rope->src[2] == nullptr;
}

static bool is_store_supported(const ggml_tensor * store, int64_t n_tokens) {
    const ggml_tensor * rows = store->src[1];
    const size_t        align = store->type == GGML_TYPE_F32 ? 8 : 4;
    return (store->type == GGML_TYPE_F32 || store->type == GGML_TYPE_F16 || store->type == GGML_TYPE_Q8_0) && store->nb[0] == ggml_type_size(store->type) && store->nb[1] % align == 0 && (uintptr_t) store->data % align == 0 &&
           store->ne[2] == 1 && store->ne[3] == 1 && rows->type == GGML_TYPE_I64 && ggml_is_contiguous(rows) && rows->ne[0] == n_tokens && ggml_nrows(rows) == 1;
}

bool describe(const branch_nodes & nodes, head_branch & b, int max_dims) {
    const auto [norm, gamma, rope, hadamard, store] = nodes.step;
    const ggml_tensor * x = nodes.input();
    if (!is_block_load(x)) {
        return false;
    }
    if (norm != nullptr || rope != nullptr) {
        b.n_dims       = x->ne[0];
        b.n_heads      = x->ne[1];
        b.n_tokens     = x->ne[2];
        b.head_stride  = x->nb[1] / sizeof(float);
        b.token_stride = x->nb[2] / sizeof(float);
        if (x->ne[3] != 1) {
            return false;
        }
    } else {
        const int64_t row = store != nullptr ? store->ne[0] : ggml_nelements(x);
        b.n_dims          = row % 256 == 0 && max_dims >= 256 ? 256 : 128;
        b.n_heads         = row / b.n_dims;
        b.n_tokens        = ggml_nelements(x) / row;
        b.head_stride     = b.n_dims;
        b.token_stride    = row;
        if (!ggml_is_contiguous(x)) {
            return false;
        }
    }
    if ((b.n_dims != 128 && b.n_dims != 256) || b.n_shares() > UINT16_MAX) {
        return false;
    }
    b.x = static_cast<const float *>(x->data);

    if (norm != nullptr) {
        if (gamma == nullptr || !is_norm_supported(norm, gamma->src[1])) {
            return false;
        }
        b.steps.gamma = static_cast<const float *>(gamma->src[1]->data);
        b.steps.eps   = ggml_get_op_params_f32(norm, 0);
    }
    if (rope != nullptr && (!is_rope_supported(rope) || rope->ne[0] != b.n_dims || rope->ne[1] != b.n_heads || rope->ne[2] != b.n_tokens || rope->ne[3] != 1)) {
        return false;
    }
    if (hadamard != nullptr) {
        const int64_t size = hadamard->src[0]->ne[0];
        if (hadamard->type != GGML_TYPE_F32 || (size & (size - 1)) != 0 || b.n_dims % size != 0) {
            return false;
        }
        b.steps.hadamard = size;
    }

    const ggml_tensor * out = nodes.output();
    const size_t        row = b.n_dims * b.n_heads;
    b.out.data              = static_cast<uint8_t *>(out->data);
    b.out.type              = out->type;
    b.out.head_stride       = ggml_row_size(out->type, b.n_dims);
    b.out.token_stride      = b.out.head_stride * b.n_heads;
    if (store != nullptr) {
        b.out.rows         = static_cast<const int64_t *>(store->src[1]->data);
        b.out.token_stride = store->nb[1];
        return is_store_supported(store, b.n_tokens) && (size_t) store->ne[0] == row;
    }
    return out->type == GGML_TYPE_F32 && ggml_is_contiguous(out);
}

// The axis of the positions that turns a pair, see ggml_mrope_cache_init of the CPU backend
static int axis_of(int pair, int mode, const int32_t * sections) {
    if (mode == GGML_ROPE_TYPE_NEOX) {
        return 0;
    }
    const int sector = pair % (sections[0] + sections[1] + sections[2] + sections[3]);
    if (mode == GGML_ROPE_TYPE_IMROPE) {
        const int axis = sector % 3;
        return sector < 3 * sections[axis] ? axis : 3;
    }
    int axis = 0;
    for (int end = sections[0]; axis < 3 && sector >= end; end += sections[axis]) {
        ++axis;
    }
    return axis;
}

void set_rope(ggml_backend_sycl_context & ctx, const ggml_tensor * rope, head_steps & s) {
    const int       mode = ggml_get_op_params_i32(rope, 2);
    const int32_t * p    = rope->op_params;
    s.n_pairs            = p[1] / 2;
    s.n_axes             = mode == GGML_ROPE_TYPE_NEOX ? 1 : 4;
    s.positions          = static_cast<const int32_t *>(rope->src[1]->data);

    void *& table = ctx.rope_tables[{ p[1], p[2], p[5], p[6], p[11], p[12], p[13], p[14] }];
    if (table == nullptr) {
        rope_table   t    = {};
        const double base = ggml_get_op_params_f32(rope, 5), scale = ggml_get_op_params_f32(rope, 6);
        for (int i = 0; i < s.n_pairs; ++i) {
            t.set(i, scale * std::pow(base, -(double) i / s.n_pairs), axis_of(i, mode, p + 11));
        }
        rope_table * dst_t = static_cast<rope_table *>(sycl::malloc_device(sizeof(t), *ctx.stream()));
        ctx.stream()->single_task([=]() { *dst_t = t; });
        table = dst_t;
    }
    s.rope = static_cast<const rope_table *>(table);
}

}  // namespace ggml_sycl_heads

using namespace ggml_sycl_heads;

// a run of nodes for one launch
struct head_nodes {
    std::vector<branch_nodes>        branches;
    ggml_sycl_kpool_nodes            blocks = {};
    const branch_nodes *             raw    = nullptr;  // the branch that stores raw keys for the blocks
    std::vector<const ggml_tensor *> nodes;
    std::vector<const ggml_tensor *> outputs;

    bool has_blocks() const { return blocks.store != nullptr; }

    // true if t is a result of the run, or memory that the run stores to
    bool writes(const ggml_tensor * t) const {
        const ggml_tensor * memory = ggml_sycl_view_root(t);
        return std::any_of(nodes.begin(), nodes.end(), [&](const ggml_tensor * node) { return ggml_sycl_view_root(node) == memory; });
    }
};

// the new keys of the blocks, without the table of the rope
static bool describe(const head_nodes & h, block_keys & k) {
    const ggml_sycl_kpool_nodes & n = h.blocks;
    if (n.raw->type != GGML_TYPE_Q8_0 || n.raw->ne[0] != block_keys::N_DIMS || n.raw->nb[1] % 4 != 0 || (uintptr_t) n.raw->data % 4 != 0 || !is_norm_supported(n.norm, n.gamma) || !is_rope_supported(n.rope)) {
        return false;
    }
    k.n_new            = n.store->src[1]->ne[0];
    k.n_members        = ggml_nelements(n.members) / k.n_new;
    k.members          = static_cast<const int32_t *>(n.members->data);
    k.cache            = static_cast<const uint8_t *>(n.raw->data);
    k.cell_stride      = n.raw->nb[1];
    k.scale            = ggml_get_op_params_f32(n.scale, 0);
    k.steps.gamma      = static_cast<const float *>(n.gamma->data);
    k.steps.eps        = ggml_get_op_params_f32(n.norm, 0);
    k.out.data         = static_cast<uint8_t *>(n.store->data);
    k.out.rows         = static_cast<const int64_t *>(n.store->src[1]->data);
    k.out.token_stride = n.store->nb[1];
    k.out.type         = n.store->type;
    if (h.raw != nullptr) {
        const ggml_tensor * store = h.raw->output(), * x = h.raw->input();
        if (h.raw->first_step() != STEP_STORE || store->type != GGML_TYPE_Q8_0 || store->data != n.raw->data || store->nb[1] != n.raw->nb[1] || store->ne[0] != block_keys::N_DIMS || x->ne[1] > MAX_TOKENS) {
            return false;
        }
        k.x            = static_cast<const float *>(x->data);
        k.token_stride = block_keys::N_DIMS;
        k.n_tokens     = x->ne[1];
        k.cells        = static_cast<const int64_t *>(store->src[1]->data);
    }
    return is_store_supported(n.store, k.n_new);
}

// adds the nodes that compute new block keys, returns the index of the last one
static int add_blocks(head_nodes & h, const ggml_cgraph * cgraph, int i) {
    ggml_sycl_kpool_nodes blocks;
    const int             last = h.has_blocks() ? -1 : ggml_sycl_match_kpool_rope_set_rows(cgraph, i, blocks);
    if (last < 0 || h.writes(blocks.store) || h.writes(blocks.members) || h.writes(blocks.rope->src[1])) {
        return -1;
    }
    const auto raw = std::find_if(h.branches.begin(), h.branches.end(), [&](const branch_nodes & b) { return ggml_sycl_view_root(b.output()) == ggml_sycl_view_root(blocks.raw); });
    if (raw == h.branches.end() && h.writes(blocks.raw)) {
        return -1;
    }
    h.blocks = blocks;
    h.raw    = raw != h.branches.end() ? &*raw : nullptr;
    block_keys k;
    if (!describe(h, k)) {
        h.blocks = {};
        h.raw    = nullptr;
        return -1;
    }
    std::copy_if(cgraph->nodes + i, cgraph->nodes + last + 1, std::back_inserter(h.nodes), [](const ggml_tensor * t) { return !ggml_sycl_is_idle(t); });
    return last;
}

static bool add_node(head_nodes & h, const ggml_tensor * node) {
    const int step = step_of(node);
    if (step == N_STEPS) {
        return false;
    }
    const ggml_tensor * input = input_of(node);
    const auto          last  = std::find_if(h.branches.begin(), h.branches.end(), [&](const branch_nodes & b) { return ggml_sycl_is_whole(input, b.output()); });
    const bool          is_new = last == h.branches.end();
    for (const ggml_tensor * src : node->src) {
        if (src != nullptr && (is_new || src != input) && h.writes(src)) {
            return false;
        }
    }
    if (is_new) {
        if (step == STEP_GAMMA || h.branches.size() == MAX_BRANCHES || (step == STEP_STORE && h.has_blocks() && ggml_sycl_view_root(node) == ggml_sycl_view_root(h.blocks.raw))) {
            return false;
        }
        h.branches.push_back({});
        h.branches.back().step[step] = node;
    } else if (!last->add(node)) {
        return false;
    }
    h.nodes.push_back(node);
    return true;
}

// the longest run from node i on, up to node `end`
static head_nodes find_nodes(const ggml_cgraph * cgraph, int i, int end) {
    head_nodes h;
    h.branches.reserve(MAX_BRANCHES);  // h.raw points to one of them
    for (int j = i; j < end; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_sycl_is_idle(node)) {
            continue;
        }
        if (node->op == GGML_OP_GET_ROWS) {
            j = add_blocks(h, cgraph, j);
            if (j < 0) {
                break;
            }
        } else if (!add_node(h, node)) {
            break;
        }
    }
    return h;
}

static int match(const ggml_cgraph * cgraph, int i, head_nodes & h) {
    if (step_of(cgraph->nodes[i]) == N_STEPS && cgraph->nodes[i]->op != GGML_OP_GET_ROWS) {
        return 0;
    }
    // a branch without a kernel ends the run in front of it
    int end = cgraph->n_nodes;
    while (end > i) {
        h = find_nodes(cgraph, i, end);
        const auto bad = std::find_if(h.branches.begin(), h.branches.end(), [](const branch_nodes & nodes) { head_branch b; return !describe(nodes, b); });
        if (bad == h.branches.end()) {
            break;
        }
        const ggml_tensor * first = bad->step[bad->first_step()];
        end                       = std::find(cgraph->nodes + i, cgraph->nodes + end, first) - cgraph->nodes;
    }
    // norms alone have kernels of their own that also take the node behind
    const bool has_more = std::any_of(h.branches.begin(), h.branches.end(), [](const branch_nodes & b) { return b.last_step() > STEP_GAMMA; });
    if (end == i || h.nodes.size() < 2 || !(has_more || h.has_blocks())) {
        return 0;
    }
    for (const branch_nodes & b : h.branches) {
        h.outputs.push_back(b.output());
    }
    if (h.has_blocks()) {
        h.outputs.push_back(h.blocks.store);
    }
    return ggml_sycl_match_run(cgraph, i, h.nodes, h.outputs, h.raw != nullptr ? ggml_sycl_view_root(h.blocks.raw) : nullptr);
}

static bool is_enabled(const ggml_backend_sycl_context & ctx) {
    return g_ggml_sycl_k8_heads && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(ctx.device);
}

int ggml_sycl_match_heads(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    head_nodes h;
    return is_enabled(ctx) ? match(cgraph, i, h) : 0;
}

int ggml_sycl_try_fuse_heads(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    head_nodes h;
    const int  n = is_enabled(ctx) ? match(cgraph, i, h) : 0;
    if (n == 0) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, h.outputs.back(), /*num_src=*/2);
    head_branch branches[MAX_BRANCHES];
    for (size_t b = 0; b < h.branches.size(); ++b) {
        describe(h.branches[b], branches[b]);
        if (const ggml_tensor * rope = h.branches[b].step[STEP_ROPE]) {
            set_rope(ctx, rope, branches[b].steps);
        }
    }
    block_keys keys;
    if (h.has_blocks()) {
        describe(h, keys);
        set_rope(ctx, h.blocks.rope, keys.steps);
    }
    launch_heads(*ctx.stream(), branches, keys);
    return n;
}

#else

int ggml_sycl_match_heads(const ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

int ggml_sycl_try_fuse_heads(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
