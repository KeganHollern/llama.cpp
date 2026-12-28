#include "moe-tiles.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "dense.hpp"
#include "fused-gemm.hpp"
#include "fusion.hpp"
#include "ggml-backend-impl.h"
#include "tile-weights.hpp"

using namespace ggml_sycl_tiles;

bool ggml_sycl_can_be_tiles(const ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return true;
    }
    const auto * extra    = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    const bool   has_rest = w->type == GGML_TYPE_Q8_0 && w->ne[2] == 1 && w->ne[1] % ROWS == REST;
    return extra != nullptr && !extra->optimized_feature.reorder && !extra->optimized_feature.no_tiles && w->buffer->buft == ggml_backend_sycl_buffer_type(ctx.device) && ggml_is_contiguous(w) && w->ne[0] % QK_K == 0 &&
           (w->ne[1] % ROWS == 0 || has_rest) && w->ne[3] == 1 && (uintptr_t) w->data % 8 == 0;
}

// the counters of the schedule are in the local memory
static bool can_be_expert_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    return ggml_sycl_is_in_tiles(w) || (ggml_sycl_can_be_tiles(ctx, w) && w->ne[2] <= GGML_SYCL_MMID_SCHED_MAX_EXPERTS &&
           3 * (w->ne[2] + 1) * sizeof(uint32_t) <= ctx.stream()->get_device().get_info<sycl::info::device::local_mem_size>());
}

void ggml_sycl_to_tiles(sycl::queue & q, const ggml_tensor * w) {
    with_tile_type(w->type, [&](auto tag) {
        using block_q_t      = typename decltype(tag)::block_t;
        const size_t n_rows  = ggml_nrows(w), n_blocks = w->nb[1] / sizeof(block_q_t);
        const size_t n_copy  = std::min(n_rows, std::max<size_t>(1, (32 << 20) / (ROWS * w->nb[1])) * ROWS);
        block_q_t *  data    = static_cast<block_q_t *>(w->data);
        block_q_t *  copy    = static_cast<block_q_t *>(ggml_sycl_malloc_device(n_copy * w->nb[1], q));
        GGML_ASSERT(copy != nullptr && "no memory to change the layout of a weight");

        for (size_t row = 0; row < n_rows; row += n_copy) {
            const size_t n = std::min(n_copy, n_rows - row);
            q.copy<block_q_t>(data + row * n_blocks, copy, n * n_blocks);
            launch_to_tiles(q, copy, data + row * n_blocks, n, n_blocks);
        }
        q.wait();
        ggml_sycl_free_device(copy, q);
    });
}

void ggml_sycl_make_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * w) {
    if (ggml_sycl_is_in_tiles(w)) {
        return;
    }
    // a recording would convert the weight again at each replay
    GGML_ASSERT(ctx.stream()->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording);
    ggml_sycl_to_tiles(*ctx.stream(), w);
    static_cast<ggml_tensor_extra_gpu *>(w->extra)->optimized_feature.tiles = true;
    ++g_ggml_sycl_layout_changes;
}

static constexpr int SEARCH = 64;  // nodes from the first one of a block to the last one

// down . (silu(gate . x) * (up . x)), as MUL_MAT_ID or as MUL_MAT
struct expert_nodes {
    const ggml_tensor * gate = nullptr;
    const ggml_tensor * up   = nullptr;
    const ggml_tensor * glu  = nullptr;
    const ggml_tensor * down = nullptr;
};

// The nodes of build_moe_ffn with a weighted sum over the experts of each token
struct moe_block {
    const ggml_tensor *              logits = nullptr;  // of the router, null if other nodes choose the experts
    expert_nodes                     experts;
    const ggml_tensor *              weights = nullptr;
    expert_nodes                     shared;            // the expert that all tokens use
    const ggml_tensor *              scale = nullptr;   // sigmoid(scale . x) is the weight of the shared expert, null if there is none
    std::vector<const ggml_tensor *> nodes;             // the last one is the output

    const ggml_tensor * ids() const { return experts.down->src[2]; }
    const ggml_tensor * out() const { return nodes.back(); }
    void                add(std::initializer_list<const ggml_tensor *> more) { nodes.insert(nodes.end(), more); }
    void                add(const expert_nodes & e) { add({ e.gate, e.up, e.glu, e.down }); }
};

static const ggml_tensor * without_reshape(const ggml_tensor * t) {
    while (t->op == GGML_OP_RESHAPE) {
        t = t->src[0];
    }
    return t;
}

// source i of a node, null if it is not the result of this operation
static const ggml_tensor * source(const ggml_tensor * node, int i, ggml_op op) {
    const ggml_tensor * t = node != nullptr && node->src[i] != nullptr ? without_reshape(node->src[i]) : nullptr;
    return t != nullptr && t->op == op ? t : nullptr;
}

static bool find_expert(const ggml_tensor * down, ggml_op op, expert_nodes & e) {
    if (down->op != op || down->src[1]->op != GGML_OP_GLU) {
        return false;
    }
    const ggml_tensor * glu = down->src[1];
    e = { glu->src[0], glu->src[1], glu, down };
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) /* swapped */ || e.up == nullptr || e.gate->op != op || e.up->op != op ||
            e.gate->src[1] != e.up->src[1] || e.gate->src[0]->type != e.up->src[0]->type) {
        return false;
    }
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        if (node->type != GGML_TYPE_F32 || ggml_sycl_has_scale(node) || !ggml_sycl_src1_f16_ok(node)) {
            return false;
        }
    }
    const ggml_tensor * x = e.gate->src[1];
    return x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float);
}

// Row k of rows [n, n_rows, n_tokens] for each token
static bool is_row(const ggml_tensor * t, const ggml_tensor * rows, int64_t k) {
    return t->op == GGML_OP_VIEW && t->view_src == rows && t->view_offs == k * rows->nb[1] && t->ne[0] == rows->ne[0] && t->ne[1] == rows->ne[2] && t->nb[1] == rows->nb[2] && ggml_nrows(t) == t->ne[1];
}

static bool find_experts(const ggml_tensor * sum, moe_block & b) {
    const ggml_tensor * rows = sum->src[1] != nullptr ? sum->src[1]->view_src : nullptr;
    if (rows == nullptr || rows->op != GGML_OP_MUL) {
        return false;
    }
    for (int64_t k = rows->ne[1] - 1; k > 0; --k) {
        if (sum->op != GGML_OP_ADD || !is_row(sum->src[1], rows, k)) {
            return false;
        }
        b.add({ sum });
        sum = sum->src[0];
    }
    for (int i = 0; i < 2 && is_row(sum, rows, 0); ++i) {
        if (find_expert(rows->src[i], GGML_OP_MUL_MAT_ID, b.experts) && ggml_are_same_shape(b.experts.down, rows)) {
            b.weights = rows->src[1 - i];
            b.add({ rows });
            b.add(b.experts);
            return true;
        }
    }
    return false;
}

static bool find_shared_expert(const ggml_tensor * scaled, moe_block & b) {
    for (int i = 0; scaled != nullptr && i < 2; ++i) {
        const ggml_tensor * sigmoid = source(scaled, i, GGML_OP_UNARY);
        const ggml_tensor * dot     = source(sigmoid, 0, GGML_OP_MUL_MAT);
        if (dot != nullptr && !ggml_sycl_has_scale(dot) && ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID && find_expert(scaled->src[1 - i], GGML_OP_MUL_MAT, b.shared) &&
                without_reshape(dot->src[1]) == without_reshape(b.shared.gate->src[1])) {
            b.scale = dot->src[0];
            b.add({ scaled, sigmoid, dot });
            b.add(b.shared);
            return true;
        }
    }
    return false;
}

// A softmax over the logits, the experts with the largest probabilities, and their share of the sum of these. The sum is far above the limit of the CLAMP.
static bool find_router(const ggml_backend_sycl_context & ctx, moe_block & b) {
    const ggml_tensor * ids    = b.ids();
    const ggml_tensor * share  = without_reshape(b.weights);
    const ggml_tensor * chosen = source(share, 0, GGML_OP_GET_ROWS);
    const ggml_tensor * clamp  = source(share, 1, GGML_OP_CLAMP);
    const ggml_tensor * sum    = source(clamp, 0, GGML_OP_SUM_ROWS);
    const ggml_tensor * probs  = source(chosen, 0, GGML_OP_SOFT_MAX);
    const ggml_tensor * logits = source(probs, 0, GGML_OP_MUL_MAT);
    const ggml_tensor * order  = ids->view_src;
    if (share->op != GGML_OP_DIV || sum == nullptr || logits == nullptr || order == nullptr || order->op != GGML_OP_ARGSORT || source(sum, 0, GGML_OP_GET_ROWS) != chosen || chosen->src[1] != ids ||
            order->src[0] != probs) {
        return false;
    }
    const int64_t n_experts = logits->ne[0], n_used = ids->ne[0];
    if (n_experts != b.experts.gate->src[0]->ne[2] || n_experts > MAX_ROUTED || n_experts % 64 != 0 || n_used > MAX_USED || ggml_is_quantized(logits->src[0]->type) || ggml_sycl_has_scale(logits) || !ggml_sycl_can_mul_mat_dense(ctx, logits) ||
            probs->src[1] != nullptr || probs->src[2] != nullptr || ggml_get_op_params_f32(probs, 0) != 1.0f || ggml_get_op_params_i32(order, 0) != GGML_SORT_ORDER_DESC || ids->view_offs != 0 ||
            ids->nb[1] != order->nb[1] || sum->ne[1] != ids->ne[1] || ggml_get_op_params_f32(clamp, 0) * n_experts > n_used || ggml_get_op_params_f32(clamp, 1) < 1.0f) {
        return false;
    }
    b.logits = logits;
    b.add({ share, clamp, sum, chosen, order, probs, logits });
    return true;
}

static bool find_block(const ggml_backend_sycl_context & ctx, const ggml_tensor * out, bool with_router, moe_block & b) {
    if (out->op != GGML_OP_ADD) {
        return false;
    }
    b = {};
    const ggml_tensor * sum = out;  // of the experts
    for (int i = 0; b.scale == nullptr && i < 2; ++i) {
        if (find_shared_expert(source(out, i, GGML_OP_MUL), b)) {
            b.add({ out });
            sum = out->src[1 - i];
        }
    }
    if (!find_experts(sum, b) || (with_router && !find_router(ctx, b))) {
        return false;
    }
    std::iter_swap(std::find(b.nodes.begin(), b.nodes.end(), out), b.nodes.end() - 1);
    return true;
}

static bool are_expert_weights(ggml_backend_sycl_context & ctx, const expert_nodes & e) {
    const ggml_tensor * ids = e.gate->src[2];
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        if (node->src[2] != ids || !is_expert_type(node->src[0]->type) || !can_be_expert_tiles(ctx, node->src[0])) {
            return false;
        }
    }
    return e.gate->src[1]->ne[1] == 1 && ids->nb[0] == sizeof(int32_t);
}

// The launches give two threads to each tile of the shared expert, in whole rows of the range of the other experts
static bool are_shared_weights(const ggml_backend_sycl_context & ctx, const moe_block & b) {
    for (const ggml_tensor * node : { b.shared.gate, b.shared.up, b.shared.down }) {
        const ggml_tensor * w = node->src[0];
        if (w->type != GGML_TYPE_Q8_0 || w->ne[2] != 1 || w->ne[1] % ROWS != 0 || !ggml_sycl_can_be_tiles(ctx, w)) {
            return false;
        }
    }
    const int64_t n_embd = b.experts.gate->src[0]->ne[0], n_ff = b.experts.gate->src[0]->ne[1], n_shared = b.shared.gate->src[0]->ne[1];
    return without_reshape(b.shared.gate->src[1]) == without_reshape(b.experts.gate->src[1]) && b.scale->type == GGML_TYPE_F32 && ggml_nelements(b.scale) == n_embd &&
           n_embd <= MAX_SHARED_BLOCKS * QK_K && n_shared <= MAX_SHARED_HIDDEN * QK_K && n_ff % (2 * ROWS) == 0 && 2 * n_shared % n_ff == 0;
}

// for any number of tokens
static bool is_block(ggml_backend_sycl_context & ctx, const moe_block & b) {
    const ggml_tensor * w = b.weights, * ids = b.ids(), * out = b.out();
    return are_expert_weights(ctx, b.experts) && w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == 1 && w->ne[1] == ids->ne[0] && w->ne[2] == ids->ne[1] &&
           out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && ggml_nelements(out) == b.experts.down->ne[0] * ids->ne[1] && (b.scale == nullptr || are_shared_weights(ctx, b));
}

static bool can_start_block(const ggml_backend_sycl_context & ctx, const ggml_tensor * node) {
    return (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) && g_ggml_sycl_moe_tiles && g_ggml_sycl_enable_fusion && g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(ctx.device);
}

static bool find_small_block(ggml_backend_sycl_context & ctx, const ggml_tensor * out, bool with_router, moe_block & b) {
    return find_block(ctx, out, with_router, b) && b.ids()->ne[1] <= MAX_TOKENS && ggml_nelements(b.ids()) <= MAX_PAIRS && is_block(ctx, b);
}

// the number of nodes of the small batch that starts at node i, 0 if there is none
static int match_small_block(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, moe_block & b) {
    for (int j = std::min(cgraph->n_nodes, i + SEARCH) - 1; j > i; --j) {
        for (const bool with_router : { true, false }) {
            if (find_small_block(ctx, cgraph->nodes[j], with_router, b)) {
                if (const int n = ggml_sycl_match_run(cgraph, i, b.nodes, { b.out() })) {
                    return n;
                }
            }
        }
    }
    return 0;
}

// {gate, up, glu, down} from node i on. The sum over the experts of a large batch is a kernel of its own.
static constexpr int N_EXPERT_NODES = 4;

static bool match_experts(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i, expert_nodes & e) {
    return ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID }, { i + N_EXPERT_NODES - 1 }) &&
           find_expert(cgraph->nodes[i + N_EXPERT_NODES - 1], GGML_OP_MUL_MAT_ID, e) && e.glu == cgraph->nodes[i + 2] && are_expert_weights(ctx, e);
}

int ggml_sycl_gather_moe_tiles(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params) {
    for (const bool with_router : { true, false }) {
        moe_block b;
        if (find_small_block(ctx, cgraph->nodes[i], with_router, b) && can_start_block(ctx, b.experts.gate)) {
            const int last = ggml_sycl_gather_run(cgraph, b.nodes, { b.out() }, params);
            if (last >= 0) {
                return last;
            }
        }
    }
    return -1;
}

int ggml_sycl_match_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!can_start_block(ctx, cgraph->nodes[i])) {
        return 0;
    }
    moe_block    b;
    expert_nodes e;
    const int    n = match_small_block(ctx, cgraph, i, b);
    return n == 0 && match_experts(ctx, cgraph, i, e) ? N_EXPERT_NODES : n;
}

static expert_ids ids_of(const ggml_tensor * ids) {
    return { static_cast<const int32_t *>(ids->data), ids->nb[1], (int) ids->ne[0], (int) ids->ne[1] };
}

static token_rows rows_of(const ggml_tensor * t) {
    return { static_cast<uint8_t *>(t->data), t->nb[1], t->nb[2], (int) t->ne[1] };
}

// the pairs of a token and an expert slot in the order of the experts, in chunks
struct moe_schedule {
    const int                                         n_chunks;
    ggml_sycl_pool_alloc<mmid_row_mapping>            pairs;
    ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> chunks;

    moe_schedule(ggml_backend_sycl_context & ctx, const expert_ids & ids, int64_t n_experts)
        : n_chunks(ggml_sycl_mmid_max_tiles(ids.n_pairs(), n_experts, MAX_CHUNK)),
          pairs(ctx.pool(), ids.n_pairs() + MAX_CHUNK), chunks(ctx.pool(), n_chunks) {
        ggml_sycl_build_mmid_schedule(ids.data, ids.stride, n_experts, ids.n_used, ids.n_tokens, MAX_CHUNK, pairs.get(), chunks.get(), ctx.stream());
    }

    large_batch batch(const expert_ids & ids) { return { reinterpret_cast<const int32_t *>(chunks.get()), reinterpret_cast<const int32_t *>(pairs.get()), n_chunks, ids.n_used }; }
};

template <typename batch_t> static void run_glu(sycl::queue & q, const expert_nodes & e, const packed_block * x, const batch_t & batch, packed_halves * hidden, const shared_expert & shared = {}) {
    with_expert_type(e.gate->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_glu<tile_t>(q, tiles_of(e.gate->src[0]), tiles_of(e.up->src[0]), x, batch, hidden, shared);
    });
}

static void run_down(ggml_backend_sycl_context & ctx, const packed_halves * x, int x_rows, const large_batch & batch, const ggml_tensor * dst) {
    const ggml_tensor * ids = dst->src[2];
    ggml_sycl_zero_skipped_rows({ static_cast<char *>(dst->data), nullptr, dst->ne[1], dst->nb[1], dst->nb[2] }, dst->ne[0], static_cast<const int32_t *>(ids->data), ids->nb[1], ids->ne[0], ids->ne[1], ctx.stream());
    with_expert_type(dst->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_down<tile_t>(*ctx.stream(), tiles_of(dst->src[0]), x, x_rows, batch, (int) ids->ne[0], rows_of(dst));
    });
}

static void make_tiles(ggml_backend_sycl_context & ctx, const expert_nodes & e) {
    for (const ggml_tensor * node : { e.gate, e.up, e.down }) {
        ggml_sycl_make_tiles(ctx, node->src[0]);
    }
}

static void make_tiles(ggml_backend_sycl_context & ctx, const moe_block & b) {
    make_tiles(ctx, b.experts);
    if (b.scale != nullptr) {
        make_tiles(ctx, b.shared);
    }
}

void ggml_sycl_prepare_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!can_start_block(ctx, cgraph->nodes[i])) {
        return;
    }
    expert_nodes e;
    if (match_experts(ctx, cgraph, i, e)) {
        make_tiles(ctx, e);
    }
    // the shared expert of a large batch runs in ordinary MUL_MAT nodes, and these would give its weights another layout
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + SEARCH); ++j) {
        moe_block b;
        if (find_block(ctx, cgraph->nodes[j], false, b) && is_block(ctx, b)) {
            make_tiles(ctx, b);
        }
    }
}

static void run_small(ggml_backend_sycl_context & ctx, const moe_block & b) {
    sycl::queue &       q             = *ctx.stream();
    const ggml_tensor * x             = b.experts.gate->src[1];
    const expert_ids    ids           = ids_of(b.ids());
    const int           n_blocks      = x->ne[0] / QK_K;
    const int           hidden_blocks = b.experts.gate->ne[0] / QK_K;
    const int           shared_blocks = b.scale != nullptr ? b.shared.gate->ne[0] / QK_K : 0;

    ggml_sycl_pool_alloc<packed_block>  packed(ctx.pool(), ids.n_tokens * n_blocks);
    ggml_sycl_pool_alloc<packed_halves> hidden(ctx.pool(), ids.n_pairs() * hidden_blocks + ids.n_tokens * shared_blocks);
    ggml_sycl_pool_alloc<chunk_table>   table(ctx.pool(), 1);

    shared_expert shared;
    const float * scale = nullptr;
    if (b.scale != nullptr) {
        shared = { tiles_of(b.shared.gate->src[0]), tiles_of(b.shared.up->src[0]), tiles_of(b.shared.down->src[0]), table.get(), hidden.get() + ids.n_pairs() * hidden_blocks, ids.n_tokens };
        scale  = static_cast<const float *>(b.scale->data);
    }
    expert_router router;
    if (b.logits != nullptr) {
        ggml_sycl_mul_mat_dense(ctx, b.logits);
        router = { static_cast<const float *>(b.logits->data), b.logits->nb[1] / sizeof(float), (int) b.logits->ne[0] };
    }
    launch_start(q, rows_of(x), n_blocks, packed.get(), router, ids, static_cast<const float *>(b.weights->data), scale, table.get());
    run_glu(q, b.experts, packed.get(), small_batch(table.get(), ids), hidden.get(), shared);
    with_expert_type(b.experts.down->src[0]->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_down_sum<tile_t>(q, tiles_of(b.experts.down->src[0]), hidden.get(), table.get(), ids, static_cast<float *>(b.out()->data), shared);
    });
}

static void run_large(ggml_backend_sycl_context & ctx, const expert_nodes & e) {
    sycl::queue &       q             = *ctx.stream();
    const ggml_tensor * x             = e.gate->src[1];
    const expert_ids    ids           = ids_of(e.gate->src[2]);
    const int           n_blocks      = x->ne[0] / QK_K;
    const int           hidden_blocks = e.gate->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_block>  packed(ctx.pool(), (size_t) ids.n_tokens * n_blocks);
    ggml_sycl_pool_alloc<packed_halves> hidden(ctx.pool(), (size_t) ids.n_pairs() * hidden_blocks);
    launch_pack(q, rows_of(x), ids.n_tokens, n_blocks, packed.get());
    moe_schedule schedule(ctx, ids, e.gate->src[0]->ne[2]);
    run_glu(q, e, packed.get(), schedule.batch(ids), hidden.get());
    run_down(ctx, hidden.get(), ids.n_used, schedule.batch(ids), e.down);
}

// The first launches read the inputs of the block and the last one writes its output, so the output of a large batch may share memory with an input.
int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!can_start_block(ctx, cgraph->nodes[i])) {
        return 0;
    }
    moe_block b;
    if (const int n = match_small_block(ctx, cgraph, i, b)) {
        scope_op_debug_print scope_dbg_print(__func__, b.out(), /*num_src=*/2);
        make_tiles(ctx, b);
        run_small(ctx, b);
        return n;
    }
    expert_nodes e;
    if (match_experts(ctx, cgraph, i, e)) {
        scope_op_debug_print scope_dbg_print(__func__, e.down, /*num_src=*/2);
        ggml_sycl_prepare_moe_tiles(ctx, cgraph, i);
        run_large(ctx, e);
        return N_EXPERT_NODES;
    }
    return 0;
}

void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x        = dst->src[1];
    const expert_ids    ids      = ids_of(dst->src[2]);
    const int           n_blocks = x->ne[0] / QK_K;

    ggml_sycl_pool_alloc<packed_halves> packed(ctx.pool(), (size_t) ids.n_tokens * x->ne[1] * n_blocks);
    launch_pack(*ctx.stream(), rows_of(x), ids.n_tokens, n_blocks, packed.get());
    moe_schedule schedule(ctx, ids, dst->src[0]->ne[2]);
    run_down(ctx, packed.get(), (int) x->ne[1], schedule.batch(ids), dst);
}

void ggml_sycl_mul_mat_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * w        = dst->src[0];
    const ggml_tensor * x        = dst->src[1];
    const int           n_tokens = ggml_nrows(x), n_blocks = x->ne[0] / QK_K;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] == n_tokens);

    const auto rows = [](const ggml_tensor * t) { return token_rows{ static_cast<uint8_t *>(t->data), 0, t->nb[1], 1 }; };

    ggml_sycl_pool_alloc<packed_block> packed(ctx.pool(), (size_t) n_tokens * n_blocks);
    launch_pack(*ctx.stream(), rows(x), n_tokens, n_blocks, packed.get());
    with_tile_type(w->type, [&](auto tag) {
        using tile_t = typename decltype(tag)::type;
        launch_mul_mat<tile_t>(*ctx.stream(), tiles_of(w), w->ne[1] % ROWS != 0, packed.get(), n_tokens, rows(dst));
    });
}

#else

bool ggml_sycl_can_be_tiles(const ggml_backend_sycl_context &, const ggml_tensor *) {
    return false;
}

void ggml_sycl_to_tiles(sycl::queue &, const ggml_tensor *) {
    GGML_ABORT("no kernels for tiles");
}

void ggml_sycl_make_tiles(ggml_backend_sycl_context &, const ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

int ggml_sycl_gather_moe_tiles(ggml_backend_sycl_context &, ggml_cgraph *, int, ggml_backend_graph_optimize_params *) {
    return -1;
}

int ggml_sycl_match_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_prepare_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {}

int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context &, ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

void ggml_sycl_mul_mat_tiles(ggml_backend_sycl_context &, ggml_tensor *) {
    GGML_ABORT("built without XMX");
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
