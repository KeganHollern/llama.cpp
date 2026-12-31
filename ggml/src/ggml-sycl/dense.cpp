#include "dense.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX

#include "dense-kernels.hpp"
#include "fusion.hpp"
#include "ggml-backend-impl.h"
#include "moe-tiles.hpp"

#include <algorithm>

using namespace ggml_sycl_dense;

static constexpr int MIN_INPUTS  = 256;   // of a thread
static constexpr int MAX_BYTES   = 2048;  // of a row for one thread
static constexpr int MIN_THREADS = 1024;  // of a B-series GPU, with 256 registers each

// The threads of a team share a row. Few long threads need fewer starts, but they must be enough to keep the memory busy.
static int inputs_of_thread(int64_t n_inputs, int64_t n_teams, int input_bytes) {
    int n = MIN_INPUTS;
    while (2 * n * input_bytes <= MAX_BYTES && n_inputs % (2 * n) == 0 && n_teams * (n_inputs / (2 * n)) >= MIN_THREADS) {
        n *= 2;
    }
    return n;
}

template <typename F> static void with_matrix_type(ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            return f([](auto... args) { return q8_0_matrix(args...); });
        case GGML_TYPE_F32:
            return f([](auto... args) { return float_matrix<float>(args...); });
        case GGML_TYPE_F16:
            return f([](auto... args) { return float_matrix<sycl::half>(args...); });
        case GGML_TYPE_BF16:
            return f([](auto... args) { return float_matrix<bf16_bits>(args...); });
        default:
            GGML_ABORT("no dense kernel for %s", ggml_type_name(type));
    }
}

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    if (dst->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * x = dst->src[1];
    if (w->type == GGML_TYPE_Q8_0) {
        static const int q8_max_t = ggml_sycl_get_env("GGML_SYCL_DENSE_Q8_MAX_T", 8);
        static const int q8_max_k = ggml_sycl_get_env("GGML_SYCL_DENSE_Q8_MAX_K", 2048);
        if (x->ne[1] > q8_max_t || w->ne[0] > q8_max_k) {
            return false;
        }
    }
    return g_ggml_sycl_dense_fp32 && g_ggml_sycl_enable_esimd && ggml_sycl_xmx_enabled(ctx.device) && dst->op == GGML_OP_MUL_MAT &&
           (w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16) &&
           x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && x->ne[1] <= MAX_TOKENS && ggml_nrows(x) == x->ne[1] && ggml_nrows(w) == w->ne[1] &&
           ggml_is_contiguous(w) && x->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && w->ne[0] % MIN_INPUTS == 0 && w->ne[1] % ROWS == 0 &&
           w->ne[0] <= MIN_INPUTS * MAX_TEAM && w->buffer != nullptr && w->buffer->buft == ggml_backend_sycl_buffer_type(ctx.device) && (uintptr_t) w->data % 8 == 0;
}

template <int T, typename matrix_t> static void mul_mat(sycl::queue & q, int n_inputs, const matrix_t & m, const token_inputs & x, float * out, size_t out_stride) {
    constexpr int MAX_INPUTS = MAX_BYTES / matrix_t::INPUT_BYTES;
    if (n_inputs == 256) {
        launch_mul_mat<T, 256>(q, m, x, out, out_stride);
    } else if (n_inputs == 512) {
        launch_mul_mat<T, 512>(q, m, x, out, out_stride);
    } else if constexpr (MAX_INPUTS >= 1024) {
        if (n_inputs == 1024) {
            launch_mul_mat<T, 1024>(q, m, x, out, out_stride);
        } else if constexpr (MAX_INPUTS >= 2048) {
            launch_mul_mat<T, 2048>(q, m, x, out, out_stride);
        }
    }
}

bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * w     = dst->src[0];
    const ggml_tensor * x     = dst->src[1];
    const auto *        extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
    if (w->type == GGML_TYPE_Q8_0 && (extra == nullptr || !extra->optimized_feature.reorder)) {
        return false;
    }
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const token_inputs inputs{ static_cast<const float *>(x->data), x->nb[1] / sizeof(float), (int) x->ne[1] };
    with_matrix_type(w->type, [&](auto make) {
        const auto m = make(w->data, (int) w->ne[0], (int) w->ne[1]);
        const int  n = inputs_of_thread(w->ne[0], w->ne[1] / ROWS, m.INPUT_BYTES);
        with_constant<MAX_TOKENS>(inputs.n_tokens, [&](auto tokens) { mul_mat<tokens>(*ctx.stream(), n, m, inputs, static_cast<float *>(dst->data), dst->nb[1] / sizeof(float)); });
    });
    return true;
}

static constexpr int SEARCH = 128;  // nodes from the first matrix with the same inputs to the last one

// matrices whose results go into a GLU have a kernel of their own
static bool feeds_glu(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * t = cgraph->nodes[i];
    return std::any_of(cgraph->nodes + i + 1, cgraph->nodes + std::min(i + 3, cgraph->n_nodes), [&](const ggml_tensor * next) { return next->op == GGML_OP_GLU && (next->src[0] == t || next->src[1] == t); });
}

static bool can_share_launch(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * t = cgraph->nodes[i];
    return ggml_sycl_can_mul_mat_dense(ctx, t) && (t->src[0]->type == GGML_TYPE_Q8_0 || t->src[0]->type == GGML_TYPE_BF16) && !ggml_sycl_is_in_tiles(t->src[0]) && !ggml_sycl_has_scale(t) &&
           !feeds_glu(cgraph, i);
}

static bool have_same_inputs(const ggml_tensor * a, const ggml_tensor * b) {
    return a->src[1] == b->src[1] && a->src[0]->ne[0] == b->src[0]->ne[0];
}

int ggml_sycl_gather_mul_mats(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || !can_share_launch(ctx, cgraph, i)) {
        return -1;
    }
    const ggml_tensor * first  = cgraph->nodes[i];
    const ggml_tensor * inputs = ggml_sycl_view_root(first->src[1]);
    int                 last   = i;
    for (int j = i + 1; j < std::min(cgraph->n_nodes, i + SEARCH) && last - i + 1 < MAX_JOBS; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!ggml_sycl_is_idle(t) && ggml_sycl_view_root(t) == inputs) {
            break;  // from here on the inputs have other values
        }
        const auto writes_weight = [&](const ggml_tensor * node) { return !ggml_sycl_is_idle(node) && ggml_sycl_view_root(node) == ggml_sycl_view_root(t->src[0]); };
        if (can_share_launch(ctx, cgraph, j) && have_same_inputs(first, t) && std::none_of(cgraph->nodes + last + 1, cgraph->nodes + j, writes_weight)) {
            std::rotate(cgraph->nodes + last + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
            ++last;
        }
    }
    return last > i ? last : -1;
}

int ggml_sycl_try_fuse_mul_mats(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!g_ggml_sycl_enable_fusion || !can_share_launch(ctx, cgraph, i)) {
        return 0;
    }
    const ggml_tensor *              first = cgraph->nodes[i], * x = first->src[1];
    std::vector<const ggml_tensor *> nodes;
    int                              n = 0;
    for (int j = i; j < cgraph->n_nodes && nodes.size() < MAX_JOBS; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (ggml_sycl_is_idle(t)) {
            continue;
        }
        const auto is_apart = [&](const ggml_tensor * other) { return ggml_sycl_spans_disjoint(t, other); };
        if (!can_share_launch(ctx, cgraph, j) || !have_same_inputs(first, t) || !is_apart(x) || !std::all_of(nodes.begin(), nodes.end(), is_apart)) {
            break;
        }
        nodes.push_back(t);
        n = j - i + 1;
    }
    if (nodes.size() < 2) {
        return 0;
    }

    matrix_jobs jobs;
    int64_t     n_teams = 0;
    jobs.n_inputs       = first->src[0]->ne[0];
    for (size_t j = 0; j < nodes.size(); ++j) {
        const ggml_tensor * t = nodes[j], * w = t->src[0];
        if (w->type == GGML_TYPE_Q8_0) {
            ggml_sycl_opt_for_reorder_dmmv(ctx, w, x, const_cast<ggml_tensor *>(t));
            const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(w->extra);
            if (extra == nullptr || !extra->optimized_feature.reorder) {
                return 0;
            }
        }
        matrix_job & job = jobs.job[j];
        job.data         = w->data;
        job.out          = static_cast<float *>(t->data);
        job.out_stride   = t->nb[1] / sizeof(float);
        job.n_rows       = w->ne[1];
        job.is_bf16      = w->type == GGML_TYPE_BF16;
        n_teams += job.n_shares();
    }
    scope_op_debug_print scope_dbg_print(__func__, first, /*num_src=*/2);
    const token_inputs inputs{ static_cast<const float *>(x->data), x->nb[1] / sizeof(float), (int) x->ne[1] };
    with_constant<MAX_TOKENS>(inputs.n_tokens, [&](auto tokens) {
        switch (inputs_of_thread(jobs.n_inputs, n_teams, 1)) {
            case  256: launch_mul_mats<tokens,  256>(*ctx.stream(), jobs, inputs); break;
            case  512: launch_mul_mats<tokens,  512>(*ctx.stream(), jobs, inputs); break;
            case 1024: launch_mul_mats<tokens, 1024>(*ctx.stream(), jobs, inputs); break;
            case 2048: launch_mul_mats<tokens, 2048>(*ctx.stream(), jobs, inputs); break;
        }
    });
    return n;
}

#else

int ggml_sycl_gather_mul_mats(const ggml_backend_sycl_context &, ggml_cgraph *, int) {
    return -1;
}

int ggml_sycl_try_fuse_mul_mats(ggml_backend_sycl_context &, const ggml_cgraph *, int) {
    return 0;
}

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context &, const ggml_tensor *) {
    return false;
}

bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context &, const ggml_tensor *) {
    return false;
}

#endif  // GGML_SYCL_MMVQ_HAS_XMX
