#include "ggml-impl.h"
#include "top-k-mask.hpp"

#include <cstdint>

static constexpr int sycl_top_k_mask_block_size = 256;

// Bit-exact check for !(score > -INFINITY) that cannot be broken by -ffinite-math-only.
static inline bool is_dead_score(const float s) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(s);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

template <typename T>
static inline void scatter_row_picks(
        const T * mask_row, const T const_mask_bits, const bool use_const_mask,
        const int32_t * top_k_row,
        const float * score, const int32_t * blocks, const int32_t * extra,
        T * dst_row,
        const int64_t n_kv, const int64_t i1, const int64_t i2, const int64_t i3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sk0,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const int64_t tid, const int64_t nthreads) {
    for (int64_t i = tid; i < n_top + n_extra; i += nthreads) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = use_const_mask ? const_mask_bits : mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i * sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && is_dead_score(score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3])) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = use_const_mask ? const_mask_bits : mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k * sb0 + p * sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = use_const_mask ? const_mask_bits : mask_row[c];
            }
        }
    }
}

template <typename T, T ninf_bits, uint32_t ninf_u32>
static void top_k_mask_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                            const bool use_const_mask, const T const_mask_bits) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv   = mask->ne[0];
    const int64_t n_rows = ggml_nrows(dst);
    if (n_rows == 0 || n_kv == 0) {
        return;
    }

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && dst->nb[2] % sizeof(T) == 0 && dst->nb[3] % sizeof(T) == 0);
    GGML_ASSERT(mask->nb[1] % sizeof(T) == 0 && mask->nb[2] % sizeof(T) == 0 && mask->nb[3] % sizeof(T) == 0);

    const bool vec = (n_kv * sizeof(T)) % sizeof(sycl::uint4) == 0 &&
        dst->nb[1] % sizeof(sycl::uint4) == 0 &&
        dst->nb[2] % sizeof(sycl::uint4) == 0 &&
        dst->nb[3] % sizeof(sycl::uint4) == 0 &&
        ((uintptr_t) dst->data) % sizeof(sycl::uint4) == 0;

    const int64_t ne1     = dst->ne[1];
    const int64_t ne2     = dst->ne[2];
    const int64_t m1      = mask->ne[1];
    const int64_t m2      = mask->ne[2];
    const int64_t m3      = mask->ne[3];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sm1 = mask->nb[1] / sizeof(T);
    const int64_t sm2 = mask->nb[2] / sizeof(T);
    const int64_t sm3 = mask->nb[3] / sizeof(T);
    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score ? score->nb[0] / sf : 0;
    const int64_t ss1 = score ? score->nb[1] / sf : 0;
    const int64_t ss2 = score ? score->nb[2] / sf : 0;
    const int64_t ss3 = score ? score->nb[3] / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra ? extra->nb[0] / si : 0;
    const int64_t se1 = extra ? extra->nb[1] / si : 0;
    const int64_t se2 = extra ? extra->nb[2] / si : 0;
    const int64_t se3 = extra ? extra->nb[3] / si : 0;

    const T       * mask_ptr   = (const T *) mask->data;
    const int32_t * top_k_ptr  = (const int32_t *) top_k->data;
    const float   * score_ptr  = score  ? (const float *)   score->data  : nullptr;
    const int32_t * blocks_ptr = blocks ? (const int32_t *) blocks->data : nullptr;
    const int32_t * extra_ptr  = extra  ? (const int32_t *) extra->data  : nullptr;
    T             * dst_ptr    = (T *) dst->data;

    queue_ptr stream = ctx.stream();
    constexpr int64_t nv = (int64_t) (sizeof(sycl::uint4) / sizeof(T));
    const sycl::uint4 fill4(ninf_u32, ninf_u32, ninf_u32, ninf_u32);

    // For decode / small batches over long KV caches, split the -inf fill across the whole GPU
    // so all execution units saturate memory bandwidth before scattering the sparse picks.
    if (n_rows < 32 && n_kv >= 4096) {
        const int64_t row_elems = vec ? (n_kv / nv) : n_kv;
        const int64_t total     = n_rows * row_elems;
        const int64_t n_blocks  = (total + sycl_top_k_mask_block_size - 1) / sycl_top_k_mask_block_size;

        stream->parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>((size_t) (n_blocks * sycl_top_k_mask_block_size)),
                sycl::range<1>(sycl_top_k_mask_block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t gid = item.get_global_id(0);
                if (gid >= total) {
                    return;
                }
                const int64_t ir  = gid / row_elems;
                const int64_t col = gid % row_elems;
                const int64_t i1  = ir % ne1;
                const int64_t i2  = (ir / ne1) % ne2;
                const int64_t i3  = ir / (ne1 * ne2);
                T * dst_row = dst_ptr + i1 * sd1 + i2 * sd2 + i3 * sd3;
                if (vec) {
                    ((sycl::uint4 *) dst_row)[col] = fill4;
                } else {
                    dst_row[col] = ninf_bits;
                }
            });

        if (n_top + n_extra > 0) {
            stream->parallel_for(
                sycl::nd_range<1>(
                    sycl::range<1>((size_t) (n_rows * sycl_top_k_mask_block_size)),
                    sycl::range<1>(sycl_top_k_mask_block_size)),
                [=](sycl::nd_item<1> item) {
                    const int64_t ir  = item.get_group(0);
                    const int64_t tid = item.get_local_id(0);
                    const int64_t i1  = ir % ne1;
                    const int64_t i2  = (ir / ne1) % ne2;
                    const int64_t i3  = ir / (ne1 * ne2);

                    const T       * mask_row  = mask_ptr  + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
                    T             * dst_row   = dst_ptr   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                    const int32_t * top_k_row = top_k_ptr + i1 * sk1 + i2 * sk2 + i3 * sk3;

                    scatter_row_picks<T>(
                        mask_row, const_mask_bits, use_const_mask, top_k_row, score_ptr, blocks_ptr, extra_ptr, dst_row,
                        n_kv, i1, i2, i3, n_top, n_pick, n_blk, n_extra,
                        sk0, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3,
                        tid, sycl_top_k_mask_block_size);
                });
        }
        return;
    }

    // Single fused kernel: one work-group per row fills -inf then scatters selected cells.
    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>((size_t) (n_rows * sycl_top_k_mask_block_size)),
            sycl::range<1>(sycl_top_k_mask_block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir  = item.get_group(0);
            const int64_t tid = item.get_local_id(0);
            const int64_t i1  = ir % ne1;
            const int64_t i2  = (ir / ne1) % ne2;
            const int64_t i3  = ir / (ne1 * ne2);

            const T       * mask_row  = mask_ptr  + (i1 % m1) * sm1 + (i2 % m2) * sm2 + (i3 % m3) * sm3;
            T             * dst_row   = dst_ptr   + i1 * sd1 + i2 * sd2 + i3 * sd3;
            const int32_t * top_k_row = top_k_ptr + i1 * sk1 + i2 * sk2 + i3 * sk3;

            if (vec) {
                for (int64_t i = tid; i < n_kv / nv; i += sycl_top_k_mask_block_size) {
                    ((sycl::uint4 *) dst_row)[i] = fill4;
                }
            } else {
                for (int64_t i = tid; i < n_kv; i += sycl_top_k_mask_block_size) {
                    dst_row[i] = ninf_bits;
                }
            }

            sycl::group_barrier(item.get_group());

            scatter_row_picks<T>(
                mask_row, const_mask_bits, use_const_mask, top_k_row, score_ptr, blocks_ptr, extra_ptr, dst_row,
                n_kv, i1, i2, i3, n_top, n_pick, n_blk, n_extra,
                sk0, ss0, ss1, ss2, ss3, sb0, sb1, se0, se1, se2, se3,
                tid, sycl_top_k_mask_block_size);
        });
}

void ggml_sycl_op_top_k_mask(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                             bool use_const_mask, float const_mask_val) {
    switch (dst->type) {
        case GGML_TYPE_F16: {
            const sycl::half hv = sycl::vec<float, 1>(const_mask_val).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
            top_k_mask_sycl<uint16_t, uint16_t(0xFC00u), 0xFC00FC00u>(ctx, dst, use_const_mask, sycl::bit_cast<uint16_t>(hv));
            break;
        }
        case GGML_TYPE_F32:
            top_k_mask_sycl<uint32_t, 0xFF800000u, 0xFF800000u>(ctx, dst, use_const_mask, sycl::bit_cast<uint32_t>(const_mask_val));
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

bool ggml_sycl_internal_top_k_rows_supported(const ggml_tensor * op) {
    if (op->src[0] == nullptr || op->src[0]->type != GGML_TYPE_I32) {
        return false;
    }
    if (op->type != GGML_TYPE_I32 && op->type != GGML_TYPE_F16 && op->type != GGML_TYPE_F32) {
        return false;
    }
    const int n_group = ggml_get_op_params_i32(op, GGML_INTERNAL_OP_PARAMS + 1);
    return n_group >= 1 && n_group <= 32;
}

template <typename T>
static inline T top_k_rows_mask_val(bool keep) {
    if constexpr (std::is_same_v<T, sycl::half>) {
        return keep ? sycl::half(0.0f) : sycl::bit_cast<sycl::half>(uint16_t(0xFC00u));
    } else {
        return keep ? 0.0f : sycl::bit_cast<float>(uint32_t(0xFF800000u));
    }
}

template <typename T>
static void top_k_rows_grouped_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res    = dst->ne[0];
    const int64_t ne1      = top_k->ne[1];
    const int64_t ne2      = top_k->ne[2];
    const int64_t n_pick   = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_grp1   = (ne1 + n_group - 1) / n_group;
    const int64_t n_groups = n_grp1 * ne2 * top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    if (n_groups == 0 || n_res == 0) {
        return;
    }

    ggml_sycl_pool_alloc<uint32_t> rows_of_alloc(ctx.pool(), std::max<int64_t>(1, n_groups * n_pick));
    uint32_t * rows_of_all = rows_of_alloc.get();

    const int32_t * top_k_d  = (const int32_t *) top_k->data;
    const float   * score_d  = score  ? (const float   *) score->data  : nullptr;
    const int32_t * blocks_d = blocks ? (const int32_t *) blocks->data : nullptr;
    const int32_t * extra_d  = extra  ? (const int32_t *) extra->data  : nullptr;
    T             * dst_d    = (T *) dst->data;

    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra  ? extra->ne[0]  : 0;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    constexpr int WG = sycl_top_k_mask_block_size;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_groups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int64_t ig  = item.get_group(0);
                const int64_t g   = ig % n_grp1;
                const int64_t i2  = (ig / n_grp1) % ne2;
                const int64_t i3  = ig / (n_grp1 * ne2);
                const int     tid = (int) item.get_local_id(0);
                auto          grp = item.get_group();

                uint32_t * rows_of = rows_of_all + ig * n_pick;

                auto emit = [&](const int64_t e, int32_t c, const uint32_t rows) {
                    if (e >= n_res) {
                        return;
                    }
                    c = (c >= 0 && c < n_kv) ? c : -1;
                    if constexpr (std::is_same_v<T, int32_t>) {
                        dst_d[g * sd1 + i2 * sd2 + i3 * sd3 + e] = c;
                    } else {
                        for (int j = 0; j < n_group; ++j) {
                            dst_d[(g * n_group + j) * sd1 + i2 * sd2 + i3 * sd3 + e] =
                                top_k_rows_mask_val<T>(c >= 0 && ((rows >> j) & 1u) != 0);
                        }
                    }
                };

                for (int64_t p = tid; p < n_pick; p += WG) {
                    rows_of[p] = 0;
                }
                sycl::group_barrier(grp);

                for (int64_t k = tid; k < (int64_t) n_group * n_top; k += WG) {
                    const int     j  = (int) (k / n_top);
                    const int64_t i1 = g * n_group + j;
                    if (i1 >= ne1) {
                        break;
                    }
                    const int32_t p = top_k_d[(k % n_top) * sk0 + i1 * sk1 + i2 * sk2 + i3 * sk3];
                    if (p < 0 || p >= n_pick) {
                        continue;
                    }
                    if (score_d && is_dead_score(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3])) {
                        continue;
                    }
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::global_space>(rows_of[p])
                        .fetch_or(1u << j);
                }
                sycl::group_barrier(grp);

                int64_t n_listed = 0;
                for (int64_t p0 = 0; p0 < n_pick; p0 += WG) {
                    const int64_t  p    = p0 + tid;
                    const uint32_t rows = p < n_pick ? rows_of[p] : 0;
                    const int      flag = rows != 0 ? 1 : 0;

                    const int rank  = sycl::exclusive_scan_over_group(grp, flag, sycl::plus<int>());
                    const int total = sycl::group_broadcast(grp, rank + flag, (size_t) (WG - 1));

                    if (rows != 0) {
                        const int64_t e0 = (n_listed + rank) * n_blk;
                        for (int64_t i = 0; i < n_blk; ++i) {
                            emit(e0 + i, blocks_d ? blocks_d[i * sb0 + p * sb1] : (int32_t) p, rows);
                        }
                    }
                    n_listed += total;
                }

                const int64_t e_extra = n_listed * n_blk;
                for (int64_t k = tid; k < (int64_t) n_group * n_extra; k += WG) {
                    const int     j  = (int) (k / n_extra);
                    const int64_t i1 = g * n_group + j;
                    emit(e_extra + k,
                         i1 < ne1 ? extra_d[(k % n_extra) * se0 + i1 * se1 + i2 * se2 + i3 * se3] : -1,
                         1u << j);
                }
                for (int64_t e = e_extra + (int64_t) n_group * n_extra + tid; e < n_res; e += WG) {
                    emit(e, -1, 0);
                }
            });
    });
}

template <typename T>
static void top_k_rows_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_sycl<T>(ctx, dst);
        return;
    }

    const int32_t n_kv   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res  = dst->ne[0];
    const int64_t nrows  = ggml_nrows(dst);
    const int64_t ne1    = top_k->ne[1];
    const int64_t ne2    = top_k->ne[2];
    const int64_t n_top  = top_k->ne[0];
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int64_t n_blk  = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0]  : 0;

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    if (nrows == 0 || n_res == 0) {
        return;
    }

    const int32_t * top_k_d  = (const int32_t *) top_k->data;
    const float   * score_d  = score  ? (const float   *) score->data  : nullptr;
    const int32_t * blocks_d = blocks ? (const int32_t *) blocks->data : nullptr;
    const int32_t * extra_d  = extra  ? (const int32_t *) extra->data  : nullptr;
    T             * dst_d    = (T *) dst->data;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sd1 = dst->nb[1] / sizeof(T);
    const int64_t sd2 = dst->nb[2] / sizeof(T);
    const int64_t sd3 = dst->nb[3] / sizeof(T);

    const int64_t sk0 = top_k->nb[0] / si;
    const int64_t sk1 = top_k->nb[1] / si;
    const int64_t sk2 = top_k->nb[2] / si;
    const int64_t sk3 = top_k->nb[3] / si;

    const int64_t ss0 = score  ? score->nb[0]  / sf : 0;
    const int64_t ss1 = score  ? score->nb[1]  / sf : 0;
    const int64_t ss2 = score  ? score->nb[2]  / sf : 0;
    const int64_t ss3 = score  ? score->nb[3]  / sf : 0;

    const int64_t sb0 = blocks ? blocks->nb[0] / si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1] / si : 0;

    const int64_t se0 = extra  ? extra->nb[0]  / si : 0;
    const int64_t se1 = extra  ? extra->nb[1]  / si : 0;
    const int64_t se2 = extra  ? extra->nb[2]  / si : 0;
    const int64_t se3 = extra  ? extra->nb[3]  / si : 0;

    constexpr int WG = sycl_top_k_mask_block_size;
    const int64_t n_blocks_y = (n_res + WG - 1) / WG;
    const bool    use_slm    = n_top <= 2048;
    const size_t  slm_elems  = use_slm ? (size_t) std::max<int64_t>(1, n_top) : 1;

    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> picks(sycl::range<1>(slm_elems), cgh);
        sycl::local_accessor<int32_t, 1> ranks(sycl::range<1>(slm_elems), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) nrows, (size_t) n_blocks_y * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> item) {
                const int64_t ir  = item.get_group(0);
                const int64_t by  = item.get_group(1);
                const int     tid = (int) item.get_local_id(1);
                const int64_t i1  = ir % ne1;
                const int64_t i2  = (ir / ne1) % ne2;
                const int64_t i3  = ir / (ne1 * ne2);

                T             * dst_row   = dst_d   + i1 * sd1 + i2 * sd2 + i3 * sd3;
                const int32_t * top_k_row = top_k_d + i1 * sk1 + i2 * sk2 + i3 * sk3;

                if (use_slm) {
                    for (int64_t j = tid; j < n_top; j += WG) {
                        picks[j] = top_k_row[j * sk0];
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                    for (int64_t k = tid; k < n_top; k += WG) {
                        const int32_t p = picks[k];
                        int32_t r = 0;
                        for (int64_t j = 0; j < n_top; ++j) {
                            const int32_t pj = picks[j];
                            r += (pj < p || (pj == p && j < k)) ? 1 : 0;
                        }
                        ranks[k] = r;
                    }
                    item.barrier(sycl::access::fence_space::local_space);
                }

                const int64_t e = by * WG + tid;
                if (e < n_res) {
                    int32_t c = -1;
                    int64_t d = e;
                    if (e < n_top * n_blk) {
                        const int64_t k = e / n_blk;
                        const int32_t p = use_slm ? picks[k] : top_k_row[k * sk0];
                        int64_t r = 0;
                        if (use_slm) {
                            r = ranks[k];
                        } else {
                            for (int64_t j = 0; j < n_top; ++j) {
                                const int32_t pj = top_k_row[j * sk0];
                                r += (pj < p || (pj == p && j < k)) ? 1 : 0;
                            }
                        }
                        d = r * n_blk + (e % n_blk);
                        bool live = (p >= 0 && p < n_pick);
                        if (live && score_d) {
                            live = !is_dead_score(score_d[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3]);
                        }
                        if (live) {
                            c = blocks_d ? blocks_d[(e % n_blk) * sb0 + p * sb1] : p;
                        }
                    } else if (e < n_top * n_blk + n_extra) {
                        c = extra_d[(e - n_top * n_blk) * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                    }
                    if (c < 0 || c >= n_kv) {
                        c = -1;
                    }

                    if constexpr (std::is_same_v<T, int32_t>) {
                        dst_row[d] = c;
                    } else {
                        dst_row[d] = top_k_rows_mask_val<T>(c >= 0);
                    }
                }
            });
    });
}

void ggml_sycl_op_top_k_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_sycl<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_sycl<sycl::half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_sycl<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
