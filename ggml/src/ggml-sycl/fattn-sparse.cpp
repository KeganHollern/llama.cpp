#include "fattn.hpp"
#include "fattn-dpas.hpp"
#include "fattn-sparse.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// Bit-exact check for !(score > -INFINITY) immune to -ffinite-math-only.
static inline bool qsa_is_dead_score(const float s) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(s);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

// Subgroup-aggregated mask compaction: 1 global atomic per 16-lane subgroup instead of 1 per lane.
// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g,
                                   const int64_t n_rows_m,
                                   const size_t mask_s1) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
            const int64_t i = (int64_t) item.get_global_id(0);
            int32_t keep = 0;
            if (i < n_kv) {
                for (int64_t r = 0; r < n_rows_m; ++r) {
                    if (sycl::isfinite((float) mask[(size_t) r * mask_s1 + (size_t) i])) {
                        keep = 1;
                        break;
                    }
                }
            }

            auto sg = item.get_sub_group();
            const int32_t sg_off = sycl::exclusive_scan_over_group(sg, keep, sycl::plus<int32_t>());
            const int32_t sg_tot = sycl::reduce_over_group(sg, keep, sycl::plus<int32_t>());
            int32_t base = 0;
            if (sg_tot > 0 && sg.get_local_id()[0] == 0) {
                sycl::atomic_ref<int32_t,
                                 sycl::memory_order::relaxed,
                                 sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> ctr(*count);
                base = ctr.fetch_add(sg_tot);
            }
            base = sycl::group_broadcast(sg, base, 0);

            if (keep) {
                const int32_t pos = base + sg_off;
                if (pos < (int32_t) n_kv_g) {
                    indices[pos] = (int32_t) i;
                }
            }
        });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows_m,
                                  const int64_t n_rows_q,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows_m, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (r < n_rows_q && slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_common_checks(const ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask || dst->src[5] != nullptr || ggml_flash_attn_ext_has_bias(dst)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (Q->ne[1] < 1 || Q->ne[1] > 8) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1] ||
        mask->nb[0] != sizeof(sycl::half) || (mask->nb[1] % sizeof(sycl::half)) != 0) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    return true;
}

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (!sparse_fa_enabled() || !sparse_fa_common_checks(dst)) {
        return false;
    }

    ggml_tensor * Q    = dst->src[0];
    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];
    const int64_t n_rows_q = std::min<int64_t>(Q->ne[1], mask->ne[1]);
    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    const int64_t n_kv_g   = std::min<int64_t>(
        n_kv,
        GGML_PAD(n_rows_q * ((int64_t) n_kv_max + sparse_fa_margin()), SPARSE_FA_PAD));

    // Path A: Zero-copy indirect DPAS (no K/V/mask copy, dynamic kv_cnt, activates down to n_kv >= 3072).
    static const int sparse_dpas_indirect = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_INDIRECT", 1);
    const bool dpas_kv_ok = (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 ||
                             (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16));
    if (sparse_dpas_indirect && dpas_kv_ok &&
        n_kv >= 3072 && n_kv >= SPARSE_FA_MIN_RATIO * ((int64_t) n_kv_max + sparse_fa_margin()) &&
        ggml_sycl_flash_attn_ext_dpas_supported(ctx.device, dst)) {
        dpct::queue_ptr stream = ctx.stream();
        ggml_sycl_pool_alloc<int32_t> idx_alloc(ctx.pool(), (size_t) n_kv_g);
        ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(), 1);
        int32_t * d_idx = idx_alloc.get();
        int32_t * d_cnt = cnt_alloc.get();

        // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
        stream->single_task([=]() { *d_cnt = 0; });

        sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                               d_idx, d_cnt, n_kv, n_kv_g, n_rows_q,
                               mask->nb[1] / sizeof(sycl::half));

        if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
            int32_t h_cnt = 0;
            SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
            fprintf(stderr, "[FA-SPARSE-INDIRECT] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                    (long long) n_kv, n_kv_max, (long long) n_kv_g, (int) h_cnt,
                    h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
        }

        ggml_sycl_fa_dpas_sparse_args sp;
        sp.kv_rows       = d_idx;
        sp.kv_cnt        = d_cnt;
        sp.kv_stride     = (int) n_kv_g;
        sp.ne11_cap      = (int) n_kv_g;
        sp.kv_per_chunk  = false;
        sp.mask_indirect = true;
        sp.force_nq1     = false;
        sp.ignore_mask   = false;
        if (ggml_sycl_flash_attn_ext_dpas_sparse(ctx, dst, sp)) {
            return true;
        }
    }

    // Path B: Gather-copy fallback for non-DPAS KV types.
    const int64_t n_kv_gather = GGML_PAD(n_rows_q * ((int64_t) n_kv_max + sparse_fa_margin()), SPARSE_FA_PAD);
    if (n_kv_gather * SPARSE_FA_MIN_RATIO > n_kv) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_gather);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_gather * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_gather * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_gather);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    stream->single_task([=]() { *d_cnt = 0; });

    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                           d_idx, d_cnt, n_kv, n_kv_gather, n_rows_q,
                           mask->nb[1] / sizeof(sycl::half));

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                          k_row, K->nb[1], K->nb[2], n_kv_gather, n_head_k);

    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                          v_row, V->nb[1], V->nb[2], n_kv_gather, n_head_k);

    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                          d_idx, d_cnt, n_kv_gather, n_rows_m, n_rows_q,
                          mask->nb[1] / sizeof(sycl::half));

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[FA-SPARSE] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                (long long) n_kv, n_kv_max, (long long) n_kv_gather, (int) h_cnt,
                h_cnt > (int32_t) n_kv_gather ? "  OVERFLOW" : "");
    }

    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_gather;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_gather * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_gather * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_gather;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_gather * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_gather * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_gather;
    M_g.nb[1]     = (size_t) n_kv_gather * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    return true;
}

// ---------------------------------------------------------------------------
// Direct QSA bypass: TOP_K_MASK(const 0.0f) -> [optional RESHAPE] -> FLASH_ATTN_EXT
// Builds per-query exact disjoint KV row lists in 1 WG per query (zero global atomics)
// and dispatches DPAS directly with force_nq1=true, kv_per_chunk=true, ignore_mask=true.
// ---------------------------------------------------------------------------

static void qsa_build_kv_rows(sycl::queue * stream,
                              const int32_t * __restrict__ top_k,
                              const float * __restrict__ score,
                              const int32_t * __restrict__ blocks,
                              const int32_t * __restrict__ extra,
                              const sycl::half * __restrict__ mask_f16,
                              int32_t * __restrict__ out_rows,
                              int32_t * __restrict__ out_cnt,
                              const int64_t n_rows,
                              const int64_t n_valid_rows,
                              const int64_t n_kv,
                              const int64_t ne1,
                              const int64_t ne2,
                              const int64_t mask_ne2,
                              const int64_t mask_ne3,
                              const int64_t n_top,
                              const int64_t n_pick,
                              const int64_t n_blk,
                              const int64_t n_extra,
                              const int32_t out_stride,
                              const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
                              const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
                              const int64_t sb0, const int64_t sb1,
                              const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
                              const int64_t sm1, const int64_t sm2, const int64_t sm3) {
    constexpr int32_t WG = 256;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int32_t, 1> wg_cnt(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_rows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int64_t ir  = (int64_t) item.get_group(0);
                const int32_t tid = (int32_t) item.get_local_id(0);
                if (ir >= n_valid_rows) {
                    if (tid == 0) {
                        out_cnt[ir] = 0;
                    }
                    return;
                }
                if (tid == 0) {
                    wg_cnt[0] = 0;
                }
                sycl::group_barrier(item.get_group());

                const int64_t i1 = ir % ne1;
                const int64_t i2 = (ir / ne1) % ne2;
                const int64_t i3 = ir / (ne1 * ne2);

                const int32_t * top_k_row = top_k + i1 * sk1 + i2 * sk2 + i3 * sk3;
                int32_t *       dst_row   = out_rows + ir * (int64_t) out_stride;

                auto sg = item.get_sub_group();
                sycl::atomic_ref<int32_t,
                                 sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> slm_ctr(wg_cnt[0]);

                for (int64_t base = 0; base < n_top; base += WG) {
                    const int64_t i = base + tid;
                    int32_t vals[8];
                    int32_t my_n = 0;

                    if (i < n_top) {
                        const int32_t p = top_k_row[i * sk0];
                        if (p >= 0 && p < n_pick &&
                            (!score || !qsa_is_dead_score(score[p * ss0 + i1 * ss1 + i2 * ss2 + i3 * ss3])) &&
                            (!mask_f16 || !qsa_is_dead_score(static_cast<float>(
                                mask_f16[p + i1 * sm1 + (i2 % mask_ne2) * sm2 + (i3 % mask_ne3) * sm3])))) {
                            if (!blocks) {
                                for (int64_t k = 0; k < n_blk; ++k) {
                                    const int32_t c = (int32_t) (p * n_blk + k);
                                    if (c >= 0 && c < n_kv) {
                                        vals[my_n++] = c;
                                    }
                                }
                            } else {
                                for (int64_t k = 0; k < n_blk; ++k) {
                                    const int32_t c = blocks[k * sb0 + p * sb1];
                                    if (c >= 0 && c < n_kv) {
                                        vals[my_n++] = c;
                                    }
                                }
                            }
                        }
                    }

                    const int32_t sg_off = sycl::exclusive_scan_over_group(sg, my_n, sycl::plus<int32_t>());
                    const int32_t sg_tot = sycl::reduce_over_group(sg, my_n, sycl::plus<int32_t>());
                    int32_t wg_off = 0;
                    if (sg_tot > 0 && sg.get_local_id()[0] == 0) {
                        wg_off = slm_ctr.fetch_add(sg_tot);
                    }
                    wg_off = sycl::group_broadcast(sg, wg_off, 0);

                    for (int32_t k = 0; k < my_n; ++k) {
                        const int32_t pos = wg_off + sg_off + k;
                        if (pos < out_stride) {
                            dst_row[pos] = vals[k];
                        }
                    }
                }

                sycl::group_barrier(item.get_group());

                if (tid == 0) {
                    int32_t pos = wg_cnt[0];
                    if (pos > out_stride) {
                        pos = out_stride;
                    }
                    if (extra && n_extra > 0) {
                        int32_t seen[32];
                        int32_t n_seen = 0;
                        for (int64_t e = 0; e < n_extra; ++e) {
                            const int32_t c = extra[e * se0 + i1 * se1 + i2 * se2 + i3 * se3];
                            if (c < 0 || c >= n_kv) {
                                continue;
                            }
                            bool dup = false;
                            for (int32_t s = 0; s < n_seen; ++s) {
                                if (seen[s] == c) {
                                    dup = true;
                                    break;
                                }
                            }
                            if (!dup && pos < out_stride) {
                                dst_row[pos++] = c;
                                if (n_seen < 32) {
                                    seen[n_seen++] = c;
                                }
                            }
                        }
                    }
                    out_cnt[ir] = pos;
                }
            });
    });
}

bool ggml_sycl_flash_attn_ext_qsa_direct_supported(int device, const ggml_tensor * fa, const ggml_tensor * tkm) {
    if (!fa || !tkm || fa->op != GGML_OP_FLASH_ATTN_EXT || tkm->op != GGML_OP_TOP_K_MASK) {
        return false;
    }
    const ggml_tensor * Q = fa->src[0];
    const ggml_tensor * K = fa->src[1];
    const ggml_tensor * V = fa->src[2];
    if (!Q || !K || !V || fa->src[5] != nullptr || ggml_flash_attn_ext_has_bias(fa)) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) fa->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // Must be Q8_0 / Q4_0 / F16 KV handled by fattn-dpas
    const bool dpas_kv = (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 ||
                          (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16));
    if (!dpas_kv || !ggml_sycl_flash_attn_ext_dpas_supported(device, fa)) {
        return false;
    }

    // Check TOP_K_MASK inputs: mask is either const 0.0f FILL (QSA) or causal F16 mask (DSA, e.g. NemoChonk).
    const ggml_tensor * mask   = tkm->src[0];
    const ggml_tensor * top_k  = tkm->src[1];
    const ggml_tensor * score  = tkm->src[2];
    const ggml_tensor * blocks = tkm->src[3];
    const ggml_tensor * extra  = tkm->src[4];
    if (!mask || !top_k) {
        return false;
    }
    const bool mask_const_zero = (mask->op == GGML_OP_FILL && ggml_get_op_params_f32(mask, 0) == 0.0f);
    const bool mask_f16        = (!mask_const_zero && mask->type == GGML_TYPE_F16 &&
                                  score == nullptr && blocks == nullptr && extra == nullptr &&
                                  mask->ne[1] == Q->ne[1] && mask->ne[2] == 1 &&
                                  (mask->ne[3] == 1 || mask->ne[3] == Q->ne[3]) &&
                                  mask->nb[0] == sizeof(sycl::half) &&
                                  (mask->nb[1] % sizeof(sycl::half)) == 0 &&
                                  (mask->nb[3] % sizeof(sycl::half)) == 0);
    if (!mask_const_zero && !mask_f16) {
        return false;
    }

    const int64_t n_kv   = K->ne[1];
    const int64_t n_rows = ggml_nrows(tkm);
    if (tkm->ne[0] != n_kv || mask->ne[0] != n_kv || n_rows != Q->ne[1] * Q->ne[3]) {
        return false;
    }

    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_extra = extra ? extra->ne[0] : 0;

    // vals[8] and seen[32] limit (tail/tree extras are disjoint from pooled blocks).
    if (n_blk < 1 || n_blk > 8 || n_extra < 0 || n_extra > 24) {
        return false;
    }

    if (top_k->type != GGML_TYPE_I32 || (top_k->nb[0] % sizeof(int32_t)) != 0 ||
        (top_k->nb[1] % sizeof(int32_t)) != 0 || (top_k->nb[2] % sizeof(int32_t)) != 0 || (top_k->nb[3] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || (score->nb[0] % sizeof(float)) != 0 ||
        (score->nb[1] % sizeof(float)) != 0 || (score->nb[2] % sizeof(float)) != 0 || (score->nb[3] % sizeof(float)) != 0)) {
        return false;
    }
    if (blocks && (blocks->type != GGML_TYPE_I32 || (blocks->nb[0] % sizeof(int32_t)) != 0 || (blocks->nb[1] % sizeof(int32_t)) != 0)) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || (extra->nb[0] % sizeof(int32_t)) != 0 ||
        (extra->nb[1] % sizeof(int32_t)) != 0 || (extra->nb[2] % sizeof(int32_t)) != 0 || (extra->nb[3] % sizeof(int32_t)) != 0)) {
        return false;
    }

    const int64_t n_sel = n_top * n_blk + n_extra;
    const int64_t cap   = std::min<int64_t>(n_sel, n_kv);
    if (cap <= 0 || n_rows * cap > (16LL << 20)) {
        return false;
    }

    static const int min_kv = ggml_sycl_get_env("GGML_SYCL_QSA_DIRECT_MIN_KV", 3072);
    const int64_t eff_min_kv = mask_const_zero ? (int64_t) min_kv : std::min<int64_t>((int64_t) min_kv, cap + 1);
    if (n_kv < eff_min_kv) {
        return false;
    }

    return true;
}

static void qsa_build_kv_rows_grouped(sycl::queue * stream,
                                      const int32_t * __restrict__ top_k,
                                      const float * __restrict__ score,
                                      const int32_t * __restrict__ blocks,
                                      const int32_t * __restrict__ extra,
                                      const sycl::half * __restrict__ mask_f16,
                                      int32_t * __restrict__ out_rows,
                                      uint8_t * __restrict__ out_qmask,
                                      int32_t * __restrict__ out_cnt,
                                      int64_t q_ne1, int64_t q_ne3, int64_t nq, int64_t nqc,
                                      int64_t nt, int64_t n_kv, int64_t mask_ne3,
                                      int64_t n_top, int64_t n_pick, int64_t n_blk, int64_t n_extra,
                                      int32_t out_stride,
                                      int64_t sk0, int64_t sk1, int64_t sk3,
                                      int64_t ss0, int64_t ss1, int64_t ss3,
                                      int64_t sb0, int64_t sb1,
                                      int64_t se0, int64_t se1,
                                      int64_t sm1, int64_t sm3);

bool ggml_sycl_flash_attn_ext_qsa_direct(ggml_backend_sycl_context & ctx, ggml_tensor * fa, const ggml_tensor * tkm) {
    if (!ggml_sycl_flash_attn_ext_qsa_direct_supported(ctx.device, fa, tkm)) {
        return false;
    }

    const ggml_tensor * Q      = fa->src[0];
    const ggml_tensor * K      = fa->src[1];
    const ggml_tensor * mask   = tkm->src[0];
    const ggml_tensor * top_k  = tkm->src[1];
    const ggml_tensor * score  = tkm->src[2];
    const ggml_tensor * blocks = tkm->src[3];
    const ggml_tensor * extra  = tkm->src[4];

    const bool mask_const_zero = (mask->op == GGML_OP_FILL && ggml_get_op_params_f32(mask, 0) == 0.0f);
    const sycl::half * mask_f16 = mask_const_zero ? nullptr : (const sycl::half *) mask->data;
    const size_t sh = sizeof(sycl::half);
    const int64_t mask_ne2 = mask_f16 ? std::max<int64_t>(1, mask->ne[2]) : 1;
    const int64_t mask_ne3 = mask_f16 ? std::max<int64_t>(1, mask->ne[3]) : 1;
    const int64_t sm1 = mask_f16 ? (int64_t) (mask->nb[1] / sh) : 0;
    const int64_t sm2 = mask_f16 ? (int64_t) (mask->nb[2] / sh) : 0;
    const int64_t sm3 = mask_f16 ? (int64_t) (mask->nb[3] / sh) : 0;

    const int64_t n_kv    = K->ne[1];
    const int64_t n_rows  = ggml_nrows(tkm);
    const int64_t ne1     = tkm->ne[1];
    const int64_t ne2     = tkm->ne[2];
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick  = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    const int64_t n_sel   = n_top * n_blk + n_extra;
    const int32_t cap     = (int32_t) std::min<int64_t>(n_sel, n_kv);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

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

    dpct::queue_ptr stream = ctx.stream();

    // Group NQ (2 or 4) adjacent queries into one union KV row list + bitmask for multi-token batches (pp4 / prefill).
    static const int pair_nq_env = ggml_sycl_get_env("GGML_SYCL_QSA_PAIR_NQ", 2);
    const int64_t    G           = Q->ne[2] / K->ne[2];
    const int64_t    q_ne1       = Q->ne[1];
    const int64_t    q_ne3       = Q->ne[3];
    int64_t          nq_grp      = 1;
    if (mask_f16 != nullptr && pair_nq_env >= 2 && q_ne1 >= 2 &&
        n_pick > 0 && n_pick <= 65536 && n_extra <= 24) {
        if (pair_nq_env >= 4 && q_ne1 >= 4 && 4 * G <= 32) {
            nq_grp = 4;
        } else if (2 * G <= 16) {
            nq_grp = 2;
        }
    }

    if (nq_grp > 1) {
        const int64_t nqc     = (q_ne1 + nq_grp - 1) / nq_grp;
        const int64_t n_lists = q_ne3 * nqc;
        const int32_t cap_grp = (int32_t) std::min<int64_t>(nq_grp * n_sel, n_kv);
        if (n_lists * (int64_t) cap_grp <= (16LL << 20)) {
            ggml_sycl_pool_alloc<int32_t> rows_alloc(ctx.pool(), (size_t) n_lists * (size_t) cap_grp);
            ggml_sycl_pool_alloc<uint8_t> mask_alloc(ctx.pool(), (size_t) n_lists * (size_t) cap_grp);
            ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(),  (size_t) n_lists);

            int32_t * d_rows  = rows_alloc.get();
            uint8_t * d_qmask = mask_alloc.get();
            int32_t * d_cnt   = cnt_alloc.get();

            qsa_build_kv_rows_grouped(stream,
                                      (const int32_t *) top_k->data,
                                      score ? (const float *) score->data : nullptr,
                                      blocks ? (const int32_t *) blocks->data : nullptr,
                                      extra ? (const int32_t *) extra->data : nullptr,
                                      mask_f16,
                                      d_rows, d_qmask, d_cnt,
                                      q_ne1, q_ne3, nq_grp, nqc,
                                      n_rows, n_kv, mask_ne3, n_top, n_pick, n_blk, n_extra, cap_grp,
                                      sk0, sk1, sk3, ss0, ss1, ss3, sb0, sb1, se0, se1, sm1, sm3);

            if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
                int32_t h_cnt0 = 0;
                SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt0, d_cnt, sizeof(int32_t))));
                SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
                fprintf(stderr, "[QSA-DIRECT-GRP] n_kv=%lld q_ne1=%lld nq=%lld cap_grp=%d cnt[0]=%d\n",
                        (long long) n_kv, (long long) q_ne1, (long long) nq_grp, (int) cap_grp, (int) h_cnt0);
            }

            ggml_sycl_fa_dpas_sparse_args sp;
            sp.kv_rows       = d_rows;
            sp.kv_cnt        = d_cnt;
            sp.kv_qmask      = d_qmask;
            sp.mask_override = mask;
            sp.kv_stride     = cap_grp;
            sp.ne11_cap      = cap_grp;
            sp.force_nq      = (int) nq_grp;
            sp.kv_per_chunk  = true;
            sp.mask_indirect = true;
            sp.force_nq1     = false;
            sp.ignore_mask   = false;

            return ggml_sycl_flash_attn_ext_dpas_sparse(ctx, fa, sp);
        }
    }

    ggml_sycl_pool_alloc<int32_t> rows_alloc(ctx.pool(), (size_t) n_rows * (size_t) cap);
    ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(), (size_t) n_rows);

    int32_t * d_rows = rows_alloc.get();
    int32_t * d_cnt  = cnt_alloc.get();

    qsa_build_kv_rows(stream,
                      (const int32_t *) top_k->data,
                      score ? (const float *) score->data : nullptr,
                      blocks ? (const int32_t *) blocks->data : nullptr,
                      extra ? (const int32_t *) extra->data : nullptr,
                      mask_f16,
                      d_rows, d_cnt,
                      n_rows, n_rows, n_kv, ne1, ne2, mask_ne2, mask_ne3, n_top, n_pick, n_blk, n_extra, cap,
                      sk0, sk1, sk2, sk3,
                      ss0, ss1, ss2, ss3,
                      sb0, sb1,
                      se0, se1, se2, se3,
                      sm1, sm2, sm3);

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt0 = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt0, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[QSA-DIRECT] n_kv=%lld n_rows=%lld cap=%d cnt[0]=%d mask_f16=%d\n",
                (long long) n_kv, (long long) n_rows, (int) cap, (int) h_cnt0, mask_f16 ? 1 : 0);
    }

    ggml_sycl_fa_dpas_sparse_args sp;
    sp.kv_rows       = d_rows;
    sp.kv_cnt        = d_cnt;
    sp.mask_override = mask_const_zero ? nullptr : mask;
    sp.kv_stride     = cap;
    sp.ne11_cap      = cap;
    sp.kv_per_chunk  = true;
    sp.mask_indirect = !mask_const_zero;
    sp.force_nq1     = true;
    sp.ignore_mask   = mask_const_zero;

    return ggml_sycl_flash_attn_ext_dpas_sparse(ctx, fa, sp);
}


// Groups NQ (2 or 4) adjacent queries within each Q->ne[3] slice into a single union KV row list
// plus per-row NQ-bit active mask, using an O(n_top) 4-bit-per-pool SLM bitset.
// Halves/quarters K/V gathers, SLM staging, and dequantization while filling 16/32-row Xe2 DPAS tiles.
static void qsa_build_kv_rows_grouped(sycl::queue * stream,
                                      const int32_t * __restrict__ top_k,
                                      const float * __restrict__ score,
                                      const int32_t * __restrict__ blocks,
                                      const int32_t * __restrict__ extra,
                                      const sycl::half * __restrict__ mask_f16,
                                      int32_t * __restrict__ out_rows,
                                      uint8_t * __restrict__ out_qmask,
                                      int32_t * __restrict__ out_cnt,
                                      int64_t q_ne1, int64_t q_ne3, int64_t nq, int64_t nqc,
                                      int64_t nt, int64_t n_kv, int64_t mask_ne3,
                                      int64_t n_top, int64_t n_pick, int64_t n_blk, int64_t n_extra,
                                      int32_t out_stride,
                                      int64_t sk0, int64_t sk1, int64_t sk3,
                                      int64_t ss0, int64_t ss1, int64_t ss3,
                                      int64_t sb0, int64_t sb1,
                                      int64_t se0, int64_t se1,
                                      int64_t sm1, int64_t sm3) {
    constexpr int32_t WG = 256;
    const int64_t n_lists   = q_ne3 * nqc;
    const size_t  slm_words = (size_t) ((n_pick + 7) / 8);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<uint32_t, 1> slm_bits(sycl::range<1>(slm_words), cgh);
        sycl::local_accessor<int32_t, 1>  wg_cnt(sycl::range<1>(1), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_lists * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const int64_t list_idx = (int64_t) item.get_group(0);
                const int32_t tid      = (int32_t) item.get_local_id(0);
                const int64_t seq      = list_idx / nqc;
                const int64_t chunk    = list_idx % nqc;
                const int64_t c0       = chunk * nq;

                for (size_t w = (size_t) tid; w < slm_words; w += (size_t) WG) {
                    slm_bits[w] = 0u;
                }
                if (tid == 0) {
                    wg_cnt[0] = 0;
                }
                sycl::group_barrier(item.get_group());

                // Phase 1: OR each query's live top-k pool bit into the 4-bit SLM bitset
                for (int64_t qa = 0; qa < nq; ++qa) {
                    const int64_t c_q = c0 + qa;
                    const int64_t ir  = seq * q_ne1 + c_q;
                    if (c_q >= q_ne1 || ir >= nt) {
                        continue;
                    }
                    const int32_t * top_k_row = top_k + c_q * sk1 + seq * sk3;
                    const uint32_t  qbit      = 1u << (uint32_t) qa;
                    for (int64_t base = 0; base < n_top; base += WG) {
                        const int64_t i = base + tid;
                        if (i < n_top) {
                            const int32_t p = top_k_row[i * sk0];
                            if (p >= 0 && p < n_pick &&
                                (!score || !qsa_is_dead_score(score[p * ss0 + c_q * ss1 + seq * ss3])) &&
                                (!mask_f16 || !qsa_is_dead_score(static_cast<float>(
                                    mask_f16[p + c_q * sm1 + (seq % mask_ne3) * sm3])))) {
                                sycl::atomic_ref<uint32_t,
                                                 sycl::memory_order::relaxed,
                                                 sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space> b_ref(slm_bits[(size_t) (p >> 3)]);
                                b_ref.fetch_or(qbit << ((uint32_t) (p & 7) * 4u));
                            }
                        }
                    }
                }
                sycl::group_barrier(item.get_group());

                int32_t * dst_row   = out_rows  + list_idx * (int64_t) out_stride;
                uint8_t * dst_qmask = out_qmask + list_idx * (int64_t) out_stride;
                auto      sg        = item.get_sub_group();
                sycl::atomic_ref<int32_t,
                                 sycl::memory_order::relaxed,
                                 sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space> slm_ctr(wg_cnt[0]);

                // Phase 2: Emit each union pool exactly once (owned by its lowest active query qa)
                for (int64_t qa = 0; qa < nq; ++qa) {
                    const int64_t c_q = c0 + qa;
                    const int64_t ir  = seq * q_ne1 + c_q;
                    if (c_q >= q_ne1 || ir >= nt) {
                        continue;
                    }
                    const int32_t * top_k_row  = top_k + c_q * sk1 + seq * sk3;
                    const uint32_t  lower_mask = (1u << (uint32_t) qa) - 1u;

                    for (int64_t base = 0; base < n_top; base += WG) {
                        const int64_t i = base + tid;
                        int32_t vals[8];
                        uint8_t my_mask = 0u;
                        int32_t my_n    = 0;

                        if (i < n_top) {
                            const int32_t p = top_k_row[i * sk0];
                            if (p >= 0 && p < n_pick &&
                                (!score || !qsa_is_dead_score(score[p * ss0 + c_q * ss1 + seq * ss3])) &&
                                (!mask_f16 || !qsa_is_dead_score(static_cast<float>(
                                    mask_f16[p + c_q * sm1 + (seq % mask_ne3) * sm3])))) {
                                const uint32_t pm = (slm_bits[(size_t) (p >> 3)] >> ((uint32_t) (p & 7) * 4u)) & 0xFu;
                                if ((pm & lower_mask) == 0u) {
                                    my_mask = (uint8_t) pm;
                                    if (!blocks) {
                                        for (int64_t k = 0; k < n_blk; ++k) {
                                            const int32_t c = (int32_t) (p * n_blk + k);
                                            if (c >= 0 && c < n_kv) {
                                                vals[my_n++] = c;
                                            }
                                        }
                                    } else {
                                        for (int64_t k = 0; k < n_blk; ++k) {
                                            const int32_t c = blocks[k * sb0 + p * sb1];
                                            if (c >= 0 && c < n_kv) {
                                                vals[my_n++] = c;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        const int32_t sg_off = sycl::exclusive_scan_over_group(sg, my_n, sycl::plus<int32_t>());
                        const int32_t sg_tot = sycl::reduce_over_group(sg, my_n, sycl::plus<int32_t>());
                        int32_t wg_off = 0;
                        if (sg_tot > 0 && sg.get_local_id()[0] == 0) {
                            wg_off = slm_ctr.fetch_add(sg_tot);
                        }
                        wg_off = sycl::group_broadcast(sg, wg_off, 0);

                        for (int32_t k = 0; k < my_n; ++k) {
                            const int32_t pos = wg_off + sg_off + k;
                            if (pos < out_stride) {
                                dst_row[pos]   = vals[k];
                                dst_qmask[pos] = my_mask;
                            }
                        }
                    }
                }

                sycl::group_barrier(item.get_group());

                // Phase 3: Deduplicate and append per-query tail/extra rows
                if (tid == 0) {
                    int32_t pos = wg_cnt[0];
                    if (pos > out_stride) {
                        pos = out_stride;
                    }
                    if (extra && n_extra > 0) {
                        int32_t seen_c[64];
                        uint8_t seen_m[64];
                        int32_t n_seen = 0;
                        for (int64_t qa = 0; qa < nq; ++qa) {
                            const int64_t c_q = c0 + qa;
                            const int64_t ir  = seq * q_ne1 + c_q;
                            if (c_q >= q_ne1 || ir >= nt) {
                                continue;
                            }
                            const uint8_t qbit = (uint8_t) (1u << (uint32_t) qa);
                            for (int64_t e = 0; e < n_extra; ++e) {
                                const int32_t c = extra[e * se0 + ir * se1];
                                if (c < 0 || c >= n_kv) {
                                    continue;
                                }
                                int32_t found = -1;
                                for (int32_t s_i = 0; s_i < n_seen; ++s_i) {
                                    if (seen_c[s_i] == c) {
                                        found = s_i;
                                        break;
                                    }
                                }
                                if (found >= 0) {
                                    seen_m[found] |= qbit;
                                } else if (n_seen < 64) {
                                    seen_c[n_seen] = c;
                                    seen_m[n_seen] = qbit;
                                    n_seen++;
                                }
                            }
                        }
                        for (int32_t s_i = 0; s_i < n_seen && pos < out_stride; ++s_i) {
                            dst_row[pos]   = seen_c[s_i];
                            dst_qmask[pos] = seen_m[s_i];
                            pos++;
                        }
                    }
                    out_cnt[list_idx] = pos;
                }
            });
    });
}

static bool is_internal_top_k_rows(const ggml_tensor * t) {
    if (!t || t->op != GGML_OP_CUSTOM) {
        return false;
    }
    const char * id = ggml_internal_op_id(t);
    return id != nullptr && std::strcmp(id, "ggml_internal_top_k_rows") == 0;
}

bool ggml_sycl_flash_attn_ext_qsa_rows_direct_supported(int device, const ggml_tensor * fa,
                                                        const ggml_tensor * tkr_rows, const ggml_tensor * tkr_mask) {
    if (!fa || !is_internal_top_k_rows(tkr_rows) || !is_internal_top_k_rows(tkr_mask) ||
        fa->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (tkr_rows->type != GGML_TYPE_I32 || tkr_mask->type != GGML_TYPE_F16) {
        return false;
    }
    const ggml_tensor * Q = fa->src[0];
    const ggml_tensor * K = fa->src[1];
    const ggml_tensor * V = fa->src[2];
    if (!Q || !K || !V || fa->src[5] != tkr_rows || K->ne[3] != 1 || V->ne[3] != 1 ||
        ggml_flash_attn_ext_has_bias(fa)) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) fa->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) fa->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const bool dpas_kv = (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0 ||
                          (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16));
    if (!dpas_kv || !ggml_sycl_flash_attn_ext_dpas_supported(device, fa)) {
        return false;
    }

    // Both top_k_rows nodes must share identical inputs and op params (n_kv, n_group).
    for (int s_idx = 0; s_idx < 4; ++s_idx) {
        if (tkr_rows->src[s_idx] != tkr_mask->src[s_idx]) {
            return false;
        }
    }
    const int32_t n_kv_r    = ggml_get_op_params_i32(tkr_rows, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t n_group_r = ggml_get_op_params_i32(tkr_rows, GGML_INTERNAL_OP_PARAMS + 1);
    const int32_t n_kv_m    = ggml_get_op_params_i32(tkr_mask, GGML_INTERNAL_OP_PARAMS + 0);
    const int32_t n_group_m = ggml_get_op_params_i32(tkr_mask, GGML_INTERNAL_OP_PARAMS + 1);
    if (n_kv_r != n_kv_m || n_group_r != n_group_m || n_kv_r != K->ne[1] || n_group_r < 1) {
        return false;
    }

    const ggml_tensor * top_k  = tkr_rows->src[0];
    const ggml_tensor * score  = tkr_rows->src[1];
    const ggml_tensor * blocks = tkr_rows->src[2];
    const ggml_tensor * extra  = tkr_rows->src[3];
    if (!top_k || top_k->ne[2] != 1 || top_k->ne[3] != 1) {
        return false;
    }

    const int64_t nt       = top_k->ne[1];
    const int64_t n_groups = tkr_rows->ne[1];
    if (Q->ne[1] != n_group_r || Q->ne[3] != n_groups || tkr_mask->ne[1] != n_groups * n_group_r) {
        return false;
    }
    const int64_t n_q_slots = Q->ne[1] * Q->ne[3];
    if (nt <= 0 || nt > n_q_slots) {
        return false;
    }

    static const int max_t = ggml_sycl_get_env("GGML_SYCL_QSA_ROWS_DIRECT_MAX_T", 2048);
    if (n_q_slots > max_t) {
        return false;
    }

    const int32_t n_blk_r = blocks ? (int32_t) blocks->ne[0] : std::max(1, ggml_get_op_params_i32(tkr_rows, GGML_INTERNAL_OP_PARAMS + 2));
    const int32_t n_blk_m = blocks ? (int32_t) blocks->ne[0] : std::max(1, ggml_get_op_params_i32(tkr_mask, GGML_INTERNAL_OP_PARAMS + 2));
    if (n_blk_r != n_blk_m) {
        return false;
    }
    const int64_t n_top   = top_k->ne[0];
    const int64_t n_blk   = n_blk_r;
    const int64_t n_extra = extra ? extra->ne[0] : 0;
    if (n_blk < 1 || n_blk > 8 || n_extra < 0 || n_extra > 24) {
        return false;
    }

    if (top_k->type != GGML_TYPE_I32 || (top_k->nb[0] % sizeof(int32_t)) != 0 ||
        (top_k->nb[1] % sizeof(int32_t)) != 0 || (top_k->nb[2] % sizeof(int32_t)) != 0 || (top_k->nb[3] % sizeof(int32_t)) != 0) {
        return false;
    }
    if (score && (score->type != GGML_TYPE_F32 || (score->nb[0] % sizeof(float)) != 0 ||
        (score->nb[1] % sizeof(float)) != 0 || (score->nb[2] % sizeof(float)) != 0 || (score->nb[3] % sizeof(float)) != 0)) {
        return false;
    }
    if (blocks && (blocks->type != GGML_TYPE_I32 || (blocks->nb[0] % sizeof(int32_t)) != 0 || (blocks->nb[1] % sizeof(int32_t)) != 0)) {
        return false;
    }
    if (extra && (extra->type != GGML_TYPE_I32 || (extra->nb[0] % sizeof(int32_t)) != 0 ||
        (extra->nb[1] % sizeof(int32_t)) != 0 || (extra->nb[2] % sizeof(int32_t)) != 0 || (extra->nb[3] % sizeof(int32_t)) != 0)) {
        return false;
    }

    const int64_t n_sel = n_top * n_blk + n_extra;
    const int64_t cap   = std::min<int64_t>(n_sel, K->ne[1]);
    if (cap <= 0 || n_q_slots * cap > (16LL << 20)) {
        return false;
    }

    return true;
}

bool ggml_sycl_flash_attn_ext_qsa_rows_direct(ggml_backend_sycl_context & ctx, ggml_tensor * fa,
                                              const ggml_tensor * tkr_rows) {
    const ggml_tensor * Q      = fa->src[0];
    const ggml_tensor * K      = fa->src[1];
    const ggml_tensor * top_k  = tkr_rows->src[0];
    const ggml_tensor * score  = tkr_rows->src[1];
    const ggml_tensor * blocks = tkr_rows->src[2];
    const ggml_tensor * extra  = tkr_rows->src[3];

    const int64_t n_kv      = K->ne[1];
    const int64_t n_q_slots = Q->ne[1] * Q->ne[3];
    const int64_t nt        = top_k->ne[1];
    const int64_t n_top     = top_k->ne[0];
    const int64_t n_blk     = blocks ? blocks->ne[0] : std::max(1, ggml_get_op_params_i32(tkr_rows, GGML_INTERNAL_OP_PARAMS + 2));
    const int64_t n_pick    = blocks ? blocks->ne[1] : (score ? score->ne[0] : n_kv);
    const int64_t n_extra   = extra ? extra->ne[0] : 0;
    const int64_t n_sel     = n_top * n_blk + n_extra;
    const int32_t cap       = (int32_t) std::min<int64_t>(n_sel, n_kv);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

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

    dpct::queue_ptr stream = ctx.stream();

    // Pair/group adjacent queries within each Q->ne[3] slice for Q8_0/Q4_0 KV when G <= 16
    static const int pair_nq_env = ggml_sycl_get_env("GGML_SYCL_QSA_PAIR_NQ", 2);
    const int64_t    G           = Q->ne[2] / K->ne[2];
    const int64_t    q_ne1       = Q->ne[1];
    const int64_t    q_ne3       = Q->ne[3];
    int64_t          nq_grp      = 1;
    if ((K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_Q4_0) &&
        pair_nq_env >= 2 && q_ne1 >= 2 && n_pick > 0 && n_pick <= 65536 && n_extra <= 24) {
        if (pair_nq_env >= 4 && q_ne1 >= 4 && 4 * G <= 32) {
            nq_grp = 4;
        } else if (2 * G <= 16) {
            nq_grp = 2;
        }
    }

    if (nq_grp > 1) {
        const int64_t nqc       = (q_ne1 + nq_grp - 1) / nq_grp;
        const int64_t n_lists   = q_ne3 * nqc;
        const int32_t cap_grp   = (int32_t) std::min<int64_t>(nq_grp * n_sel, n_kv);
        if (n_lists * (int64_t) cap_grp <= (16LL << 20)) {
            ggml_sycl_pool_alloc<int32_t> rows_alloc(ctx.pool(), (size_t) n_lists * (size_t) cap_grp);
            ggml_sycl_pool_alloc<uint8_t> mask_alloc(ctx.pool(), (size_t) n_lists * (size_t) cap_grp);
            ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(),  (size_t) n_lists);

            int32_t * d_rows  = rows_alloc.get();
            uint8_t * d_qmask = mask_alloc.get();
            int32_t * d_cnt   = cnt_alloc.get();

            qsa_build_kv_rows_grouped(stream,
                                      (const int32_t *) top_k->data,
                                      score ? (const float *) score->data : nullptr,
                                      blocks ? (const int32_t *) blocks->data : nullptr,
                                      extra ? (const int32_t *) extra->data : nullptr,
                                      nullptr,
                                      d_rows, d_qmask, d_cnt,
                                      q_ne1, q_ne3, nq_grp, nqc,
                                      nt, n_kv, 1, n_top, n_pick, n_blk, n_extra, cap_grp,
                                      sk0, sk1, q_ne1 * sk1, ss0, ss1, q_ne1 * ss1, sb0, sb1, se0, se1, 0, 0);

            ggml_sycl_fa_dpas_sparse_args sp;
            sp.kv_rows       = d_rows;
            sp.kv_cnt        = d_cnt;
            sp.kv_qmask      = d_qmask;
            sp.kv_stride     = cap_grp;
            sp.ne11_cap      = cap_grp;
            sp.force_nq      = (int) nq_grp;
            sp.kv_per_chunk  = true;
            sp.mask_indirect = false;
            sp.force_nq1     = false;
            sp.ignore_mask   = true;

            return ggml_sycl_flash_attn_ext_dpas_sparse(ctx, fa, sp);
        }
    }

    ggml_sycl_pool_alloc<int32_t> rows_alloc(ctx.pool(), (size_t) n_q_slots * (size_t) cap);
    ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(), (size_t) n_q_slots);

    int32_t * d_rows = rows_alloc.get();
    int32_t * d_cnt  = cnt_alloc.get();

    qsa_build_kv_rows(stream,
                      (const int32_t *) top_k->data,
                      score ? (const float *) score->data : nullptr,
                      blocks ? (const int32_t *) blocks->data : nullptr,
                      extra ? (const int32_t *) extra->data : nullptr,
                      nullptr,
                      d_rows, d_cnt,
                      n_q_slots, nt, n_kv, nt, 1, 1, 1, n_top, n_pick, n_blk, n_extra, cap,
                      sk0, sk1, sk2, sk3,
                      ss0, ss1, ss2, ss3,
                      sb0, sb1,
                      se0, se1, se2, se3,
                      0, 0, 0);

    ggml_sycl_fa_dpas_sparse_args sp;
    sp.kv_rows       = d_rows;
    sp.kv_cnt        = d_cnt;
    sp.kv_stride     = cap;
    sp.ne11_cap      = cap;
    sp.kv_per_chunk  = true;
    sp.mask_indirect = false;
    sp.force_nq1     = true;
    sp.ignore_mask   = true;

    return ggml_sycl_flash_attn_ext_dpas_sparse(ctx, fa, sp);
}
