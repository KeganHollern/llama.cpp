#include "lightning-indexer.hpp"
#include "dequantize.hpp"

#include <cstdint>

static inline bool li_is_dead_mask(const float v) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(v);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

template <ggml_type K_TYPE>
static inline void li_load_k_row(const char * __restrict__ k_base,
                                 const int64_t lane,
                                 const ggml_type k_type_runtime,
                                 float k_local[8]) {
    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;

    // Coalesced lane + j*LANES layout for F32/F16: adjacent lanes access consecutive elements.
    if constexpr (K_TYPE == GGML_TYPE_F32) {
        const float * k_row = (const float *) k_base;
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            k_local[j] = k_row[lane + j * LANES];
        }
    } else if constexpr (K_TYPE == GGML_TYPE_F16) {
        const sycl::half * k_row = (const sycl::half *) k_base;
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            k_local[j] = static_cast<float>(k_row[lane + j * LANES]);
        }
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        // Each lane reads 8 contiguous elements within a single Q8_0 block (ELEMS_PER_LANE=8 divides QK8_0=32).
        const int64_t lane_base = lane * ELEMS_PER_LANE;
        const int64_t ib        = lane_base / QK8_0;
        const int     qs0       = (int) (lane_base % QK8_0);
        const block_q8_0 * blk  = ((const block_q8_0 *) k_base) + ib;
        const float d           = static_cast<float>(blk->d);
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            k_local[j] = d * static_cast<float>(blk->qs[qs0 + j]);
        }
    } else {
        const int64_t lane_base = lane * ELEMS_PER_LANE;
        switch (k_type_runtime) {
            case GGML_TYPE_Q8_0: {
                const int64_t ib       = lane_base / QK8_0;
                const int     qs0      = (int) (lane_base % QK8_0);
                const block_q8_0 * blk = ((const block_q8_0 *) k_base) + ib;
                const float d          = static_cast<float>(blk->d);
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = d * static_cast<float>(blk->qs[qs0 + j]);
                }
            } break;
            case GGML_TYPE_BF16: {
                const sycl::ext::oneapi::bfloat16 * k_row = (const sycl::ext::oneapi::bfloat16 *) k_base;
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = static_cast<float>(k_row[lane_base + j]);
                }
            } break;
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1: {
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    const int64_t idx = lane_base + j;
                    const int64_t ib  = idx / QK4_0;
                    const int iqs     = idx % (QK4_0 / 2);
                    dfloat2 kv;
                    if (k_type_runtime == GGML_TYPE_Q4_0) {
                        dequantize_q4_0(k_base, ib, iqs, kv);
                    } else if (k_type_runtime == GGML_TYPE_Q4_1) {
                        dequantize_q4_1(k_base, ib, iqs, kv);
                    } else if (k_type_runtime == GGML_TYPE_Q5_0) {
                        dequantize_q5_0(k_base, ib, iqs, kv);
                    } else {
                        dequantize_q5_1(k_base, ib, iqs, kv);
                    }
                    k_local[j] = (idx % QK4_0) < (QK4_0 / 2) ? static_cast<float>(kv.x()) : static_cast<float>(kv.y());
                }
            } break;
            case GGML_TYPE_IQ4_NL: {
#pragma unroll
                for (int64_t pair = 0; pair < ELEMS_PER_LANE / 2; ++pair) {
                    const int64_t elem0 = lane_base + 2 * pair;
                    dfloat2 kv;
                    dequantize_iq4_nl(k_base, elem0 / QK4_NL, elem0 % QK4_NL, kv);
                    k_local[2 * pair + 0] = static_cast<float>(kv.x());
                    k_local[2 * pair + 1] = static_cast<float>(kv.y());
                }
            } break;
            default:
#pragma unroll
                for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                    k_local[j] = 0.0f;
                }
                break;
        }
    }
}

template <ggml_type K_TYPE>
static inline float li_dot_q_k(const float * __restrict__ q_row,
                               const float k_local[8],
                               const int64_t lane,
                               const int64_t n_embd) {
    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;
    float dot = 0.0f;
    if constexpr (K_TYPE == GGML_TYPE_F32 || K_TYPE == GGML_TYPE_F16) {
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            dot += q_row[lane + j * LANES] * k_local[j];
        }
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        const int64_t base = lane * ELEMS_PER_LANE;
        const sycl::float4 q0 = *reinterpret_cast<const sycl::float4 *>(q_row + base);
        const sycl::float4 q1 = *reinterpret_cast<const sycl::float4 *>(q_row + base + 4);
        dot = q0.x() * k_local[0] + q0.y() * k_local[1] + q0.z() * k_local[2] + q0.w() * k_local[3] +
              q1.x() * k_local[4] + q1.y() * k_local[5] + q1.z() * k_local[6] + q1.w() * k_local[7];
    } else {
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            const int64_t i = lane * ELEMS_PER_LANE + j;
            if (i < n_embd) {
                dot += q_row[i] * k_local[j];
            }
        }
    }
    return dot;
}

template <ggml_type K_TYPE, bool USE_CONST_W>
static void lightning_indexer_f32_sycl_impl(
        const char * __restrict__ q, const char * __restrict__ k,
        const int32_t * __restrict__ k_rows,
        const char * __restrict__ w, const char * __restrict__ m,
        float * __restrict__ dst,
        float const_w,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type_runtime,
        queue_ptr stream) {

    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE     = ROWS_PER_BLOCK * LANES;

    const int64_t n_rows   = n_batch * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_batch  = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;

            const sycl::half * m_base = (const sycl::half *) (m + i_batch * nbm1 + (i_stream % nem3) * nbm3);
            const float        m_val  = static_cast<float>(m_base[i_kv]);

            if (li_is_dead_mask(m_val)) {
                if (lane == 0) {
                    const int64_t dst_idx = i_kv + i_batch * (nb1 / sizeof(float)) + i_stream * (nb3 / sizeof(float));
                    dst[dst_idx] = m_val;
                }
                return;
            }

            const int64_t k_idx = k_rows ? (int64_t) k_rows[i_kv] : i_kv;
            const char * k_base = k + k_idx * nbk2 + i_stream * nbk3;
            float k_local[8];
            li_load_k_row<K_TYPE>(k_base, lane, k_type_runtime, k_local);

            const char  * q_base = q + i_batch * nbq2 + i_stream * nbq3;
            const float * w_base = USE_CONST_W ? nullptr : (const float *) (w + i_batch * nbw1 + i_stream * nbw3);

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h * nbq1);
                float dot = li_dot_q_k<K_TYPE>(q_row, k_local, lane, n_embd);
                dot = sycl::reduce_over_group(item.get_sub_group(), dot, sycl::plus<float>());
                if (lane == 0) {
                    const float wh = USE_CONST_W ? const_w : w_base[h];
                    score += sycl::max(dot, 0.0f) * wh;
                }
            }

            if (lane == 0) {
                const int64_t dst_idx = i_kv + i_batch * (nb1 / sizeof(float)) + i_stream * (nb3 / sizeof(float));
                dst[dst_idx] = score + m_val;
            }
        });
}

// Multi-batch tiled kernel: loads each K row ONCE and reuses it across BT query tokens.
// Cuts K DRAM reads by up to BTx (7x for speculative verify T=7, 8x for prefill).
template <ggml_type K_TYPE, bool USE_CONST_W, int BT>
static void lightning_indexer_f32_sycl_tiled(
        const char * __restrict__ q, const char * __restrict__ k,
        const int32_t * __restrict__ k_rows,
        const char * __restrict__ w, const char * __restrict__ m,
        float * __restrict__ dst,
        float const_w,
        int64_t n_embd, int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        ggml_type k_type_runtime,
        queue_ptr stream) {

    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE     = ROWS_PER_BLOCK * LANES;

    const int64_t n_bt     = (n_batch + BT - 1) / BT;
    const int64_t n_rows   = n_bt * n_stream * n_kv;
    const int64_t n_blocks = (n_rows + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    const int64_t dst_s1 = nb1 / sizeof(float);
    const int64_t dst_s3 = nb3 / sizeof(float);

    stream->parallel_for(
        sycl::nd_range<1>(
            sycl::range<1>(n_blocks * BLOCK_SIZE),
            sycl::range<1>(BLOCK_SIZE)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int64_t ir   = item.get_global_id(0);
            const int64_t lane = ir % LANES;
            const int64_t row  = ir / LANES;
            if (row >= n_rows) {
                return;
            }

            const int64_t i_bs     = row / n_kv;
            const int64_t i_kv     = row % n_kv;
            const int64_t i_bt     = i_bs / n_stream;
            const int64_t i_stream = i_bs % n_stream;
            const int64_t b0       = i_bt * BT;

            const char * m_stream = m + (i_stream % nem3) * nbm3;
            float m_val[BT];
            bool  live[BT];
            bool  any_live = false;
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                const int64_t ib = b0 + t;
                if (ib < n_batch) {
                    const sycl::half * m_row = (const sycl::half *) (m_stream + ib * nbm1);
                    const float mv = static_cast<float>(m_row[i_kv]);
                    m_val[t] = mv;
                    live[t]  = !li_is_dead_mask(mv);
                    any_live = any_live || live[t];
                } else {
                    m_val[t] = -INFINITY;
                    live[t]  = false;
                }
            }

            if (!any_live) {
                if (lane == 0) {
#pragma unroll
                    for (int t = 0; t < BT; ++t) {
                        const int64_t ib = b0 + t;
                        if (ib < n_batch) {
                            dst[i_kv + ib * dst_s1 + i_stream * dst_s3] = m_val[t];
                        }
                    }
                }
                return;
            }

            const int64_t k_idx = k_rows ? (int64_t) k_rows[i_kv] : i_kv;
            const char * k_base = k + k_idx * nbk2 + i_stream * nbk3;
            float k_local[8];
            li_load_k_row<K_TYPE>(k_base, lane, k_type_runtime, k_local);

            const char * q_stream = q + i_stream * nbq3;
            const char * w_stream = USE_CONST_W ? nullptr : (w + i_stream * nbw3);

            float score[BT];
#pragma unroll
            for (int t = 0; t < BT; ++t) {
                score[t] = 0.0f;
            }

            auto sg = item.get_sub_group();
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t h_off = h * nbq1;
#pragma unroll
                for (int t = 0; t < BT; ++t) {
                    if (live[t]) {
                        const int64_t ib    = b0 + t;
                        const float * q_row = (const float *) (q_stream + ib * nbq2 + h_off);
                        float dot = li_dot_q_k<K_TYPE>(q_row, k_local, lane, n_embd);
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                        if (lane == 0) {
                            const float wh = USE_CONST_W ? const_w : ((const float *) (w_stream + ib * nbw1))[h];
                            score[t] += sycl::max(dot, 0.0f) * wh;
                        }
                    }
                }
            }

            if (lane == 0) {
#pragma unroll
                for (int t = 0; t < BT; ++t) {
                    const int64_t ib = b0 + t;
                    if (ib < n_batch) {
                        dst[i_kv + ib * dst_s1 + i_stream * dst_s3] = live[t] ? (score[t] + m_val[t]) : m_val[t];
                    }
                }
            }
        });
}

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                    bool use_const_w, float const_w,
                                    const ggml_tensor * k_override,
                                    const ggml_tensor * k_rows) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4,
                                         k_override ? " : fused get_rows lightning_indexer" :
                                         (use_const_w ? " : fused const_w lightning_indexer" : ""));
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = k_override ? k_override : dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(use_const_w || w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);
    GGML_ASSERT(k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q8_0 || k->type == GGML_TYPE_Q5_1 || k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q4_1 || k->type == GGML_TYPE_Q4_0 || k->type == GGML_TYPE_IQ4_NL);

    GGML_TENSOR_LOCALS(int64_t, neq, q, ne);
    GGML_TENSOR_LOCALS(size_t,  nbq, q, nb);
    const size_t nbw1 = w ? w->nb[1] : 0;
    const size_t nbw3 = w ? w->nb[3] : 0;
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(k->nb[0] == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = k_override ? k_rows->ne[0] : dst->src[1]->ne[2];
    const size_t  nbk2     = k_override ? k_override->nb[1] : dst->src[1]->nb[2];
    const size_t  nbk3     = k_override ? 0 : dst->src[1]->nb[3];

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

    const char *    wp  = use_const_w ? nullptr : (const char *) w->data;
    const int32_t * krp = k_rows ? (const int32_t *) k_rows->data : nullptr;

    static const int li_multibatch = ggml_sycl_get_env("GGML_SYCL_LI_MULTIBATCH", 1);

    // Note: Q8_0 fast path uses float4 loads on q_row, requiring 16-byte alignment of q_row.
    const bool q_aligned16 = ((((uintptr_t) q->data) & 15) == 0) &&
                             ((nbq1 & 15) == 0) && ((nbq2 & 15) == 0) && ((nbq3 & 15) == 0);

    auto launch = [&](auto type_tag) {
        constexpr ggml_type KT = decltype(type_tag)::value;
        auto dispatch_w = [&](auto const_w_tag) {
            constexpr bool CW = decltype(const_w_tag)::value;
            const float cw = CW ? const_w : 0.0f;
            if (li_multibatch && n_batch >= 5) {
                lightning_indexer_f32_sycl_tiled<KT, CW, 8>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, ctx.stream());
            } else if (li_multibatch && n_batch >= 2) {
                lightning_indexer_f32_sycl_tiled<KT, CW, 4>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, ctx.stream());
            } else {
                lightning_indexer_f32_sycl_impl<KT, CW>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, ctx.stream());
            }
        };
        if (use_const_w) {
            dispatch_w(std::true_type{});
        } else {
            dispatch_w(std::false_type{});
        }
    };

    switch (k->type) {
        case GGML_TYPE_F32:  launch(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        case GGML_TYPE_F16:  launch(std::integral_constant<ggml_type, GGML_TYPE_F16>{});  break;
        case GGML_TYPE_Q8_0:
            if (q_aligned16) {
                launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else {
                // fallback to byte-safe scalar Q8_0 via generic path if q_row is not 16-byte aligned
                launch(std::integral_constant<ggml_type, GGML_TYPE_COUNT>{});
            }
            break;
        default:             launch(std::integral_constant<ggml_type, GGML_TYPE_COUNT>{}); break;
    }
}
