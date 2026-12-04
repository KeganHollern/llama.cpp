#include "lightning-indexer.hpp"
#include "dequantize.hpp"

#include <cstdint>

static inline bool li_is_dead_mask(const float v) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(v);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

template <ggml_type K_TYPE, bool USE_CONST_W>
static void lightning_indexer_f32_sycl_impl(
        const char * __restrict__ q, const char * __restrict__ k,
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
    constexpr int64_t ELEMS_PER_LANE = 8;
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

            // Fast skip when mask is -INFINITY (or NaN): finite score + (-inf) == -inf.
            if (li_is_dead_mask(m_val)) {
                if (lane == 0) {
                    const int64_t dst_idx = i_kv + i_batch * (nb1 / sizeof(float)) + i_stream * (nb3 / sizeof(float));
                    dst[dst_idx] = m_val;
                }
                return;
            }

            const char * k_base = k + i_kv * nbk2 + i_stream * nbk3;
            float k_local[ELEMS_PER_LANE];

            // Coalesced lane + j*LANES layout for F32/F16/BF16: adjacent lanes access consecutive elements!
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
                // Each lane reads 8 contiguous elements within a single Q8_0 block (since ELEMS_PER_LANE=8 divides QK8_0=32)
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

            const char  * q_base = q + i_batch * nbq2 + i_stream * nbq3;
            const float * w_base = USE_CONST_W ? nullptr : (const float *) (w + i_batch * nbw1 + i_stream * nbw3);

            float score = 0.0f;
            for (int64_t h = 0; h < n_head; ++h) {
                const float * q_row = (const float *) (q_base + h * nbq1);
                float dot = 0.0f;
                if constexpr (K_TYPE == GGML_TYPE_F32 || K_TYPE == GGML_TYPE_F16) {
#pragma unroll
                    for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                        dot += q_row[lane + j * LANES] * k_local[j];
                    }
                } else {
#pragma unroll
                    for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
                        const int64_t i = lane * ELEMS_PER_LANE + j;
                        if (i < n_embd) {
                            dot += q_row[i] * k_local[j];
                        }
                    }
                }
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

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                    bool use_const_w, float const_w) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4,
                                         use_const_w ? " : fused const_w lightning_indexer" : "");
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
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
    GGML_TENSOR_LOCALS(int64_t, nek, k, ne);
    GGML_TENSOR_LOCALS(size_t,  nbk, k, nb);
    const size_t nbw1 = w ? w->nb[1] : 0;
    const size_t nbw3 = w ? w->nb[3] : 0;
    GGML_TENSOR_LOCALS(int64_t, nem, m, ne);
    GGML_TENSOR_LOCALS(size_t,  nbm, m, nb);
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne);
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb);

    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));
    GGML_ASSERT(nb0  == ggml_type_size(dst->type));

    const int64_t n_embd   = neq0;
    const int64_t n_head   = neq1;
    const int64_t n_batch  = neq2;
    const int64_t n_stream = neq3;
    const int64_t n_kv     = nek2;

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

    const char * wp = use_const_w ? nullptr : (const char *) w->data;
    auto launch = [&](auto type_tag) {
        constexpr ggml_type KT = decltype(type_tag)::value;
        if (use_const_w) {
            lightning_indexer_f32_sycl_impl<KT, true>(
                (const char *) q->data, (const char *) k->data, wp, (const char *) m->data, (float *) dst->data,
                const_w, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, ctx.stream());
        } else {
            lightning_indexer_f32_sycl_impl<KT, false>(
                (const char *) q->data, (const char *) k->data, wp, (const char *) m->data, (float *) dst->data,
                0.0f, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, ctx.stream());
        }
    };

    switch (k->type) {
        case GGML_TYPE_F32:  launch(std::integral_constant<ggml_type, GGML_TYPE_F32>{});  break;
        case GGML_TYPE_F16:  launch(std::integral_constant<ggml_type, GGML_TYPE_F16>{});  break;
        case GGML_TYPE_Q8_0: launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{}); break;
        default:             launch(std::integral_constant<ggml_type, GGML_TYPE_COUNT>{}); break;
    }
}
