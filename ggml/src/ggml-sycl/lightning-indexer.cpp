#include "lightning-indexer.hpp"
#include "dequantize.hpp"
#include "xmx.hpp"

#include <algorithm>
#include <cstdint>

#if defined(__INTEL_LLVM_COMPILER) && defined(GGML_SYCL_MMVQ_HAS_XMX)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#define GGML_SYCL_LI_HAS_XMX 1
#endif

static constexpr int     LI_EMBD         = 128;
static constexpr int64_t LI_F32_MAX_ROWS = INT32_MAX / (4 * WARP_SIZE) * 4;

static inline bool li_is_dead_mask(const float v) {
    const uint32_t bits = sycl::bit_cast<uint32_t>(v);
    return bits == 0xFF800000u || (bits & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline float li_read_mask(const char * __restrict__ m_row, int64_t i_kv, bool m_is_range) {
    if (m_is_range) {
        const int32_t * rng = (const int32_t *) m_row;
        return (rng[0] <= i_kv && i_kv < rng[1]) ? 0.0f : -INFINITY;
    }
    return static_cast<float>(((const sycl::half *) m_row)[i_kv]);
}

template <ggml_type K_TYPE>
static inline void li_load_k_row(const char * __restrict__ k_base,
                                 const int64_t lane,
                                 const ggml_type k_type_runtime,
                                 float k_local[8]) {
    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ELEMS_PER_LANE = 8;

    // Coalesced lane + j*LANES layout for F32/F16/BF16: adjacent lanes access consecutive elements.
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
    } else if constexpr (K_TYPE == GGML_TYPE_BF16) {
        const uint16_t * k_row = (const uint16_t *) k_base;
#pragma unroll
        for (int64_t j = 0; j < ELEMS_PER_LANE; ++j) {
            k_local[j] = sycl::bit_cast<float>((uint32_t) k_row[lane + j * LANES] << 16);
        }
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        // Each lane reads 8 contiguous elements within a single Q8_0 block (ELEMS_PER_LANE=8 divides QK8_0=32).
        const int64_t lane_base = lane * ELEMS_PER_LANE;
        const int64_t ib        = lane_base / QK8_0;
        const int     qs0       = (int) (lane_base % QK8_0);
        const block_q8_0 * blk  = ((const block_q8_0 *) k_base) + ib;
        const float d           = static_cast<float>(blk->d);
        const uint16_t * qp     = reinterpret_cast<const uint16_t *>(blk->qs + qs0);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint16_t w16 = qp[u];
            k_local[2 * u + 0] = d * static_cast<float>(static_cast<int8_t>(w16 & 0xffu));
            k_local[2 * u + 1] = d * static_cast<float>(static_cast<int8_t>(w16 >> 8));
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
    if constexpr (K_TYPE == GGML_TYPE_F32 || K_TYPE == GGML_TYPE_F16 || K_TYPE == GGML_TYPE_BF16) {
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
        bool m_is_range,
        queue_ptr stream) {

    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE     = ROWS_PER_BLOCK * LANES;
    static_assert(LI_F32_MAX_ROWS % ROWS_PER_BLOCK == 0 && LI_F32_MAX_ROWS / ROWS_PER_BLOCK * BLOCK_SIZE <= INT32_MAX);

    const int64_t n_rows = n_batch * n_stream * n_kv;
    for (int64_t row0 = 0; row0 < n_rows; row0 += LI_F32_MAX_ROWS) {
        const int64_t n_launch = std::min(n_rows - row0, LI_F32_MAX_ROWS);
        const int64_t n_blocks = (n_launch + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

        stream->parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(n_blocks * BLOCK_SIZE),
                sycl::range<1>(BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int64_t ir   = item.get_global_id(0);
                const int64_t lane = ir % LANES;
                const int64_t row  = row0 + ir / LANES;
                if (row >= n_rows) {
                    return;
                }

                const int64_t i_bs     = row / n_kv;
                const int64_t i_kv     = row % n_kv;
                const int64_t i_batch  = i_bs / n_stream;
                const int64_t i_stream = i_bs % n_stream;

                const char * m_base = m + i_batch * nbm1 + (i_stream % nem3) * nbm3;
                const float  m_val  = li_read_mask(m_base, i_kv, m_is_range);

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
}

// Multi-batch tiled kernel: loads each K row ONCE and reuses it across BT query tokens.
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
        bool m_is_range,
        queue_ptr stream) {

    constexpr int64_t LANES          = WARP_SIZE;
    constexpr int64_t ROWS_PER_BLOCK = 4;
    constexpr int64_t BLOCK_SIZE     = ROWS_PER_BLOCK * LANES;

    const int64_t n_bt   = (n_batch + BT - 1) / BT;
    const int64_t n_rows = n_bt * n_stream * n_kv;
    const int64_t dst_s1 = nb1 / sizeof(float);
    const int64_t dst_s3 = nb3 / sizeof(float);

    for (int64_t row0 = 0; row0 < n_rows; row0 += LI_F32_MAX_ROWS) {
        const int64_t n_launch = std::min(n_rows - row0, LI_F32_MAX_ROWS);
        const int64_t n_blocks = (n_launch + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

        stream->parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(n_blocks * BLOCK_SIZE),
                sycl::range<1>(BLOCK_SIZE)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int64_t ir   = item.get_global_id(0);
                const int64_t lane = ir % LANES;
                const int64_t row  = row0 + ir / LANES;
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
                        const char * m_row = m_stream + ib * nbm1;
                        const float mv = li_read_mask(m_row, i_kv, m_is_range);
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
}

// ==========================================================================
// Vectorized multi-key small-batch kernel (adapted from PR #31313 + upgraded
// for Q8_0, BF16 vectorized loads, fused k_rows, const_w, and dead-mask skip).
// Reuse each key across heads and score eight keys per sub-group.
// ==========================================================================
static constexpr int LI_VEC_KEYS        = 8;
static constexpr int LI_VEC_SG          = 4;
static constexpr int LI_VEC_LANE_E      = LI_EMBD / WARP_SIZE;
static constexpr int LI_VEC_KEYS_PER_WG = LI_VEC_KEYS * LI_VEC_SG;
static constexpr int LI_VEC_WG_SIZE     = LI_VEC_SG * WARP_SIZE;
static_assert(LI_VEC_LANE_E == 8 && LI_VEC_KEYS == 8, "the transposed reduction maps lane pair 2j, 2j+1 to key j");

template <typename k_t>
static inline void li_load8(const k_t * src, float * out) {
    if constexpr (std::is_same_v<k_t, float>) {
        const sycl::float4 a = *(const sycl::float4 *) src;
        const sycl::float4 b = *(const sycl::float4 *) (src + 4);
        out[0] = a.x(); out[1] = a.y(); out[2] = a.z(); out[3] = a.w();
        out[4] = b.x(); out[5] = b.y(); out[6] = b.z(); out[7] = b.w();
    } else if constexpr (std::is_same_v<k_t, sycl::half>) {
        const sycl::vec<sycl::half, 8> v = *(const sycl::vec<sycl::half, 8> *) src;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = static_cast<float>(v[j]);
        }
    } else {
        const sycl::vec<uint16_t, 8> v = *(const sycl::vec<uint16_t, 8> *) src;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            out[j] = sycl::bit_cast<float>((uint32_t) v[j] << 16);
        }
    }
}

template <ggml_type K_TYPE>
static inline void li_vec_load8_k(const char * __restrict__ k_row_base, int lane, float out[8]) {
    if constexpr (K_TYPE == GGML_TYPE_F32) {
        li_load8((const float *) k_row_base + lane * LI_VEC_LANE_E, out);
    } else if constexpr (K_TYPE == GGML_TYPE_F16) {
        li_load8((const sycl::half *) k_row_base + lane * LI_VEC_LANE_E, out);
    } else if constexpr (K_TYPE == GGML_TYPE_BF16) {
        li_load8((const sycl::ext::oneapi::bfloat16 *) k_row_base + lane * LI_VEC_LANE_E, out);
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        const int ib  = lane >> 2;
        const int qs0 = (lane & 3) * 8;
        const block_q8_0 * blk = ((const block_q8_0 *) k_row_base) + ib;
        const float d = static_cast<float>(blk->d);
        const uint16_t * qp = reinterpret_cast<const uint16_t *>(blk->qs + qs0);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint16_t w16 = qp[u];
            out[2 * u + 0] = d * static_cast<float>(static_cast<int8_t>(w16 & 0xffu));
            out[2 * u + 1] = d * static_cast<float>(static_cast<int8_t>(w16 >> 8));
        }
    }
}

template <ggml_type K_TYPE, bool USE_CONST_W>
static bool lightning_indexer_vec_sycl(
        const char * __restrict__ q, const char * __restrict__ k,
        const int32_t * __restrict__ k_rows,
        const char * __restrict__ w, const char * __restrict__ m,
        char * __restrict__ dst,
        float const_w,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        size_t nb1, size_t nb3,
        bool m_is_range,
        queue_ptr stream) {

    const int n_kv_groups = (n_kv + LI_VEC_KEYS_PER_WG - 1) / LI_VEC_KEYS_PER_WG;
    const int step        = INT32_MAX / LI_VEC_WG_SIZE / n_kv_groups / n_stream;
    if (step == 0) {
        return false;
    }

    for (int b0 = 0; b0 < n_batch; ) {
        const int count = std::min(step, n_batch - b0);
        const char * q_b = q + (size_t) b0 * nbq2;
        const char * w_b = USE_CONST_W ? nullptr : (w + (size_t) b0 * nbw1);
        const char * m_b = m + (size_t) b0 * nbm1;
        char       * d_b = dst + (size_t) b0 * nb1;

        stream->parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(n_stream, count, (size_t) n_kv_groups * LI_VEC_WG_SIZE),
                sycl::range<3>(1, 1, LI_VEC_WG_SIZE)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const auto sg       = item.get_sub_group();
                const int  lane     = sg.get_local_linear_id();
                const int  i_stream = item.get_group(0);
                const int  i_batch  = item.get_group(1);
                const int  kv0      = item.get_group(2) * LI_VEC_KEYS_PER_WG + sg.get_group_linear_id() * LI_VEC_KEYS;

                const char * m_row   = m_b + (size_t) i_batch * nbm1 + (size_t) (i_stream % nem3) * nbm3;
                const int  i_kv_out  = kv0 + lane / 2;
                const bool out_valid = (lane % 2 == 0) && (i_kv_out < n_kv);
                const float m_val    = out_valid ? li_read_mask(m_row, i_kv_out, m_is_range) : -INFINITY;
                const bool my_dead   = !out_valid || li_is_dead_mask(m_val);
                if (sycl::all_of_group(sg, my_dead)) {
                    if (out_valid) {
                        const size_t dst_idx = (size_t) i_kv_out + (size_t) i_batch * (nb1 / sizeof(float)) + (size_t) i_stream * (nb3 / sizeof(float));
                        ((float *) d_b)[dst_idx] = m_val;
                    }
                    return;
                }

                float k_reg[LI_VEC_KEYS][LI_VEC_LANE_E];
#pragma unroll
                for (int j = 0; j < LI_VEC_KEYS; ++j) {
                    if (kv0 + j < n_kv) {
                        const int64_t k_idx = k_rows ? (int64_t) k_rows[kv0 + j] : (int64_t) (kv0 + j);
                        const char * k_row_base = k + (size_t) k_idx * nbk2 + (size_t) i_stream * nbk3;
                        li_vec_load8_k<K_TYPE>(k_row_base, lane, k_reg[j]);
                    } else {
#pragma unroll
                        for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                            k_reg[j][e] = 0.0f;
                        }
                    }
                }

                const char  * q_base = q_b + (size_t) i_batch * nbq2 + (size_t) i_stream * nbq3;
                const float * w_base = USE_CONST_W ? nullptr : (const float *) (w_b + (size_t) i_batch * nbw1 + (size_t) i_stream * nbw3);

                // after the reduction lanes 2j and 2j+1 hold the dot product of key j
                float score = 0.0f;
                for (int h = 0; h < n_head; ++h) {
                    float q_reg[LI_VEC_LANE_E];
                    li_load8((const float *) (q_base + (size_t) h * nbq1) + lane * LI_VEC_LANE_E, q_reg);

                    float dot[LI_VEC_KEYS];
#pragma unroll
                    for (int j = 0; j < LI_VEC_KEYS; ++j) {
                        dot[j] = 0.0f;
#pragma unroll
                        for (int e = 0; e < LI_VEC_LANE_E; ++e) {
                            dot[j] += q_reg[e] * k_reg[j][e];
                        }
                    }

                    // each step halves the values per lane: the lower lane keeps the lower keys
#pragma unroll
                    for (int n = LI_VEC_KEYS, o = WARP_SIZE / 2; n > 1; n /= 2, o /= 2) {
                        const bool hi = lane & o;
#pragma unroll
                        for (int j = 0; j < n / 2; ++j) {
                            const float keep = hi ? dot[j + n / 2] : dot[j];
                            const float send = hi ? dot[j] : dot[j + n / 2];
                            dot[j] = keep + sycl::permute_group_by_xor(sg, send, o);
                        }
                    }
                    const float sum = dot[0] + sycl::permute_group_by_xor(sg, dot[0], 1);
                    const float wh  = USE_CONST_W ? const_w : w_base[h];
                    score += sycl::max(sum, 0.0f) * wh;
                }

                if (out_valid) {
                    const size_t dst_idx = (size_t) i_kv_out + (size_t) i_batch * (nb1 / sizeof(float)) + (size_t) i_stream * (nb3 / sizeof(float));
                    ((float *) d_b)[dst_idx] = my_dead ? m_val : (score + m_val);
                }
            });
        b0 += count;
    }
    return true;
}

// ==========================================================================
// Upstream PR #31313 joint_matrix XMX kernel (for A/B comparison and BF16/F16/F32)
// ==========================================================================
template <typename S, int NSG = (S::TN <= 16 ? 4 : 1), int MT = (S::TM < 32 ? 32 / S::TM : 1), int NT = 4>
struct li_xmx_config : S {
    static constexpr int SUBGROUPS = NSG;
    static constexpr int KEYS      = NSG * S::TN;
    static constexpr int TOK       = MT * S::TM;
    static constexpr int WG_TOK    = NT * TOK;
    static constexpr int THREADS   = NSG * S::SG;
    static constexpr int COLS      = S::TN / S::SG;
    static_assert(NSG > 0 && MT > 0 && NT > 0 && S::TN % S::SG == 0 && LI_EMBD % S::TK == 0, "bad indexer tile");
};

template <typename k_t, typename S, bool DIRECT_B>
static void lightning_indexer_xmx_sycl(
        ggml_backend_sycl_context & ctx,
        const char * q, const char * k, const char * w, const char * m, char * dst,
        int n_head, int n_batch, int n_stream, int n_kv, int nem3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw3,
        size_t nbm1, size_t nbm3,
        size_t nb1, size_t nb3,
        bool m_is_range,
        queue_ptr stream) {

    namespace mx = ggml_sycl_xmx::matrix;
    using EA = typename S::EA;
    using EB = typename S::EB;
    const int n_batch_pad = (n_batch + S::TOK - 1) / S::TOK * S::TOK;
    ggml_sycl_pool_alloc<typename S::tsa> q_stage(ctx.pool(), (size_t) n_stream * n_head * n_batch_pad * LI_EMBD);
    typename S::tsa * q_packed = q_stage.get();

    stream->parallel_for(
        sycl::range<3>(n_stream, n_head, (size_t) n_batch_pad * LI_EMBD),
        [=](sycl::id<3> id) {
            const int s = id[0];
            const int h = id[1];
            const int t = id[2] / LI_EMBD;
            const int e = id[2] % LI_EMBD;
            float v = 0.0f;
            if (t < n_batch) {
                v = ((const float *) (q + (size_t) h * nbq1 + (size_t) t * nbq2 + (size_t) s * nbq3))[e];
            }
            q_packed[(((size_t) s * n_head + h) * n_batch_pad + t) * LI_EMBD + e] = EA::cvt(v);
        });

    const int n_kv_groups  = (n_kv + S::KEYS - 1) / S::KEYS;
    const int n_tok_groups = (n_batch + S::WG_TOK - 1) / S::WG_TOK;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<typename S::tsb, 1> k_tile(LI_EMBD * S::KEYS, cgh);
        sycl::local_accessor<float, 1> c_tile(S::SUBGROUPS * S::TOK * S::TN, cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>(n_stream, n_tok_groups, (size_t) n_kv_groups * S::THREADS),
                sycl::range<3>(1, 1, S::THREADS)),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(S::SG))]] {
                if constexpr (xmx_built<S::SG>()) {
                    const auto sg       = ggml_sycl_xmx::sub_group_of<S::SG>(item);
                    const int  sg_id    = sg.get_group_id()[0];
                    const int  lane     = sg.get_local_id()[0];
                    const int  i_stream = item.get_group(0);
                    const int  t_wg     = item.get_group(1) * S::WG_TOK;
                    const int  kv0      = item.get_group(2) * S::KEYS;

                    const bool direct_b = DIRECT_B && kv0 + S::KEYS <= n_kv;
                    for (int key = item.get_local_linear_id(); !direct_b && key < S::KEYS; key += S::THREADS) {
                        const int i_kv = kv0 + key;
#pragma unroll
                        for (int e = 0; e < LI_EMBD; e += 8) {
                            float kf[8] = {};
                            if (i_kv < n_kv) {
                                const k_t * k_row = (const k_t *) (k + (size_t) i_kv * nbk2 + (size_t) i_stream * nbk3);
                                li_load8(k_row + e, kf);
                            }
#pragma unroll
                            for (int j = 0; j < 8; j += S::VNNI) {
                                if constexpr (S::VNNI == 2) {
                                    auto * kt = (typename EB::pair *) &k_tile[0];
                                    kt[((e + j) / 2) * S::KEYS + key] = EB::make(kf[j], kf[j + 1]);
                                } else {
                                    k_tile[(e + j) * S::KEYS + key] = EB::cvt(kf[j]);
                                }
                            }
                        }
                    }
                    if (!direct_b) {
                        sycl::group_barrier(item.get_group());
                    }

                    const auto k_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>((const k_t *) (k + (size_t) i_stream * nbk3));
                    const size_t k_stride = nbk2 / sizeof(k_t);
                    const auto q_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                                 sycl::access::decorated::no>(q_packed);
                    const auto b_ptr = k_tile.template get_multi_ptr<sycl::access::decorated::no>() + sg_id * S::TN * S::VNNI;
                    const auto c_ptr = c_tile.get_multi_ptr<sycl::access::decorated::no>() + sg_id * S::TOK * S::TN;
                    const float * c_sg = &c_tile[sg_id * S::TOK * S::TN];

                    const char * w_s   = w + (size_t) i_stream * nbw3;
                    const int    t_end = sycl::min(t_wg + S::WG_TOK, n_batch);

                    auto run = [&](auto && with_b) {
                        for (int t0 = t_wg; t0 < t_end; t0 += S::TOK) {
                            float score[S::TOK][S::COLS] = {};
                            for (int h = 0; h < n_head; ++h) {
                                mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, S::TM, S::TN> acc[S::TOK / S::TM];
#pragma unroll
                                for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                    mx::joint_matrix_fill(sg, acc[mt], 0.0f);
                                }

                                const size_t a_off = (((size_t) i_stream * n_head + h) * n_batch_pad + t0) * LI_EMBD;
#pragma unroll
                                for (int kk = 0; kk < LI_EMBD / S::TK; ++kk) {
                                    auto mad = [&](auto & sub_b) {
#pragma unroll
                                        for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                            mx::joint_matrix<sycl::sub_group, typename S::ta, mx::use::a,
                                                             S::TM, S::TK, mx::layout::row_major> sub_a;
                                            mx::joint_matrix_load(sg, sub_a,
                                                q_ptr + a_off + mt * S::TM * LI_EMBD + kk * S::TK, LI_EMBD);
                                            mx::joint_matrix_mad(sg, acc[mt], sub_a, sub_b, acc[mt]);
                                        }
                                    };
                                    with_b(kk, mad);
                                }

#pragma unroll
                                for (int mt = 0; mt < S::TOK / S::TM; ++mt) {
                                    mx::joint_matrix_store(sg, acc[mt], c_ptr + mt * S::TM * S::TN,
                                                           S::TN, mx::layout::row_major);
                                }
                                ggml_sycl_xmx::group_barrier(sg);

#pragma unroll
                                for (int t = 0; t < S::TOK; ++t) {
                                    const int   i_batch = sycl::min(t0 + t, n_batch - 1);
                                    const float w_val   = ((const float *) (w_s + (size_t) i_batch * nbw1))[h];
#pragma unroll
                                    for (int c = 0; c < S::COLS; ++c) {
                                        score[t][c] += sycl::max(c_sg[t * S::TN + lane + c * S::SG], 0.0f) * w_val;
                                    }
                                }
                                ggml_sycl_xmx::group_barrier(sg);
                            }

#pragma unroll
                            for (int c = 0; c < S::COLS; ++c) {
                                const int i_kv = kv0 + sg_id * S::TN + lane + c * S::SG;
                                if (i_kv >= n_kv) {
                                    continue;
                                }
                                const int n_t = sycl::min(S::TOK, n_batch - t0);
#pragma unroll
                                for (int t = 0; t < S::TOK; ++t) {
                                    if (t < n_t) {
                                        const size_t i_batch = t0 + t;
                                        const char * m_row = m + i_batch * nbm1 + (size_t) (i_stream % nem3) * nbm3;
                                        const size_t dst_idx = i_kv + i_batch * (nb1 / sizeof(float)) + (size_t) i_stream * (nb3 / sizeof(float));
                                        ((float *) dst)[dst_idx] = score[t][c] + li_read_mask(m_row, i_kv, m_is_range);
                                    }
                                }
                            }
                        }
                    };

                    if constexpr (DIRECT_B) {
                        if (direct_b) {
                            mx::joint_matrix<sycl::sub_group, typename S::tb, mx::use::b, S::TK, S::TN, mx::layout::col_major> b_reg[LI_EMBD / S::TK];
#pragma unroll
                            for (int kk = 0; kk < LI_EMBD / S::TK; ++kk) {
                                mx::joint_matrix_load(sg, b_reg[kk], k_ptr + (size_t) (kv0 + sg_id * S::TN) * k_stride + kk * S::TK, k_stride);
                            }
                            run([&](int kk, auto && f) { f(b_reg[kk]); });
                            return;
                        }
                    }
                    run([&](int kk, auto && f) {
                        mx::joint_matrix<sycl::sub_group, typename S::tb, mx::use::b, S::TK, S::TN, S::b_layout> sub_b;
                        mx::joint_matrix_load(sg, sub_b, b_ptr + kk * S::TK * S::KEYS, S::KEYS * S::VNNI);
                        f(sub_b);
                    });
                }
            });
    });
}

template <typename k_t>
static bool lightning_indexer_upstream_xmx_sycl(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int xmx_combo) {
    if (xmx_combo < 0) {
        return false;
    }
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];
    const int nem3     = m->ne[3];

    bool launched = false;
    xmx_visit_combo(xmx_combo, [&](auto combo) {
        using S = li_xmx_config<decltype(combo)>;
        if (n_batch > INT32_MAX - S::WG_TOK || n_batch > INT32_MAX - S::TOK || n_kv > INT32_MAX - S::KEYS) {
            return;
        }
        const size_t n_batch_pad = (n_batch + S::TOK - 1) / S::TOK * S::TOK;
        if ((size_t) n_head > SIZE_MAX / sizeof(typename S::tsa) / LI_EMBD / n_stream / n_batch_pad) {
            return;
        }
        constexpr bool direct_b = std::is_same_v<k_t, sycl::half> && std::is_same_v<typename S::tsb, sycl::half> &&
                                  S::TN == 16 && S::SG == 16;
        lightning_indexer_xmx_sycl<k_t, S, direct_b>(ctx,
            (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data, (char *) dst->data,
            n_head, n_batch, n_stream, n_kv, nem3,
            q->nb[1], q->nb[2], q->nb[3], k->nb[2], k->nb[3], w->nb[1], w->nb[3], m->nb[1], m->nb[3], dst->nb[1], dst->nb[3],
            m->type == GGML_TYPE_I32, ctx.stream());
        launched = true;
    });
    return launched;
}

static constexpr int LI_XMX_PREFER = 1 << 1;

#ifdef GGML_SYCL_LI_HAS_XMX
template <ggml_type K_TYPE>
static SYCL_ESIMD_FUNCTION inline sycl::ext::intel::esimd::simd<uint32_t, 64> li_esimd_load_k_row_u32(
        const char * k_base) {
    using namespace sycl::ext::intel::esimd;
    using half = sycl::half;
    if constexpr (K_TYPE == GGML_TYPE_F16) {
        return block_load<uint32_t, 64>((const uint32_t *) k_base);
    } else if constexpr (K_TYPE == GGML_TYPE_BF16) {
        simd<half, 128> kh;
        const uint16_t * kb = (const uint16_t *) k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            simd<uint32_t, 32> bits = convert<uint32_t>(block_load<uint16_t, 32>(kb + c * 32)) << 16;
            simd<float, 32> bf = bits.template bit_cast_view<float>();
            kh.template select<32, 1>(c * 32) = convert<half>(bf);
        }
        return kh.template bit_cast_view<uint32_t>();
    } else if constexpr (K_TYPE == GGML_TYPE_F32) {
        simd<half, 128> kh;
        const float * kf = (const float *) k_base;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            kh.template select<32, 1>(c * 32) = convert<half>(block_load<float, 32>(kf + c * 32));
        }
        return kh.template bit_cast_view<uint32_t>();
    } else if constexpr (K_TYPE == GGML_TYPE_Q8_0) {
        const uint32_t * kp = (const uint32_t *) k_base;
        simd<uint32_t, 32> w0 = block_load<uint32_t, 32>(kp);
        simd<uint32_t, 2>  w1 = block_load<uint32_t, 2>(kp + 32);
        simd<uint8_t, 136> raw;
        raw.template select<128, 1>(0)  = w0.template bit_cast_view<uint8_t>();
        raw.template select<8, 1>(128)  = w1.template bit_cast_view<uint8_t>();
        simd<half, 128> kh;
#pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const int off = blk * 34;
            const uint16_t db = (uint16_t) raw[off] | ((uint16_t) raw[off + 1] << 8);
            const float df = (float) sycl::bit_cast<half>(db);
            simd<int8_t, 32> qs = raw.template select<32, 1>(off + 2).template bit_cast_view<int8_t>();
            kh.template select<32, 1>(blk * 32) = convert<half>(convert<float>(qs) * df);
        }
        return kh.template bit_cast_view<uint32_t>();
    }
}

// Zero-barrier Xe2 XMX ESIMD small-batch kernel (BN=8 Q tokens x BM=64 K rows per WG).
// Designed for speculative verify / small-batch decode (e.g. T=4..15, especially DFlash2 T=8):
//   - 4 independent ESIMD threads per WG; each thread owns 16 K rows and its own 4 KiB private SLM slice.
//   - Zero work-group barriers -> dead-mask tiles early-exit per thread with zero stall.
//   - Supports Q8_0, F16, BF16, F32 K + fused k_rows + const_w.
template <ggml_type K_TYPE, bool USE_CONST_W>
static void lightning_indexer_xmx_esimd_bt8(
        const char * __restrict__ q, const char * __restrict__ k,
        const int32_t * __restrict__ k_rows,
        const char * __restrict__ w, const char * __restrict__ m,
        float * __restrict__ dst,
        float const_w,
        int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        bool m_aligned4,
        bool m_is_range,
        queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;
    using half = sycl::half;

    constexpr int BN = 8;  // 1 DPAS height = 8 Q tokens
    constexpr int WG = 4;  // 4 independent threads x 16 K rows = 64 K rows per WG
    constexpr int BM = WG * 16;

    const size_t n_b_tiles  = (size_t) ((n_batch + BN - 1) / BN);
    const size_t n_kv_tiles = (size_t) ((n_kv    + BM - 1) / BM);
    const int64_t dst_s1    = nb1 / (int64_t) sizeof(float);
    const int64_t dst_s3    = nb3 / (int64_t) sizeof(float);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>((size_t) n_stream, n_b_tiles, n_kv_tiles * (size_t) WG),
                sycl::range<3>(1, 1, (size_t) WG)),
            sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> },
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                // Private 4 KiB VNNI K tile per thread: [4 tid][8 kd][8 p][16 r] uint32_t = 16384 B
                slm_init<16384u>();

                const int64_t i_stream = (int64_t) it.get_group(0);
                const int64_t b0       = (int64_t) it.get_group(1) * BN;
                const int64_t kv0      = (int64_t) it.get_group(2) * BM;
                const int     tid      = (int) it.get_local_id(2);
                const int64_t kv_base  = kv0 + (int64_t) tid * 16;
                if (kv_base >= n_kv) {
                    return;
                }

                const bool   full_kv  = (kv_base + 16 <= n_kv);
                const char * m_stream = m + (i_stream % nem3) * nbm3;

                simd<float, 128> m_f32 = -INFINITY;
                uint32_t my_live = 0u;

                // Step 0: load 8x16 mask tile and early-exit if all dead
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    const int64_t ib = b0 + qq;
                    if (ib < n_batch) {
                        simd<float, 16> mf = -INFINITY;
                        if (m_is_range) {
                            const int32_t * rng = (const int32_t *) (m_stream + ib * nbm1);
                            const int32_t r0 = rng[0];
                            const int32_t r1 = rng[1];
                            simd<int32_t, 16> kvi((int32_t) kv_base, 1);
                            mf.merge(0.0f, (kvi >= r0) & (kvi < r1) & (kvi < (int32_t) n_kv));
                        } else {
                            const half * m_row = (const half *) (m_stream + ib * nbm1);
                            simd<half, 16> mh;
                            if (full_kv && m_aligned4) {
                                simd<uint32_t, 8> mu = block_load<uint32_t, 8>((const uint32_t *) (m_row + kv_base));
                                mh = mu.template bit_cast_view<half>();
                            } else {
                                mh = half(-INFINITY);
                                for (int r = 0; r < 16; ++r) {
                                    if (kv_base + r < n_kv) {
                                        mh[r] = m_row[kv_base + r];
                                    }
                                }
                            }
                            mf = convert<float>(mh);
                        }
                        m_f32.template select<16, 1>(qq * 16) = mf;
                        simd<uint32_t, 16> bits = mf.template bit_cast_view<uint32_t>();
                        simd_mask<16> dead = (bits == 0xFF800000u) | ((bits & 0x7FFFFFFFu) > 0x7F800000u);
                        if (!full_kv) {
                            for (int r = 0; r < 16; ++r) {
                                if (kv_base + r >= n_kv) {
                                    dead[r] = 1;
                                }
                            }
                        }
                        if ((!dead).any()) {
                            my_live = 1u;
                        }
                    }
                }

                if (my_live == 0u) {
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) {
                        const int64_t ib = b0 + qq;
                        if (ib < n_batch) {
                            float * dst_row = dst + ib * dst_s1 + i_stream * dst_s3 + kv_base;
                            simd<float, 16> mf = m_f32.template select<16, 1>(qq * 16);
                            if (full_kv) {
                                block_store<float, 16>(dst_row, mf);
                            } else {
                                for (int r = 0; r < 16; ++r) {
                                    if (kv_base + r < n_kv) {
                                        dst_row[r] = mf[r];
                                    }
                                }
                            }
                        }
                    }
                    return;
                }

                // Step 1: Load 16 K rows into private 4 KiB SLM slice in VNNI B-tile layout
                // (4 groups of 4 rows -> vectorized 16-byte SLM stores, zero barriers)
                for (int rg = 0; rg < 4; ++rg) {
                    simd<uint32_t, 64> u_rows[4];
#pragma unroll
                    for (int rl = 0; rl < 4; ++rl) {
                        const int64_t i_kv = kv_base + (int64_t) rg * 4 + rl;
                        if (i_kv < n_kv) {
                            const int64_t k_idx  = k_rows ? (int64_t) k_rows[i_kv] : i_kv;
                            const char *  k_base = k + k_idx * nbk2 + i_stream * nbk3;
                            u_rows[rl] = li_esimd_load_k_row_u32<K_TYPE>(k_base);
                        } else {
                            u_rows[rl] = 0u;
                        }
                    }
#pragma unroll
                    for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const int idx = kd * 8 + p;
                            simd<uint32_t, 4> col4;
                            col4[0] = u_rows[0][idx];
                            col4[1] = u_rows[1][idx];
                            col4[2] = u_rows[2][idx];
                            col4[3] = u_rows[3][idx];
                            const uint32_t slm_off = (uint32_t) (((tid * 8 + kd) * 8 + p) * 64 + rg * 16);
                            slm_block_store<uint32_t, 4>(slm_off, col4);
                        }
                    }
                }

                // Step 2: Accumulate scores over all heads via Xe2 XMX DPAS
                simd<float, 128> score = 0.0f;
                const char * q_stream = q + i_stream * nbq3;
                const char * w_stream = USE_CONST_W ? nullptr : (w + i_stream * nbw3);
                int64_t q_ib[8];
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    const int64_t ib = b0 + qq;
                    q_ib[qq] = (ib < n_batch) ? ib : (n_batch - 1);
                }

                for (int64_t h = 0; h < n_head; ++h) {
                    const int64_t h_off = h * nbq1;
                    simd<float, 128> dot = 0.0f;
#pragma unroll
                    for (int kd = 0; kd < 8; ++kd) {
                        simd<half, 128> A;
#pragma unroll
                        for (int qq = 0; qq < 8; ++qq) {
                            const float * qp = (const float *) (q_stream + q_ib[qq] * nbq2 + h_off) + kd * 16;
                            A.template select<16, 1>(qq * 16) = convert<half>(block_load<float, 16>(qp));
                        }
                        simd<half, 256> B = slm_block_load<half, 256>((uint32_t) ((tid * 8 + kd) * 512));
                        dot = xmx::dpas<8, 8, float, float>(dot, B, A);
                    }
                    dot.merge(0.0f, dot < 0.0f);
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) {
                        const float wh = USE_CONST_W ? const_w : ((const float *) (w_stream + q_ib[qq] * nbw1))[h];
                        score.template select<16, 1>(qq * 16) += dot.template select<16, 1>(qq * 16) * wh;
                    }
                }

                // Step 3: Masked writeback to dst
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    const int64_t ib = b0 + qq;
                    if (ib < n_batch) {
                        simd<float, 16> mf   = m_f32.template select<16, 1>(qq * 16);
                        simd<uint32_t, 16> bits = mf.template bit_cast_view<uint32_t>();
                        simd_mask<16> dead = (bits == 0xFF800000u) | ((bits & 0x7FFFFFFFu) > 0x7F800000u);
                        simd<float, 16> out  = score.template select<16, 1>(qq * 16) + mf;
                        out.merge(mf, dead);
                        float * dst_row = dst + ib * dst_s1 + i_stream * dst_s3 + kv_base;
                        if (full_kv) {
                            block_store<float, 16>(dst_row, out);
                        } else {
                            for (int r = 0; r < 16; ++r) {
                                if (kv_base + r < n_kv) {
                                    dst_row[r] = out[r];
                                }
                            }
                        }
                    }
                }
            });
    });
}

// Xe2 XMX ESIMD tiled Lightning Indexer for n_embd == 128 (Q8_0, F16, BF16, F32 K).
// Each WG of 8 ESIMD threads computes a BM=32 K-rows x BN=32 Q-tokens output tile:
//   - Dead-mask tile pre-check skips masked causal tiles with zero K/Q loads or DPAS.
//   - Loads BM=32 K rows ONCE into 8 KiB SLM in VNNI B-tile layout, reused across all heads and 32 Q tokens.
//   - Uses native FP16->FP32 Xe2 XMX DPAS (8 DPAS per head per 8x16 subtile, 10-bit mantissa -> ~1.5e-7 NMSE).
template <ggml_type K_TYPE, bool USE_CONST_W>
static void lightning_indexer_xmx_esimd(
        const char * __restrict__ q, const char * __restrict__ k,
        const int32_t * __restrict__ k_rows,
        const char * __restrict__ w, const char * __restrict__ m,
        float * __restrict__ dst,
        float const_w,
        int64_t n_head, int64_t n_batch, int64_t n_stream, int64_t n_kv,
        int64_t nem3,
        int64_t nbq1, int64_t nbq2, int64_t nbq3,
        int64_t nbk2, int64_t nbk3,
        int64_t nbw1, int64_t nbw3,
        int64_t nbm1, int64_t nbm3,
        int64_t nb1, int64_t nb3,
        bool m_aligned4,
        bool m_is_range,
        queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;
    using half = sycl::half;

    constexpr int BM = 32; // 2 halves of 16 K rows
    constexpr int BN = 32; // 4 quarters of 8 Q tokens
    constexpr int WG = 8;  // tid = iq * 2 + ik (iq in 0..3, ik in 0..1)

    const size_t n_b_tiles  = (size_t) ((n_batch + BN - 1) / BN);
    const size_t n_kv_tiles = (size_t) ((n_kv    + BM - 1) / BM);
    const int64_t dst_s1    = nb1 / (int64_t) sizeof(float);
    const int64_t dst_s3    = nb3 / (int64_t) sizeof(float);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(
                sycl::range<3>((size_t) n_stream, n_b_tiles, n_kv_tiles * (size_t) WG),
                sycl::range<3>(1, 1, (size_t) WG)),
            sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> },
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                // SLM_K:    [2 ik][8 kd][8 p][16 r] uint32_t = 8192 B
                // SLM_LIVE: [8 tid] uint32_t                 =   32 B
                constexpr uint32_t SLM_K    = 0u;
                constexpr uint32_t SLM_LIVE = 8192u;
                slm_init<8256u>();

                const int64_t i_stream = (int64_t) it.get_group(0);
                const int64_t b0       = (int64_t) it.get_group(1) * BN;
                const int64_t kv0      = (int64_t) it.get_group(2) * BM;
                const int     tid      = (int) it.get_local_id(2);
                const int     ik       = tid & 1;   // 0..1 -> 16 K rows
                const int     iq       = tid >> 1;  // 0..3 ->  8 Q tokens

                const int64_t kv_base  = kv0 + (int64_t) ik * 16;
                const bool    full_kv  = (kv_base + 16 <= n_kv);
                const char *  m_stream = m + (i_stream % nem3) * nbm3;

                simd<float, 128> m_f32 = -INFINITY;
                uint32_t my_live = 0u;

                // Step 0: load 8x16 mask tile and check if any entry is live
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    const int64_t ib = b0 + (int64_t) iq * 8 + qq;
                    if (ib < n_batch) {
                        simd<float, 16> mf = -INFINITY;
                        if (m_is_range) {
                            const int32_t * rng = (const int32_t *) (m_stream + ib * nbm1);
                            const int32_t r0 = rng[0];
                            const int32_t r1 = rng[1];
                            simd<int32_t, 16> kvi((int32_t) kv_base, 1);
                            mf.merge(0.0f, (kvi >= r0) & (kvi < r1) & (kvi < (int32_t) n_kv));
                        } else {
                            const half * m_row = (const half *) (m_stream + ib * nbm1);
                            simd<half, 16> mh;
                            if (full_kv && m_aligned4) {
                                simd<uint32_t, 8> mu = block_load<uint32_t, 8>((const uint32_t *) (m_row + kv_base));
                                mh = mu.template bit_cast_view<half>();
                            } else {
                                mh = half(-INFINITY);
                                for (int r = 0; r < 16; ++r) {
                                    if (kv_base + r < n_kv) {
                                        mh[r] = m_row[kv_base + r];
                                    }
                                }
                            }
                            mf = convert<float>(mh);
                        }
                        m_f32.template select<16, 1>(qq * 16) = mf;
                        simd<uint32_t, 16> bits = mf.template bit_cast_view<uint32_t>();
                        simd_mask<16> dead = (bits == 0xFF800000u) | ((bits & 0x7FFFFFFFu) > 0x7F800000u);
                        if (!full_kv) {
                            for (int r = 0; r < 16; ++r) {
                                if (kv_base + r >= n_kv) {
                                    dead[r] = 1;
                                }
                            }
                        }
                        if ((!dead).any()) {
                            my_live = 1u;
                        }
                    }
                }

                slm_scatter<uint32_t, 1>(simd<uint32_t, 1>(SLM_LIVE + (uint32_t) tid * 4u), simd<uint32_t, 1>(my_live));
                barrier();
                simd<uint32_t, 8> live_all = slm_block_load<uint32_t, 8>(SLM_LIVE);
                if (reduce<uint32_t>(live_all, std::plus<>{}) == 0u) {
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) {
                        const int64_t ib = b0 + (int64_t) iq * 8 + qq;
                        if (ib < n_batch) {
                            float * dst_row = dst + ib * dst_s1 + i_stream * dst_s3 + kv_base;
                            simd<float, 16> mf = m_f32.template select<16, 1>(qq * 16);
                            if (full_kv) {
                                block_store<float, 16>(dst_row, mf);
                            } else {
                                for (int r = 0; r < 16; ++r) {
                                    if (kv_base + r < n_kv) {
                                        dst_row[r] = mf[r];
                                    }
                                }
                            }
                        }
                    }
                    return;
                }

                // Step 1: Load BM=32 K rows x 128 dims into SLM_K in VNNI B-tile layout
                // Each thread loads 4 K rows: kv_base + iq*4 + {0,1,2,3}
                simd<uint32_t, 64> u_rows[4];
#pragma unroll
                for (int rl = 0; rl < 4; ++rl) {
                    const int64_t i_kv = kv_base + (int64_t) iq * 4 + rl;
                    if (i_kv < n_kv) {
                        const int64_t k_idx  = k_rows ? (int64_t) k_rows[i_kv] : i_kv;
                        const char *  k_base = k + k_idx * nbk2 + i_stream * nbk3;
                        u_rows[rl] = li_esimd_load_k_row_u32<K_TYPE>(k_base);
                    } else {
                        u_rows[rl] = 0u;
                    }
                }

#pragma unroll
                for (int kd = 0; kd < 8; ++kd) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const int idx = kd * 8 + p;
                        simd<uint32_t, 4> col4;
                        col4[0] = u_rows[0][idx];
                        col4[1] = u_rows[1][idx];
                        col4[2] = u_rows[2][idx];
                        col4[3] = u_rows[3][idx];
                        const uint32_t slm_off = SLM_K + (uint32_t) (((ik * 8 + kd) * 8 + p) * 64 + iq * 16);
                        slm_block_store<uint32_t, 4>(slm_off, col4);
                    }
                }
                barrier();

                // Step 2: Accumulate scores over all heads via Xe2 XMX DPAS
                simd<float, 128> score = 0.0f;
                if (my_live != 0u) {
                    const char * q_stream = q + i_stream * nbq3;
                    const char * w_stream = USE_CONST_W ? nullptr : (w + i_stream * nbw3);
                    int64_t q_ib[8];
#pragma unroll
                    for (int qq = 0; qq < 8; ++qq) {
                        const int64_t ib = b0 + (int64_t) iq * 8 + qq;
                        q_ib[qq] = (ib < n_batch) ? ib : (n_batch - 1);
                    }

                    for (int64_t h = 0; h < n_head; ++h) {
                        const int64_t h_off = h * nbq1;
                        simd<float, 128> dot = 0.0f;
#pragma unroll
                        for (int kd = 0; kd < 8; ++kd) {
                            simd<half, 128> A;
#pragma unroll
                            for (int qq = 0; qq < 8; ++qq) {
                                const float * qp = (const float *) (q_stream + q_ib[qq] * nbq2 + h_off) + kd * 16;
                                A.template select<16, 1>(qq * 16) = convert<half>(block_load<float, 16>(qp));
                            }
                            simd<half, 256> B = slm_block_load<half, 256>(SLM_K + (uint32_t) ((ik * 8 + kd) * 512));
                            dot = xmx::dpas<8, 8, float, float>(dot, B, A);
                        }
                        dot.merge(0.0f, dot < 0.0f);
#pragma unroll
                        for (int qq = 0; qq < 8; ++qq) {
                            const float wh = USE_CONST_W ? const_w : ((const float *) (w_stream + q_ib[qq] * nbw1))[h];
                            score.template select<16, 1>(qq * 16) += dot.template select<16, 1>(qq * 16) * wh;
                        }
                    }
                }

                // Step 3: Masked writeback to dst
#pragma unroll
                for (int qq = 0; qq < 8; ++qq) {
                    const int64_t ib = b0 + (int64_t) iq * 8 + qq;
                    if (ib < n_batch) {
                        simd<float, 16> mf   = m_f32.template select<16, 1>(qq * 16);
                        simd<uint32_t, 16> bits = mf.template bit_cast_view<uint32_t>();
                        simd_mask<16> dead = (bits == 0xFF800000u) | ((bits & 0x7FFFFFFFu) > 0x7F800000u);
                        simd<float, 16> out  = score.template select<16, 1>(qq * 16) + mf;
                        out.merge(mf, dead);
                        float * dst_row = dst + ib * dst_s1 + i_stream * dst_s3 + kv_base;
                        if (full_kv) {
                            block_store<float, 16>(dst_row, out);
                        } else {
                            for (int r = 0; r < 16; ++r) {
                                if (kv_base + r < n_kv) {
                                    dst_row[r] = out[r];
                                }
                            }
                        }
                    }
                }
            });
    });
}
#endif // GGML_SYCL_LI_HAS_XMX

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
    GGML_ASSERT(  m->type == GGML_TYPE_F16 || m->type == GGML_TYPE_I32);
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
    const bool    m_is_range = (m->type == GGML_TYPE_I32);
    const size_t  nbk2     = k_override ? k_override->nb[1] : dst->src[1]->nb[2];
    const size_t  nbk3     = k_override ? 0 : dst->src[1]->nb[3];

    GGML_ASSERT(n_embd == WARP_SIZE * 8);

    const char *    wp  = use_const_w ? nullptr : (const char *) w->data;
    const int32_t * krp = k_rows ? (const int32_t *) k_rows->data : nullptr;

    static const int li_multibatch = ggml_sycl_get_env("GGML_SYCL_LI_MULTIBATCH", 1);
    static const int li_vec        = ggml_sycl_get_env("GGML_SYCL_LI_VEC", 1);
    // 0 = auto (ESIMD XMX + VEC), 1 = force ESIMD XMX + VEC, 2 = force upstream #31313 XMX + VEC (when non-fused F32/F16/BF16)
    static const int li_impl       = ggml_sycl_get_env("GGML_SYCL_LI_IMPL", 0);

    const bool q_aligned16 = ((((uintptr_t) q->data) & 15) == 0) &&
                             ((nbq1 & 15) == 0) && ((nbq2 & 15) == 0) && ((nbq3 & 15) == 0);
    const bool k_aligned16 = ((((uintptr_t) k->data) & 15) == 0) &&
                             ((nbk2 & 15) == 0) && ((nbk3 & 15) == 0);
    const bool k_aligned4  = ((((uintptr_t) k->data) & 3) == 0) &&
                             ((nbk2 & 3) == 0) && ((nbk3 & 3) == 0);
    const bool k_aligned2  = ((((uintptr_t) k->data) & 1) == 0) &&
                             ((nbk2 & 1) == 0) && ((nbk3 & 1) == 0);
    const int64_t max_index = INT32_MAX - 128;
    const bool small_shape  = n_head > 0 && n_batch > 0 && n_stream > 0 && n_kv > 0 && nem3 > 0 &&
                              n_head <= max_index && n_batch <= max_index && n_stream <= max_index &&
                              n_kv <= max_index && nem3 <= max_index;

    // Optional upstream #31313 joint_matrix XMX path for A/B comparison (non-fused F32/F16/BF16)
    if (li_impl == 2 && g_ggml_sycl_lightning_indexer && !use_const_w && !k_override &&
        q_aligned16 && k_aligned16 && small_shape && n_batch >= 8) {
        const int type_bit = k->type == GGML_TYPE_F32  ? GGML_SYCL_LIGHTNING_INDEXER_XMX_F32 :
                             k->type == GGML_TYPE_F16  ? GGML_SYCL_LIGHTNING_INDEXER_XMX_F16 :
                             k->type == GGML_TYPE_BF16 ? GGML_SYCL_LIGHTNING_INDEXER_XMX_BF16 : 0;
        const int xmx_combo = (g_ggml_sycl_lightning_indexer_xmx_types & type_bit) &&
                              g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 ?
            xmx_pick_combo(ctx.stream(), GGML_TYPE_F32, k->type, GGML_PREC_UNDEFINED, g_ggml_sycl_lightning_indexer_xmx_shapes,
                           LI_XMX_PREFER) : -1;
        bool launched = false;
        switch (k->type) {
            case GGML_TYPE_F32:  launched = lightning_indexer_upstream_xmx_sycl<float>(ctx, dst, xmx_combo); break;
            case GGML_TYPE_F16:  launched = lightning_indexer_upstream_xmx_sycl<sycl::half>(ctx, dst, xmx_combo); break;
            case GGML_TYPE_BF16: launched = lightning_indexer_upstream_xmx_sycl<sycl::ext::oneapi::bfloat16>(ctx, dst, xmx_combo); break;
            default: break;
        }
        if (launched) {
            return;
        }
    }

    auto launch = [&](auto type_tag) {
        constexpr ggml_type KT = decltype(type_tag)::value;
        auto dispatch_w = [&](auto const_w_tag) {
            constexpr bool CW = decltype(const_w_tag)::value;
            const float cw = CW ? const_w : 0.0f;
#ifdef GGML_SYCL_LI_HAS_XMX
            static const int li_xmx           = ggml_sycl_get_env("GGML_SYCL_LI_XMX", 1);
            static const int li_xmx_min_batch = ggml_sycl_get_env("GGML_SYCL_LI_XMX_MIN_BATCH", 16);
            static const int li_xmx_bt8_min   = ggml_sycl_get_env("GGML_SYCL_LI_XMX_BT8_MIN", 4);
            if constexpr (KT == GGML_TYPE_Q8_0 || KT == GGML_TYPE_F16 || KT == GGML_TYPE_BF16 || KT == GGML_TYPE_F32) {
                const bool m_aligned4 = ((((uintptr_t) m->data) & 3) == 0) && ((nbm1 & 3) == 0) && ((nbm3 & 3) == 0);
                if (li_xmx && g_ggml_sycl_lightning_indexer && li_impl != 2 &&
                    g_ggml_sycl_enable_esimd && g_ggml_sycl_enable_xmx_esimd &&
                    ggml_sycl_xmx_enabled(ctx.device) &&
                    n_embd == 128 && q_aligned16 && k_aligned4) {
                    if (n_batch >= li_xmx_min_batch) {
                        lightning_indexer_xmx_esimd<KT, CW>(
                            (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                            cw, n_head, n_batch, n_stream, n_kv, nem3,
                            nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, m_aligned4, m_is_range, ctx.stream());
                        return;
                    }
                    if (n_batch >= li_xmx_bt8_min) {
                        lightning_indexer_xmx_esimd_bt8<KT, CW>(
                            (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                            cw, n_head, n_batch, n_stream, n_kv, nem3,
                            nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, m_aligned4, m_is_range, ctx.stream());
                        return;
                    }
                }
            }
#endif
            // Vectorized 8-keys-per-SG kernel for small batches (especially T=1 single-token decode)
            if constexpr (KT == GGML_TYPE_F32 || KT == GGML_TYPE_F16 || KT == GGML_TYPE_BF16 || KT == GGML_TYPE_Q8_0) {
                const bool k_vec_ok = (KT == GGML_TYPE_Q8_0) ? k_aligned2 : k_aligned16;
                if (li_vec && g_ggml_sycl_lightning_indexer && q_aligned16 && k_vec_ok && small_shape &&
                    (n_batch == 1 || li_impl == 2)) {
                    if (lightning_indexer_vec_sycl<KT, CW>(
                            (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (char *) dst->data,
                            cw, (int) n_head, (int) n_batch, (int) n_stream, (int) n_kv, (int) nem3,
                            nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, m_is_range, ctx.stream())) {
                        return;
                    }
                }
            }

            if (li_multibatch && n_batch >= 5) {
                lightning_indexer_f32_sycl_tiled<KT, CW, 8>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, m_is_range, ctx.stream());
            } else if (li_multibatch && n_batch >= 2) {
                lightning_indexer_f32_sycl_tiled<KT, CW, 4>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, m_is_range, ctx.stream());
            } else {
                lightning_indexer_f32_sycl_impl<KT, CW>(
                    (const char *) q->data, (const char *) k->data, krp, wp, (const char *) m->data, (float *) dst->data,
                    cw, n_embd, n_head, n_batch, n_stream, n_kv, nem3,
                    nbq1, nbq2, nbq3, nbk2, nbk3, nbw1, nbw3, nbm1, nbm3, nb1, nb3, k->type, m_is_range, ctx.stream());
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
        case GGML_TYPE_BF16: launch(std::integral_constant<ggml_type, GGML_TYPE_BF16>{}); break;
        case GGML_TYPE_Q8_0:
            if (q_aligned16 && k_aligned2) {
                launch(std::integral_constant<ggml_type, GGML_TYPE_Q8_0>{});
            } else {
                launch(std::integral_constant<ggml_type, GGML_TYPE_COUNT>{});
            }
            break;
        default: launch(std::integral_constant<ggml_type, GGML_TYPE_COUNT>{}); break;
    }
}
