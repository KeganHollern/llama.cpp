#include "ggml-impl.h"
#include "dsv4-hc.hpp"
#include "ggml-sycl/presets.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

#if defined(__INTEL_LLVM_COMPILER) && defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_HAS_BF16)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/oneapi/bfloat16.hpp>
#define GGML_SYCL_HC_HAS_BF16_XMX 1
#endif

static constexpr int DSV4_HC = 4;

static int hc_fusion_mask() {
    static const int fuse_hc = ggml_sycl_get_env("GGML_SYCL_FUSE_HC", 7);
    if (!g_ggml_sycl_enable_fusion) return 0;
    return fuse_hc;
}
static bool hc_fusion_enabled() { return hc_fusion_mask() != 0; }

static size_t hc_tensor_span_bytes(const ggml_tensor * t) {
    size_t max_off = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1) {
            max_off += (size_t) (t->ne[d] - 1) * t->nb[d];
        }
    }
    return max_off + ggml_type_size(t->type);
}

static bool hc_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + hc_tensor_span_bytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + hc_tensor_span_bytes(b);
    return a0 < b1 && b0 < a1;
}

// tunable: one work-item per (embedding element, token)
static constexpr int dsv4_hc_pre_block_size = 256;

// gated: the weight is a per-element gate [n_embd, hc, n_tokens] passed through a sigmoid.
// otherwise it is one weight per (stream, token).
template <bool gated>
static void dsv4_hc_pre_f32_sycl(
        const float * x, const float * weights, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1, int64_t sx2,
        int64_t sw0, int64_t sw1, int64_t sw2,
        int64_t sd0, int64_t sd1,
        float scale,
        queue_ptr stream) {
    const bool vec4_ok =
        (n_embd % 4 == 0) &&
        (sx0 == 1) && (sd0 == 1) &&
        (sx1 % 4 == 0) && (sx2 % 4 == 0) && (sd1 % 4 == 0) &&
        ((uintptr_t) x % 16 == 0) && ((uintptr_t) dst % 16 == 0) &&
        (!gated || ((sw0 == 1) && (sw1 % 4 == 0) && (sw2 % 4 == 0) && ((uintptr_t) weights % 16 == 0)));

    if (vec4_ok) {
        const int64_t n4    = n_embd / 4;
        const int64_t nr4   = n4 * n_tokens;
        const int64_t sx1_4 = sx1 / 4;
        const int64_t sx2_4 = sx2 / 4;
        const int64_t sw1_4 = sw1 / 4;
        const int64_t sw2_4 = sw2 / 4;
        const int64_t sd1_4 = sd1 / 4;
        const int64_t num_blocks = (nr4 + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;

        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        const sycl::float4 * w4 = reinterpret_cast<const sycl::float4 *>(weights);
        sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_blocks * dsv4_hc_pre_block_size),
                              sycl::range<1>(dsv4_hc_pre_block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t ir = item.get_global_id(0);
                if (ir >= nr4) {
                    return;
                }
                const int64_t i4 = ir % n4;
                const int64_t it = ir / n4;

                sycl::float4 sum(0.0f);
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const sycl::float4 xv = x4[i4 + ih * sx1_4 + it * sx2_4];
                    if constexpr (gated) {
                        const sycl::float4 gv = w4[i4 + ih * sw1_4 + it * sw2_4];
                        const sycl::float4 wv(
                            1.0f / (1.0f + sycl::exp(-gv.x())),
                            1.0f / (1.0f + sycl::exp(-gv.y())),
                            1.0f / (1.0f + sycl::exp(-gv.z())),
                            1.0f / (1.0f + sycl::exp(-gv.w())));
                        sum += xv * wv;
                    } else {
                        const float wv = weights[ih * sw0 + it * sw1];
                        sum += xv * wv;
                    }
                }
                d4[i4 + it * sd1_4] = sum * scale;
            });
        return;
    }

    const int64_t nr = n_embd * n_tokens;
    const int64_t num_blocks = (nr + dsv4_hc_pre_block_size - 1) / dsv4_hc_pre_block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * dsv4_hc_pre_block_size),
                          sycl::range<1>(dsv4_hc_pre_block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = item.get_global_id(0);
            if (ir >= nr) {
                return;
            }

            const int64_t i0 = ir % n_embd;
            const int64_t it = ir / n_embd;

            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
                float wv;
                if constexpr (gated) {
                    const float gv = weights[i0*sw0 + ih*sw1 + it*sw2];
                    wv = 1.0f / (1.0f + sycl::exp(-gv));
                } else {
                    wv = weights[ih*sw0 + it*sw1];
                }
                sum += xv * wv;
            }

            dst[i0*sd0 + it*sd1] = scale * sum;
        });
}

static void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static void dsv4_hc_comb_f32_sycl(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter,
        queue_ptr stream) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t block_size = 256;
    const int64_t num_blocks = (n_tokens + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item_ct1) {
            const int64_t it = item_ct1.get_global_id(0);

            if (it >= n_tokens) {
                return;
            }

            const float scale_comb = scale[2*ss0];
            float comb[DSV4_HC*DSV4_HC];

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                float max = -INFINITY;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
                    comb[idx] = v;
                    max = fmaxf(max, v);
                }

                float sum = 0.0f;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    const float v = expf(comb[idx] - max);
                    comb[idx] = v;
                    sum += v;
                }

                const float inv_sum = 1.0f / sum;
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    comb[idx] = comb[idx] * inv_sum + eps;
                }
            }

            dsv4_hc_comb_norm_cols(comb, eps);
            for (int32_t i = 1; i < n_iter; ++i) {
                dsv4_hc_comb_norm_rows(comb, eps);
                dsv4_hc_comb_norm_cols(comb, eps);
            }

            for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
                for (int idst = 0; idst < DSV4_HC; ++idst) {
                    const int idx = idst + DSV4_HC*isrc;
                    dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
                }
            }
        });
}

// tunable: one work-item per (embedding element, stream, token)
static constexpr int dsv4_hc_post_block_size = 256;

// comb == nullptr is identity mixing: each destination stream keeps its own residual
// instead of summing across the streams.
// gated_post == true applies scale_out * sigmoid(scale_in * post) on the fly.
template <bool has_comb, bool gated_post>
static void dsv4_hc_post_f32_sycl(
        const float * x, const float * residual, const float * post, const float * comb, float * dst,
        int64_t n_embd, int64_t hc, int64_t n_tokens,
        int64_t sx0, int64_t sx1,
        int64_t sr0, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sc0, int64_t sc1, int64_t sc2,
        int64_t sd0, int64_t sd1, int64_t sd2,
        float scale_in, float scale_out,
        queue_ptr stream) {
    const bool vec4_ok =
        (n_embd % 4 == 0) && (hc <= 8) &&
        (sx0 == 1) && (sr0 == 1) && (sd0 == 1) &&
        (sx1 % 4 == 0) && (sr1 % 4 == 0) && (sr2 % 4 == 0) &&
        (sd1 % 4 == 0) && (sd2 % 4 == 0) &&
        ((uintptr_t) x % 16 == 0) && ((uintptr_t) residual % 16 == 0) && ((uintptr_t) dst % 16 == 0);

    if (vec4_ok) {
        const int64_t n4    = n_embd / 4;
        const int64_t nr4   = n4 * n_tokens;
        const int64_t sx1_4 = sx1 / 4;
        const int64_t sr1_4 = sr1 / 4;
        const int64_t sr2_4 = sr2 / 4;
        const int64_t sd1_4 = sd1 / 4;
        const int64_t sd2_4 = sd2 / 4;
        const int64_t num_blocks = (nr4 + dsv4_hc_post_block_size - 1) / dsv4_hc_post_block_size;

        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        const sycl::float4 * r4 = reinterpret_cast<const sycl::float4 *>(residual);
        sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_blocks * dsv4_hc_post_block_size),
                              sycl::range<1>(dsv4_hc_post_block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t ir = item.get_global_id(0);
                if (ir >= nr4) {
                    return;
                }
                const int64_t i4 = ir % n4;
                const int64_t it = ir / n4;

                // Read x once and reuse across all hc destination streams.
                const sycl::float4 xv = x4[i4 + it * sx1_4];
                if constexpr (has_comb) {
                    sycl::float4 rv[8];
                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                        rv[isrc] = r4[i4 + isrc * sr1_4 + it * sr2_4];
                    }
                    for (int64_t idst = 0; idst < hc; ++idst) {
                        float pv = post[idst * sp0 + it * sp1];
                        if constexpr (gated_post) {
                            pv = scale_out / (1.0f + sycl::exp(-(pv * scale_in)));
                        }
                        sycl::float4 sum = xv * pv;
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            sum += rv[isrc] * comb[idst * sc0 + isrc * sc1 + it * sc2];
                        }
                        d4[i4 + idst * sd1_4 + it * sd2_4] = sum;
                    }
                } else {
                    for (int64_t idst = 0; idst < hc; ++idst) {
                        float pv = post[idst * sp0 + it * sp1];
                        if constexpr (gated_post) {
                            pv = scale_out / (1.0f + sycl::exp(-(pv * scale_in)));
                        }
                        const sycl::float4 rv = r4[i4 + idst * sr1_4 + it * sr2_4];
                        d4[i4 + idst * sd1_4 + it * sd2_4] = xv * pv + rv;
                    }
                }
            });
        return;
    }

    const int64_t nr = n_embd * hc * n_tokens;
    const int64_t block_size = dsv4_hc_post_block_size;
    const int64_t num_blocks = (nr + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t ir = item.get_global_id(0);
            if (ir >= nr) {
                return;
            }

            const int64_t i0   = ir % n_embd;
            const int64_t idst = (ir / n_embd) % hc;
            const int64_t it   = ir / (n_embd * hc);

            float pv = post[idst*sp0 + it*sp1];
            if constexpr (gated_post) {
                pv = scale_out / (1.0f + sycl::exp(-(pv * scale_in)));
            }
            float sum = x[i0*sx0 + it*sx1] * pv;
            if constexpr (has_comb) {
                for (int64_t isrc = 0; isrc < hc; ++isrc) {
                    sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
                }
            } else {
                sum += residual[i0*sr0 + idst*sr1 + it*sr2];
            }

            dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
        });
}

// Fused [SCALE(scale_in) ->] SIGMOID -> SCALE(scale_out) -> DSV4_HC_POST(identity) -> RMS_NORM -> MUL(w_norm).
// One work-group per (ih, it) row of n_embd elements; holds at most 2 float4s per work-item in registers
// and writes both hc_dst (residual stream) and norm_dst (normed * w_norm) without re-reading hc_dst.
template <bool EMIT_Q8_SOA = false>
static void dsv4_hc_post_gate_rms_norm_mul_f32_sycl(
        const float * x, const float * residual, const float * post, const float * w_norm,
        float * hc_dst, float * norm_dst,
        int n_embd, int hc, int n_tokens, int w_nrows,
        int64_t sx1, int64_t sr1, int64_t sr2,
        int64_t sp0, int64_t sp1,
        int64_t sw1,
        int64_t sh1, int64_t sh2,
        int64_t sd1, int64_t sd2,
        float scale_in, float scale_out, float eps,
        int wg, queue_ptr stream,
        void * q8_out = nullptr, int kx_q8 = 0, int kx_padded_q8 = 0) {
    const int n4 = n_embd / 4;
    const int nwarps = wg / WARP_SIZE;
    const sycl::range<3> global_dims(1, (size_t) n_tokens, (size_t) hc);
    const sycl::range<3> block_dims(1, 1, (size_t) wg);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(nwarps), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(global_dims * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int it  = (int) item_ct1.get_group(1);
                const int ih  = (int) item_ct1.get_group(2);
                const int tid = (int) item_ct1.get_local_id(2);

                const float p_raw = post[(size_t) ih * sp0 + (size_t) it * sp1];
                const float pw    = scale_out / (1.0f + sycl::exp(-(p_raw * scale_in)));

                const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x + (size_t) it * sx1);
                const sycl::float4 * r4 = reinterpret_cast<const sycl::float4 *>(residual + (size_t) ih * sr1 + (size_t) it * sr2);

                sycl::float4 v[2];
                float tmp = 0.0f;
#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int i = tid + k * wg;
                    if (i < n4) {
                        const sycl::float4 r = x4[i] * pw + r4[i];
                        v[k] = r;
                        tmp += sycl::dot(r, r);
                    }
                }

                tmp = warp_reduce_sum(tmp, item_ct1);
                if (wg > WARP_SIZE) {
                    const auto sub_group = item_ct1.get_sub_group();
                    if (sub_group.get_local_linear_id() == 0) {
                        s_sum[sub_group.get_group_linear_id()] = tmp;
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    const size_t nreduce = ceil_div((size_t) nwarps, (size_t) WARP_SIZE);
                    tmp = 0.0f;
                    for (size_t i = 0; i < nreduce; ++i) {
                        const size_t idx = sub_group.get_local_linear_id() + i * WARP_SIZE;
                        if (idx < (size_t) nwarps) {
                            tmp += s_sum[idx];
                        }
                    }
                    tmp = warp_reduce_sum(tmp, item_ct1);
                }

                const float inv_rms = sycl::rsqrt(tmp / (float) n_embd + eps);

                sycl::float4 *       h4 = reinterpret_cast<sycl::float4 *>(hc_dst   + (size_t) ih * sh1 + (size_t) it * sh2);
                sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(norm_dst + (size_t) ih * sd1 + (size_t) it * sd2);
                const sycl::float4 * w4 = reinterpret_cast<const sycl::float4 *>(w_norm + (size_t) (ih % w_nrows) * sw1);

#pragma unroll
                for (int k = 0; k < 2; ++k) {
                    const int i = tid + k * wg;
                    if (i < n4) {
                        h4[i] = v[k];
                        const sycl::float4 r = (inv_rms * v[k]) * w4[i];
                        d4[i] = r;
                        if constexpr (EMIT_Q8_SOA) {
                            float bsum = r.x() + r.y() + r.z() + r.w();
                            float bmax = sycl::fmax(sycl::fmax(sycl::fabs(r.x()), sycl::fabs(r.y())),
                                                    sycl::fmax(sycl::fabs(r.z()), sycl::fabs(r.w())));
                            const auto sg = item_ct1.get_sub_group();
                            bsum += sycl::permute_group_by_xor(sg, bsum, 1);
                            bsum += sycl::permute_group_by_xor(sg, bsum, 2);
                            bsum += sycl::permute_group_by_xor(sg, bsum, 4);
                            bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 1));
                            bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 2));
                            bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 4));
                            const float qd = (bmax == 0.0f) ? 1.0f : (bmax / 127.0f);
                            const sycl::vec<int8_t, 4> q4(
                                (int8_t) sycl::round(r.x() / qd),
                                (int8_t) sycl::round(r.y() / qd),
                                (int8_t) sycl::round(r.z() / qd),
                                (int8_t) sycl::round(r.w() / qd));
                            const float  d_out   = (bmax == 0.0f) ? 0.0f : qd;
                            const int    b_glob  = ih * (n_embd / QK8_1) + (i >> 3);
                            const int    off     = (i & 7) << 2;
                            const size_t row_off = (size_t) it * (size_t) (kx_padded_q8 / QK8_1) * sizeof(block_q8_1);
                            char *       rptr    = (char *) q8_out + row_off;
                            *reinterpret_cast<sycl::vec<int8_t, 4> *>(rptr + (size_t) b_glob * QK8_1 + off) = q4;
                            if ((i & 7) == 0) {
                                *reinterpret_cast<sycl::half2 *>(rptr + (size_t) kx_q8 + (size_t) b_glob * sizeof(sycl::half2)) =
                                    sycl::half2(sycl::half(d_out), sycl::half(bsum));
                            }
                        }
                    }
                }
            });
    });
}

// Fused SCALE(scale) [+ VIEW(col_off, view_ne0)] + SILU.
static void hc_scale_view_silu_f32_sycl(
        const float * src, float * scale_dst, float * silu_dst,
        int64_t ne0, int64_t ne1, int64_t view_col_off, int64_t view_ne0,
        float scale, bool write_scale, queue_ptr stream) {
    const int64_t total = ne0 * ne1;
    constexpr int64_t block_size = 256;
    const int64_t num_blocks = (total + block_size - 1) / block_size;

    if (!write_scale) {
        // Direct SCALE -> SILU (no intermediate write needed)
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t idx = item.get_global_id(0);
                if (idx >= total) {
                    return;
                }
                const float v = src[idx] * scale;
                silu_dst[idx] = v / (1.0f + sycl::exp(-v));
            });
        return;
    }

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks * block_size), sycl::range<1>(block_size)),
        [=](sycl::nd_item<1> item) {
            const int64_t idx = item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int64_t col = idx % ne0;
            const int64_t row = idx / ne0;
            const float v = src[idx] * scale;
            scale_dst[idx] = v;
            if (col >= view_col_off && col < view_col_off + view_ne0) {
                silu_dst[(col - view_col_off) + row * view_ne0] = v / (1.0f + sycl::exp(-v));
            }
        });
}

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    queue_ptr stream = ctx.stream();

    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
        dsv4_hc_pre_f32_sycl<true>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        dsv4_hc_pre_f32_sycl<false>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
                nbw0 / sizeof(float), nbw1 / sizeof(float), /*sw2=*/ 0,
                nbd0 / sizeof(float), nbd1 / sizeof(float),
                scale, stream);
    }
}

void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    queue_ptr stream = ctx.stream();

    dsv4_hc_comb_f32_sycl(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter, stream);
}

void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/4);
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * post     = dst->src[2];
    const ggml_tensor * comb     = dst->src[3];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    size_t nbc0 = 0;
    size_t nbc1 = 0;
    size_t nbc2 = 0;
    if (comb) {
        GGML_ASSERT(comb->type == GGML_TYPE_F32);
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    queue_ptr stream = ctx.stream();

    const auto launch = [&](auto has_comb) {
        dsv4_hc_post_f32_sycl<decltype(has_comb)::value, false>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            1.0f, 1.0f, stream);
    };

    if (comb) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
}

struct hc_post_match {
    int                 skip      = 0;
    bool                with_norm = false;
    const ggml_tensor * post_in   = nullptr;
    ggml_tensor *       hc_post   = nullptr;
    ggml_tensor *       rms_norm  = nullptr;
    ggml_tensor *       mul       = nullptr;
    const ggml_tensor * w_norm    = nullptr;
    float               scale_in  = 1.0f;
    float               scale_out = 1.0f;
    float               eps       = 0.0f;
};

static bool match_hc_post_shape(const ggml_cgraph * cgraph, int node_idx, hc_post_match & m) {
    m = {};
    if ((hc_fusion_mask() & 3) == 0) {
        return false;
    }

    const ggml_tensor * n0 = cgraph->nodes[node_idx];
    const bool has_scale_in = (n0->op == GGML_OP_SCALE);
    const int  off          = has_scale_in ? 1 : 0;

    if (node_idx + off + 2 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * scale_in_node  = has_scale_in ? cgraph->nodes[node_idx] : nullptr;
    const ggml_tensor * sigmoid_node   = cgraph->nodes[node_idx + off];
    const ggml_tensor * scale_out_node = cgraph->nodes[node_idx + off + 1];
    ggml_tensor *       hc_post_node   = cgraph->nodes[node_idx + off + 2];

    if (sigmoid_node->op != GGML_OP_UNARY || ggml_get_unary_op(sigmoid_node) != GGML_UNARY_OP_SIGMOID ||
        scale_out_node->op != GGML_OP_SCALE || hc_post_node->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }

    if (has_scale_in) {
        if (ggml_get_op_params_f32(scale_in_node, 1) != 0.0f ||
            scale_in_node->src[0]->type != GGML_TYPE_F32 ||
            scale_in_node->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(scale_in_node->src[0], scale_out_node)) {
            return false;
        }
        if (sigmoid_node->src[0] != scale_in_node) {
            return false;
        }
    }

    if (ggml_get_op_params_f32(scale_out_node, 1) != 0.0f ||
        sigmoid_node->src[0]->type != GGML_TYPE_F32 ||
        scale_out_node->type != GGML_TYPE_F32 ||
        scale_out_node->src[0] != sigmoid_node ||
        hc_post_node->src[2] != scale_out_node ||
        !ggml_are_same_shape(sigmoid_node->src[0], scale_out_node)) {
        return false;
    }

    const ggml_tensor * post_in  = has_scale_in ? scale_in_node->src[0] : sigmoid_node->src[0];
    const ggml_tensor * x        = hc_post_node->src[0];
    const ggml_tensor * residual = hc_post_node->src[1];
    const ggml_tensor * comb     = hc_post_node->src[3];

    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 ||
        post_in->type != GGML_TYPE_F32 || hc_post_node->type != GGML_TYPE_F32) {
        return false;
    }
    if (comb != nullptr && comb->type != GGML_TYPE_F32) {
        return false;
    }
    if (post_in->nb[0] % sizeof(float) != 0 || post_in->nb[1] % sizeof(float) != 0) {
        return false;
    }

    const float scale_in  = has_scale_in ? ggml_get_op_params_f32(scale_in_node, 0) : 1.0f;
    const float scale_out = ggml_get_op_params_f32(scale_out_node, 0);

    // Try extended fusion with trailing RMS_NORM + MUL (identity comb only)
    if ((hc_fusion_mask() & 2) && comb == nullptr && node_idx + off + 4 < cgraph->n_nodes) {
        ggml_tensor * rms_node = cgraph->nodes[node_idx + off + 3];
        ggml_tensor * mul_node = cgraph->nodes[node_idx + off + 4];
        if (rms_node->op == GGML_OP_RMS_NORM && mul_node->op == GGML_OP_MUL &&
            rms_node->src[0] == hc_post_node &&
            (mul_node->src[0] == rms_node || mul_node->src[1] == rms_node)) {
            const ggml_tensor * w_norm = (mul_node->src[0] == rms_node) ? mul_node->src[1] : mul_node->src[0];
            float eps = 0.0f;
            std::memcpy(&eps, rms_node->op_params, sizeof(float));

            const int64_t n_embd   = x->ne[0];
            const int64_t hc       = residual->ne[1];
            const int64_t n_tokens = x->ne[1];

            const bool shapes_ok =
                (eps >= 0.0f) &&
                (rms_node->type == GGML_TYPE_F32) &&
                (mul_node->type == GGML_TYPE_F32) &&
                (w_norm->type == GGML_TYPE_F32) &&
                (hc_post_node->ne[0] == n_embd && hc_post_node->ne[1] == hc &&
                 hc_post_node->ne[2] == n_tokens && hc_post_node->ne[3] == 1) &&
                ggml_are_same_shape(hc_post_node, mul_node) &&
                (w_norm->ne[0] == n_embd && (w_norm->ne[1] == hc || w_norm->ne[1] == 1) &&
                 w_norm->ne[2] == 1 && w_norm->ne[3] == 1) &&
                (n_embd % 4 == 0 && n_embd >= 4 * WARP_SIZE) &&
                ggml_is_contiguous(x) && ggml_is_contiguous(residual) &&
                ggml_is_contiguous(hc_post_node) && ggml_is_contiguous(mul_node) &&
                ggml_is_contiguous(w_norm);

            if (shapes_ok) {
                const bool sub_ok = has_scale_in
                    ? ggml_can_fuse_subgraph(cgraph, node_idx,
                          { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                          { node_idx + 3, node_idx + 5 })
                    : ggml_can_fuse_subgraph(cgraph, node_idx,
                          { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
                          { node_idx + 2, node_idx + 4 });
                if (sub_ok) {
                    m.skip      = off + 4;
                    m.with_norm = true;
                    m.post_in   = post_in;
                    m.hc_post   = hc_post_node;
                    m.rms_norm  = rms_node;
                    m.mul       = mul_node;
                    m.w_norm    = w_norm;
                    m.scale_in  = scale_in;
                    m.scale_out = scale_out;
                    m.eps       = eps;
                    return true;
                }
            }
        }
    }

    // Fallback: [SCALE] -> SIGMOID -> SCALE -> DSV4_HC_POST
    const bool sub_ok = has_scale_in
        ? ggml_can_fuse_subgraph(cgraph, node_idx,
              { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST },
              { node_idx + 3 })
        : ggml_can_fuse_subgraph(cgraph, node_idx,
              { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST },
              { node_idx + 2 });
    if (!sub_ok) {
        return false;
    }

    m.skip      = off + 2;
    m.with_norm = false;
    m.post_in   = post_in;
    m.hc_post   = hc_post_node;
    m.scale_in  = scale_in;
    m.scale_out = scale_out;
    return true;
}

int ggml_sycl_try_fuse_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx,
                               bool allow_q8_emit, const void ** out_q8_keep_ptr) {
    hc_post_match m;
    if (!match_hc_post_shape(cgraph, node_idx, m)) {
        return 0;
    }

    const ggml_tensor * x        = m.hc_post->src[0];
    const ggml_tensor * residual = m.hc_post->src[1];
    const ggml_tensor * comb     = m.hc_post->src[3];
    const ggml_tensor * post_in  = m.post_in;

    // Runtime aliasing safety for the 5/6-op path (cross-WG reads of x/post_in must not be clobbered)
    if (m.with_norm) {
        const int64_t n4     = x->ne[0] / 4;
        const int     dev_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];
        const int     max_wg = (n4 <= 1024) ? std::min(512, dev_wg) : dev_wg;
        int wg = WARP_SIZE;
        while (wg * 2 <= max_wg && 2 * wg < n4) {
            wg *= 2;
        }

        const bool ptrs_ok =
            (n4 <= 2 * wg) &&
            ((uintptr_t) x->data % 16 == 0) &&
            ((uintptr_t) residual->data % 16 == 0) &&
            ((uintptr_t) m.w_norm->data % 16 == 0) &&
            ((uintptr_t) m.hc_post->data % 16 == 0) &&
            ((uintptr_t) m.mul->data % 16 == 0);

        const bool alias_bad =
            hc_tensors_overlap(m.hc_post, x) ||
            hc_tensors_overlap(m.hc_post, post_in) ||
            hc_tensors_overlap(m.hc_post, m.w_norm) ||
            hc_tensors_overlap(m.hc_post, m.mul) ||
            (hc_tensors_overlap(m.hc_post, residual) && m.hc_post->data != residual->data) ||
            hc_tensors_overlap(m.mul, x) ||
            hc_tensors_overlap(m.mul, post_in) ||
            hc_tensors_overlap(m.mul, m.w_norm) ||
            (hc_tensors_overlap(m.mul, residual) && m.mul->data != residual->data);

        if (ptrs_ok && !alias_bad) {
            static const int enable_norm_q8  = ggml_sycl_get_env("GGML_SYCL_NORM_Q8", 1);
            static const int enable_q8_cache = ggml_sycl_get_env("GGML_SYCL_Q8_1_CACHE", 1);
            const int64_t n_embd   = x->ne[0];
            const int64_t hc       = residual->ne[1];
            const int64_t n_tokens = x->ne[1];
            const int64_t kx_q8    = hc * n_embd;
            const int64_t kx_pad   = GGML_PAD(kx_q8, MATRIX_ROW_PADDING);
            const size_t  q8_bytes = (size_t) n_tokens * (size_t) kx_pad * sizeof(block_q8_1) / QK8_1;
            const bool    want_q8  =
                enable_norm_q8 && enable_q8_cache && allow_q8_emit &&
                out_q8_keep_ptr != nullptr &&
                n_tokens > 8 && n_tokens <= g_ggml_sycl_xmx_max_cols &&
                (n_embd % 64) == 0 && (n4 % WARP_SIZE) == 0 && (wg % WARP_SIZE) == 0 &&
                (m.mul->nb[1] / sizeof(float)) == (size_t) n_embd &&
                (m.mul->nb[2] / sizeof(float)) == (size_t) kx_q8 &&
                q8_bytes > 0 && q8_bytes <= (16ULL * 1024ULL * 1024ULL);

            void * q8_buf = nullptr;
            if (want_q8) {
                // Only emit Q8_1_SOA if a nearby consumer MUL_MAT reads m.mul as quantized Q8_0
                const int scan_end = std::min(cgraph->n_nodes, node_idx + m.skip + 16);
                bool has_q8_consumer = false;
                for (int k = node_idx + m.skip + 1; k < scan_end; ++k) {
                    const ggml_tensor * cn = cgraph->nodes[k];
                    if (cn->op == GGML_OP_MUL_MAT && cn->src[0]->type == GGML_TYPE_Q8_0) {
                        const ggml_tensor * s1 = cn->src[1];
                        if (s1->data == m.mul->data && s1->ne[0] == kx_q8 && s1->ne[1] == n_tokens) {
                            const auto * ex = static_cast<const ggml_tensor_extra_gpu *>(cn->src[0]->extra);
                            if (ex && ex->optimized_feature.reorder) {
                                has_q8_consumer = true;
                                break;
                            }
                        }
                    }
                }
                if (has_q8_consumer) {
                    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
                    q8_buf = ctx.q8_1_cache.slots[1].ensure_buf(q8_bytes, ctx.stream());
                }
            }

            scope_op_debug_print scope_dbg_print(__func__, m.mul, /*num_src=*/2,
                                                 q8_buf ? " : fused hc_post_gate + rms_norm + mul + q8_1"
                                                        : " : fused hc_post_gate + rms_norm + mul");
            SYCL_CHECK(ggml_sycl_set_device(ctx.device));
            if (q8_buf != nullptr) {
                dsv4_hc_post_gate_rms_norm_mul_f32_sycl<true>(
                    (const float *) x->data,
                    (const float *) residual->data,
                    (const float *) post_in->data,
                    (const float *) m.w_norm->data,
                    (float *) m.hc_post->data,
                    (float *) m.mul->data,
                    (int) n_embd, (int) hc, (int) n_tokens, (int) m.w_norm->ne[1],
                    x->nb[1] / sizeof(float),
                    residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                    post_in->nb[0] / sizeof(float), post_in->nb[1] / sizeof(float),
                    m.w_norm->nb[1] / sizeof(float),
                    m.hc_post->nb[1] / sizeof(float), m.hc_post->nb[2] / sizeof(float),
                    m.mul->nb[1] / sizeof(float), m.mul->nb[2] / sizeof(float),
                    m.scale_in, m.scale_out, m.eps,
                    wg, ctx.stream(), q8_buf, (int) kx_q8, (int) kx_pad);
                auto & slot = ctx.q8_1_cache.slots[1];
                slot.src1_ptr        = m.mul->data;
                slot.src1_bytes      = ggml_nbytes(m.mul);
                slot.ne10            = kx_q8;
                slot.nrows1          = n_tokens;
                slot.padded_col_size = kx_pad;
                slot.valid           = true;
                ctx.q8_1_cache.slots[0].invalidate_if_overlaps(m.mul->data, ggml_nbytes(m.mul));
                *out_q8_keep_ptr     = m.mul->data;
            } else {
                dsv4_hc_post_gate_rms_norm_mul_f32_sycl<false>(
                    (const float *) x->data,
                    (const float *) residual->data,
                    (const float *) post_in->data,
                    (const float *) m.w_norm->data,
                    (float *) m.hc_post->data,
                    (float *) m.mul->data,
                    (int) n_embd, (int) hc, (int) n_tokens, (int) m.w_norm->ne[1],
                    x->nb[1] / sizeof(float),
                    residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                    post_in->nb[0] / sizeof(float), post_in->nb[1] / sizeof(float),
                    m.w_norm->nb[1] / sizeof(float),
                    m.hc_post->nb[1] / sizeof(float), m.hc_post->nb[2] / sizeof(float),
                    m.mul->nb[1] / sizeof(float), m.mul->nb[2] / sizeof(float),
                    m.scale_in, m.scale_out, m.eps,
                    wg, ctx.stream());
            }
            return m.skip;
        }
        // Downgrade cleanly to the 3/4-op hc_post_gate path (skip drops by 2)
        m.with_norm = false;
        m.skip -= 2;
    }

    // Aliasing check for 3/4-op hc_post_gate: hc_post must not clobber post_in or x
    if (hc_tensors_overlap(m.hc_post, post_in) || hc_tensors_overlap(m.hc_post, x) ||
        (comb != nullptr && hc_tensors_overlap(m.hc_post, comb)) ||
        (hc_tensors_overlap(m.hc_post, residual) && (comb != nullptr || m.hc_post->data != residual->data))) {
        return 0;
    }

    scope_op_debug_print scope_dbg_print(__func__, m.hc_post, /*num_src=*/4, " : fused hc_post_gate");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_TENSOR_LOCALS(size_t, nbx, x,         nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual,  nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post_in,   nb);
    GGML_TENSOR_LOCALS(size_t, nbd, m.hc_post, nb);

    size_t nbc0 = 0, nbc1 = 0, nbc2 = 0;
    if (comb) {
        nbc0 = comb->nb[0];
        nbc1 = comb->nb[1];
        nbc2 = comb->nb[2];
    }

    const auto launch = [&](auto has_comb_t) {
        dsv4_hc_post_f32_sycl<decltype(has_comb_t)::value, true>(
            (const float *) x->data, (const float *) residual->data,
            (const float *) post_in->data, comb ? (const float *) comb->data : nullptr,
            (float *) m.hc_post->data,
            x->ne[0], residual->ne[1], x->ne[1],
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            m.scale_in, m.scale_out, ctx.stream());
    };
    if (comb) {
        launch(std::true_type{});
    } else {
        launch(std::false_type{});
    }
    return m.skip;
}

struct hc_scale_silu_match {
    int           skip         = 0;
    bool          has_view     = false;
    ggml_tensor * scale_node   = nullptr;
    ggml_tensor * silu_node    = nullptr;
    int64_t       view_col_off = 0;
    int64_t       view_ne0     = 0;
    float         scale        = 1.0f;
};

static bool match_hc_scale_silu_shape(const ggml_cgraph * cgraph, int node_idx, hc_scale_silu_match & m) {
    m = {};
    if ((hc_fusion_mask() & 4) == 0) {
        return false;
    }

    ggml_tensor * scale_node = cgraph->nodes[node_idx];
    if (scale_node->op != GGML_OP_SCALE ||
        scale_node->type != GGML_TYPE_F32 ||
        scale_node->src[0]->type != GGML_TYPE_F32 ||
        ggml_get_op_params_f32(scale_node, 1) != 0.0f ||
        !ggml_is_contiguous(scale_node->src[0]) ||
        !ggml_is_contiguous(scale_node)) {
        return false;
    }

    const float scale = ggml_get_op_params_f32(scale_node, 0);

    // Case A: SCALE -> VIEW -> SILU (Qwen4 build_hc_mix lo_inject split)
    if (node_idx + 2 < cgraph->n_nodes &&
        cgraph->nodes[node_idx + 1]->op == GGML_OP_VIEW &&
        cgraph->nodes[node_idx + 2]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(cgraph->nodes[node_idx + 2]) == GGML_UNARY_OP_SILU) {
        const ggml_tensor * view_node = cgraph->nodes[node_idx + 1];
        ggml_tensor *       silu_node = cgraph->nodes[node_idx + 2];

        if (view_node->view_src == scale_node &&
            silu_node->src[0] == view_node &&
            silu_node->type == GGML_TYPE_F32 &&
            scale_node->ne[2] == 1 && scale_node->ne[3] == 1 &&
            view_node->ne[2] == 1 && view_node->ne[3] == 1 &&
            view_node->ne[1] == scale_node->ne[1] &&
            view_node->nb[0] == sizeof(float) &&
            view_node->nb[1] == scale_node->nb[1] &&
            view_node->view_offs % sizeof(float) == 0 &&
            ggml_is_contiguous(silu_node) &&
            silu_node->ne[0] == view_node->ne[0] &&
            silu_node->ne[1] == view_node->ne[1] &&
            silu_node->ne[2] == 1 && silu_node->ne[3] == 1) {
            const int64_t col_off = (int64_t) (view_node->view_offs / sizeof(float));
            if (col_off >= 0 && col_off + view_node->ne[0] <= scale_node->ne[0] &&
                ggml_can_fuse_subgraph(cgraph, node_idx,
                    { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY },
                    { node_idx, node_idx + 2 })) {
                m.skip         = 2;
                m.has_view     = true;
                m.scale_node   = scale_node;
                m.silu_node    = silu_node;
                m.view_col_off = col_off;
                m.view_ne0     = view_node->ne[0];
                m.scale        = scale;
                return true;
            }
        }
    }

    // Case B: direct SCALE -> SILU (head_mix or standalone scale+silu)
    if (node_idx + 1 < cgraph->n_nodes &&
        cgraph->nodes[node_idx + 1]->op == GGML_OP_UNARY &&
        ggml_get_unary_op(cgraph->nodes[node_idx + 1]) == GGML_UNARY_OP_SILU) {
        ggml_tensor * silu_node = cgraph->nodes[node_idx + 1];
        if (silu_node->src[0] == scale_node &&
            silu_node->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(silu_node) &&
            ggml_nelements(silu_node) == ggml_nelements(scale_node) &&
            ggml_can_fuse_subgraph(cgraph, node_idx,
                { GGML_OP_SCALE, GGML_OP_UNARY },
                { node_idx + 1 })) {
            m.skip       = 1;
            m.has_view   = false;
            m.scale_node = scale_node;
            m.silu_node  = silu_node;
            m.scale      = scale;
            return true;
        }
    }

    return false;
}

int ggml_sycl_try_fuse_hc_scale_silu(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    hc_scale_silu_match m;
    if (!match_hc_scale_silu_shape(cgraph, node_idx, m)) {
        return 0;
    }

    const ggml_tensor * src = m.scale_node->src[0];
    if (m.has_view) {
        if (hc_tensors_overlap(m.scale_node, m.silu_node) ||
            hc_tensors_overlap(m.silu_node, src) ||
            (hc_tensors_overlap(m.scale_node, src) && m.scale_node->data != src->data)) {
            return 0;
        }
        scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/1, " : fused scale + view + silu");
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        hc_scale_view_silu_f32_sycl(
            (const float *) src->data,
            (float *) m.scale_node->data,
            (float *) m.silu_node->data,
            m.scale_node->ne[0], m.scale_node->ne[1],
            m.view_col_off, m.view_ne0,
            m.scale, /*write_scale=*/ true, ctx.stream());
        return m.skip;
    }

    if (hc_tensors_overlap(m.silu_node, src) && m.silu_node->data != src->data) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, m.silu_node, /*num_src=*/1, " : fused scale + silu");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    hc_scale_view_silu_f32_sycl(
        (const float *) src->data,
        nullptr,
        (float *) m.silu_node->data,
        ggml_nelements(m.silu_node), 1,
        0, ggml_nelements(m.silu_node),
        m.scale, /*write_scale=*/ false, ctx.stream());
    return m.skip;
}


// Fused BF16 MUL_MAT(hc_*_up [K, D*hc]) + [0..2 VIEW/RESHAPE] + DSV4_HC_PRE(gated, xn [D, hc, T]) -> dst [D, T]
struct hc_up_pre_match {
    const ggml_tensor * w_up = nullptr;
    const ggml_tensor * lo   = nullptr;
    const ggml_tensor * xn   = nullptr;
    ggml_tensor *       pre  = nullptr;
    float               scale = 1.0f;
    int                 skip  = 0;
};

static bool match_hc_up_pre_shape(const ggml_cgraph * cgraph, int i, hc_up_pre_match & m) {
    static const int fuse_up_pre = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_UP_PRE", 1);
    if (!g_ggml_sycl_enable_fusion || !fuse_up_pre || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_node_get_use_count(cgraph, i) != 1 || mm->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * w_up = mm->src[0];
    const ggml_tensor * lo   = mm->src[1];
    if (!w_up || !lo || w_up->type != GGML_TYPE_BF16 || lo->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w_up) || !ggml_is_contiguous(lo) ||
        w_up->ne[2] != 1 || w_up->ne[3] != 1 || lo->ne[2] != 1 || lo->ne[3] != 1) {
        return false;
    }
    const int64_t K = w_up->ne[0];
    const int64_t M = w_up->ne[1];
    const int64_t T = lo->ne[1];
    static const int fuse_up_pre_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_UP_PRE_XMX", 1);
    static const int xmx_max_t       = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_UP_PRE_XMX_MAX_T", 2048);
    const int64_t max_t =
#ifdef GGML_SYCL_HC_HAS_BF16_XMX
        (fuse_up_pre_xmx && g_ggml_sycl_enable_esimd && g_ggml_sycl_enable_xmx_esimd) ? std::max(8, xmx_max_t) : 4;
#else
        4;
#endif
    if (K < 16 || K > 512 || (K % 16) != 0 || lo->ne[0] != K || T < 1 || T > max_t) {
        return false;
    }

    int j = i + 1;
    const ggml_tensor * gate_t = mm;
    for (int nv = 0; nv < 3 && j < cgraph->n_nodes &&
         (cgraph->nodes[j]->op == GGML_OP_VIEW || cgraph->nodes[j]->op == GGML_OP_RESHAPE); ++nv, ++j) {
        const ggml_tensor * v = cgraph->nodes[j];
        if (v->src[0] == gate_t || v->view_src == gate_t) {
            if ((v->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1 || v->view_offs != 0) {
                return false;
            }
            gate_t = v;
        }
    }
    if (j >= cgraph->n_nodes || cgraph->nodes[j]->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    ggml_tensor * pre = cgraph->nodes[j];
    const bool gated = ggml_get_op_params_i32(pre, 1) != 0;
    if (!gated || pre->src[1] != gate_t || pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre)) {
        return false;
    }
    const ggml_tensor * xn = pre->src[0];
    if (!xn || xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) || xn->ne[3] != 1) {
        return false;
    }
    const int64_t D  = xn->ne[0];
    const int64_t hc = xn->ne[1];
    if (hc < 1 || hc > 8 || M != D * hc || xn->ne[2] != T ||
        pre->ne[0] != D || pre->ne[1] != T || pre->ne[2] != 1 || pre->ne[3] != 1 ||
        gate_t->ne[0] != D || gate_t->ne[1] != hc || gate_t->ne[2] != T || !ggml_is_contiguous(gate_t)) {
        return false;
    }
    if (T > 4 && ((D % 16) != 0 || hc > 4 || K < 32)) {
        return false;
    }

    m.w_up  = w_up;
    m.lo    = lo;
    m.xn    = xn;
    m.pre   = pre;
    m.scale = ggml_get_op_params_f32(pre, 0);
    m.skip  = j - i;
    return true;
}

static inline float bf16_lo_to_f32(uint32_t u) {
    return sycl::bit_cast<float>(u << 16);
}
static inline float bf16_hi_to_f32(uint32_t u) {
    return sycl::bit_cast<float>(u & 0xFFFF0000u);
}

static void bf16_mm_hc_pre_t1_sycl(
        const uint16_t * __restrict__ w_up,
        const float * __restrict__ lo,
        const float * __restrict__ xn,
        float * __restrict__ dst,
        const int D, const int hc, const int K, const float scale,
        queue_ptr stream) {
    constexpr int SG = 16;
    constexpr int SG_PER_WG = 8;
    constexpr int WG = SG * SG_PER_WG;
    const int n_wg = (D + SG_PER_WG - 1) / SG_PER_WG;

    const bool vec4_k256 = (K == 256) && (((uintptr_t) w_up | (uintptr_t) lo) & 15) == 0;
    if (vec4_k256) {
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = item.get_sub_group();
                const int lid = (int) sg.get_local_linear_id();
                const int c   = (int) item.get_group(0) * SG_PER_WG + (int) sg.get_group_linear_id();
                if (c >= D) {
                    return;
                }
                const sycl::float4 * lo4 = reinterpret_cast<const sycl::float4 *>(lo);
                sycl::float4 xv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xv[j] = lo4[j * SG + lid];
                }
                float sum = 0.0f;
                for (int ih = 0; ih < hc; ++ih) {
                    const sycl::uint2 * wr = reinterpret_cast<const sycl::uint2 *>(w_up + (size_t) (c + ih * D) * 256);
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const sycl::uint2 p = wr[j * SG + lid];
                        dot = sycl::fma(bf16_lo_to_f32(p.x()), xv[j].x(), dot);
                        dot = sycl::fma(bf16_hi_to_f32(p.x()), xv[j].y(), dot);
                        dot = sycl::fma(bf16_lo_to_f32(p.y()), xv[j].z(), dot);
                        dot = sycl::fma(bf16_hi_to_f32(p.y()), xv[j].w(), dot);
                    }
                    dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (lid == 0) {
                        sum += xn[c + ih * D] * (1.0f / (1.0f + sycl::exp(-dot)));
                    }
                }
                if (lid == 0) {
                    dst[c] = sum * scale;
                }
            });
        return;
    }

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
            auto sg = item.get_sub_group();
            const int lid = (int) sg.get_local_linear_id();
            const int c   = (int) item.get_group(0) * SG_PER_WG + (int) sg.get_group_linear_id();
            if (c >= D) {
                return;
            }
            float sum = 0.0f;
            for (int ih = 0; ih < hc; ++ih) {
                const uint16_t * wr = w_up + (size_t) (c + ih * D) * K;
                float dot = 0.0f;
                for (int k = lid; k < K; k += SG) {
                    const float wv = sycl::bit_cast<float>((uint32_t) wr[k] << 16);
                    dot = sycl::fma(wv, lo[k], dot);
                }
                dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (lid == 0) {
                    sum += xn[c + ih * D] * (1.0f / (1.0f + sycl::exp(-dot)));
                }
            }
            if (lid == 0) {
                dst[c] = sum * scale;
            }
        });
}

template <int NT>
static void bf16_mm_hc_pre_multi_sycl(
        const uint16_t * __restrict__ w_up,
        const float * __restrict__ lo,
        const float * __restrict__ xn,
        float * __restrict__ dst,
        const int D, const int hc, const int K, const int T, const float scale,
        queue_ptr stream) {
    constexpr int SG = 16;
    constexpr int SG_PER_WG = 8;
    constexpr int WG = SG * SG_PER_WG;
    const int n_wg = (D + SG_PER_WG - 1) / SG_PER_WG;
    const bool vec4_ok = ((K % 64) == 0) && (((uintptr_t) w_up | (uintptr_t) lo) & 15) == 0;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) T * K), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(SG)]] {
                const int tid = (int) item.get_local_id(0);
                const int total_lo = T * K;
                for (int idx = tid; idx < total_lo; idx += WG) {
                    smem[idx] = lo[idx];
                }
                sycl::group_barrier(item.get_group());

                auto sg = item.get_sub_group();
                const int lid = (int) sg.get_local_linear_id();
                const int c   = (int) item.get_group(0) * SG_PER_WG + (int) sg.get_group_linear_id();
                if (c >= D) {
                    return;
                }

                const int t_cnt = (NT > 0) ? NT : T;
                if constexpr (NT > 0) {
                    float sum[NT];
#pragma unroll
                    for (int t = 0; t < NT; ++t) sum[t] = 0.0f;

                    for (int ih = 0; ih < hc; ++ih) {
                        float dot[NT];
#pragma unroll
                        for (int t = 0; t < NT; ++t) dot[t] = 0.0f;

                        if (vec4_ok) {
                            const sycl::uint2 * wr = reinterpret_cast<const sycl::uint2 *>(w_up + (size_t) (c + ih * D) * K);
                            const int n_iter = K / (SG * 4);
                            for (int j = 0; j < n_iter; ++j) {
                                const sycl::uint2 p = wr[j * SG + lid];
                                const float w0 = bf16_lo_to_f32(p.x());
                                const float w1 = bf16_hi_to_f32(p.x());
                                const float w2 = bf16_lo_to_f32(p.y());
                                const float w3 = bf16_hi_to_f32(p.y());
                                const int base_k = (j * SG + lid) * 4;
#pragma unroll
                                for (int t = 0; t < NT; ++t) {
                                    const int off = t * K + base_k;
                                    dot[t] = sycl::fma(w0, smem[off + 0], dot[t]);
                                    dot[t] = sycl::fma(w1, smem[off + 1], dot[t]);
                                    dot[t] = sycl::fma(w2, smem[off + 2], dot[t]);
                                    dot[t] = sycl::fma(w3, smem[off + 3], dot[t]);
                                }
                            }
                        } else {
                            const uint16_t * wr = w_up + (size_t) (c + ih * D) * K;
                            for (int k = lid; k < K; k += SG) {
                                const float wv = sycl::bit_cast<float>((uint32_t) wr[k] << 16);
#pragma unroll
                                for (int t = 0; t < NT; ++t) {
                                    dot[t] = sycl::fma(wv, smem[t * K + k], dot[t]);
                                }
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            const float d = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>());
                            if (lid == 0) {
                                sum[t] += xn[c + ih * D + t * D * hc] * (1.0f / (1.0f + sycl::exp(-d)));
                            }
                        }
                    }
                    if (lid == 0) {
#pragma unroll
                        for (int t = 0; t < NT; ++t) {
                            dst[c + t * D] = sum[t] * scale;
                        }
                    }
                } else {
                    for (int t0 = 0; t0 < t_cnt; t0 += 4) {
                        const int tc = (t_cnt - t0 < 4) ? (t_cnt - t0) : 4;
                        float sum[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                        for (int ih = 0; ih < hc; ++ih) {
                            float dot[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                            if (vec4_ok) {
                                const sycl::uint2 * wr = reinterpret_cast<const sycl::uint2 *>(w_up + (size_t) (c + ih * D) * K);
                                const int n_iter = K / (SG * 4);
                                for (int j = 0; j < n_iter; ++j) {
                                    const sycl::uint2 p = wr[j * SG + lid];
                                    const float w0 = bf16_lo_to_f32(p.x());
                                    const float w1 = bf16_hi_to_f32(p.x());
                                    const float w2 = bf16_lo_to_f32(p.y());
                                    const float w3 = bf16_hi_to_f32(p.y());
                                    const int base_k = (j * SG + lid) * 4;
                                    for (int t = 0; t < tc; ++t) {
                                        const int off = (t0 + t) * K + base_k;
                                        dot[t] = sycl::fma(w0, smem[off + 0], dot[t]);
                                        dot[t] = sycl::fma(w1, smem[off + 1], dot[t]);
                                        dot[t] = sycl::fma(w2, smem[off + 2], dot[t]);
                                        dot[t] = sycl::fma(w3, smem[off + 3], dot[t]);
                                    }
                                }
                            } else {
                                const uint16_t * wr = w_up + (size_t) (c + ih * D) * K;
                                for (int k = lid; k < K; k += SG) {
                                    const float wv = sycl::bit_cast<float>((uint32_t) wr[k] << 16);
                                    for (int t = 0; t < tc; ++t) {
                                        dot[t] = sycl::fma(wv, smem[(t0 + t) * K + k], dot[t]);
                                    }
                                }
                            }
                            for (int t = 0; t < tc; ++t) {
                                const float d = sycl::reduce_over_group(sg, dot[t], sycl::plus<float>());
                                if (lid == 0) {
                                    sum[t] += xn[c + ih * D + (t0 + t) * D * hc] * (1.0f / (1.0f + sycl::exp(-d)));
                                }
                            }
                        }
                        if (lid == 0) {
                            for (int t = 0; t < tc; ++t) {
                                dst[c + (t0 + t) * D] = sum[t] * scale;
                            }
                        }
                    }
                }
            });
    });
}


#ifdef GGML_SYCL_HC_HAS_BF16_XMX
template <int RC, int KS>
static void bf16_xmx_hc_up_pre_launch(
        const uint16_t * w_up, const float * lo, const float * xn, float * dst,
        int D, int hc, int K, int T, float scale, dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16 = sycl::ext::oneapi::bfloat16;

    constexpr int NT = 16;
    const int n_dt = D / NT;
    const int n_k  = K / 16;
    const unsigned pitch = (unsigned) K * 2u - 1u;
    const unsigned h_max = (unsigned) (D * hc) - 1u;
    const int wg = hc * KS;

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<128> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_dt * wg), sycl::range<1>((size_t) wg)),
            props,
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                constexpr uint32_t slot_floats = (uint32_t) (RC * NT);
                constexpr uint32_t slm_bytes   = (uint32_t) (4 * KS * slot_floats * sizeof(float));
                slm_init<slm_bytes>();

                const int dt   = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int h    = lid / KS;
                const int kid  = lid % KS;
                const int d0   = dt * NT;
                const int row0 = h * D + d0;

                simd<float, RC * NT> C = 0.0f;
                for (int kb = kid; kb < n_k; kb += KS) {
                    simd<uint32_t, 128> bu = load_2d<uint32_t, 8, NT, 1, true, false>(
                        (const uint32_t *) w_up, pitch, h_max, pitch, kb * 8, row0);
                    simd<bf16, 256> B = bu.template bit_cast_view<bf16>();

                    simd<float, RC * 16> af;
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        const int col = (c < T) ? c : (T - 1);
                        af.template select<16, 1>(c * 16) = block_load<float, 16>(lo + (size_t) col * K + (size_t) kb * 16);
                    }
                    simd<bf16, RC * 16> A = convert<bf16>(af);
                    C = xmx::dpas<8, RC, float, float>(C, B, A);
                }

                if constexpr (KS > 1) {
                    const uint32_t off = (uint32_t) (lid * slot_floats * sizeof(float));
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        slm_block_store<float, NT>(off + (uint32_t) (c * NT * sizeof(float)), C.template select<NT, 1>(c * NT));
                    }
                    barrier();
                    if (kid == 0) {
                        for (int p = 1; p < KS; ++p) {
                            const uint32_t po = (uint32_t) ((h * KS + p) * slot_floats * sizeof(float));
#pragma unroll
                            for (int c = 0; c < RC; ++c) {
                                C.template select<NT, 1>(c * NT) += slm_block_load<float, NT>(po + (uint32_t) (c * NT * sizeof(float)));
                            }
                        }
#pragma unroll
                        for (int c = 0; c < RC; ++c) {
                            if (c < T) {
                                simd<float, NT> g  = C.template select<NT, 1>(c * NT);
                                simd<float, NT> sv = 1.0f / (1.0f + exp(-g));
                                simd<float, NT> xv = block_load<float, NT>(xn + ((size_t) c * hc + h) * D + d0);
                                slm_block_store<float, NT>((uint32_t) ((h * slot_floats + c * NT) * sizeof(float)), xv * sv);
                            }
                        }
                    }
                    barrier();
                } else {
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        if (c < T) {
                            simd<float, NT> g  = C.template select<NT, 1>(c * NT);
                            simd<float, NT> sv = 1.0f / (1.0f + exp(-g));
                            simd<float, NT> xv = block_load<float, NT>(xn + ((size_t) c * hc + h) * D + d0);
                            slm_block_store<float, NT>((uint32_t) ((h * slot_floats + c * NT) * sizeof(float)), xv * sv);
                        }
                    }
                    barrier();
                }

                if (lid == 0) {
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        if (c < T) {
                            simd<float, NT> sum = slm_block_load<float, NT>((uint32_t) (c * NT * sizeof(float)));
                            for (int hh = 1; hh < hc; ++hh) {
                                sum += slm_block_load<float, NT>((uint32_t) ((hh * slot_floats + c * NT) * sizeof(float)));
                            }
                            block_store<float, NT>(dst + (size_t) c * D + d0, sum * scale);
                        }
                    }
                }
            });
    });
}

// Tiled Xe2 XMX fused BF16 MUL_MAT(w_up, lo) -> DSV4_HC_PRE(xn, gate) for T > 8 (multi-user decode & prefill).
// Processes N_SUB * 8 tokens per work-group (8 for T<=32, 16 for T>32), loading each BF16 weight tile once
// across N_SUB DPAS passes and reducing across hc streams in SLM in parallel across all hc threads.
template <int N_SUB>
struct bf16_xmx_hc_up_pre_tiled_functor {
    const uint16_t * w_up;
    const float *    lo;
    const float *    xn;
    float *          dst;
    int              D;
    int              hc;
    int              K;
    int              T;
    float            scale;
    unsigned         pitch;
    unsigned         h_max;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using namespace sycl::ext::intel::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf16 = sycl::ext::oneapi::bfloat16;

        constexpr int      RC          = 8;
        constexpr int      NT          = 16;
        constexpr int      T_TILE      = N_SUB * RC;
        constexpr uint32_t slm_bytes   = (uint32_t) (4 * T_TILE * NT * sizeof(float));
        constexpr float    NEG_LOG2E   = -1.44269504088896340736f;

        slm_init<slm_bytes>();

        const int dt   = (int) it.get_group(0);
        const int tt   = (int) it.get_group(1);
        const int h    = (int) it.get_local_id(1);
        const int d0   = dt * NT;
        const int t0   = tt * T_TILE;
        const int row0 = h * D + d0;
        const int n_k  = K / 16;

        simd<float, RC * NT> C[N_SUB];
#pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
            C[s] = 0.0f;
        }

        for (int kb = 0; kb < n_k; ++kb) {
            simd<uint32_t, 128> bu = load_2d<uint32_t, 8, NT, 1, true, false>(
                (const uint32_t *) w_up, pitch, h_max, pitch, kb * 8, row0);
            simd<bf16, 256> B = bu.template bit_cast_view<bf16>();

#pragma unroll
            for (int s = 0; s < N_SUB; ++s) {
                simd<float, RC * 16> af;
#pragma unroll
                for (int c = 0; c < RC; ++c) {
                    const int col = t0 + s * RC + c;
                    const int idx = (col < T) ? col : (T - 1);
                    af.template select<16, 1>(c * 16) = block_load<float, 16>(lo + (size_t) idx * K + (size_t) kb * 16);
                }
                simd<bf16, RC * 16> A = convert<bf16>(af);
                C[s] = xmx::dpas<8, RC, float, float>(C[s], B, A);
            }
        }

#pragma unroll
        for (int s = 0; s < N_SUB; ++s) {
#pragma unroll
            for (int c = 0; c < RC; ++c) {
                const int tc  = s * RC + c;
                const int col = t0 + tc;
                if (col < T) {
                    simd<float, NT> g  = C[s].template select<NT, 1>(c * NT);
                    simd<float, NT> sv = 1.0f / (1.0f + exp2(g * NEG_LOG2E));
                    simd<float, NT> xv = block_load<float, NT>(xn + ((size_t) col * hc + h) * D + d0);
                    slm_block_store<float, NT>((uint32_t) (((h * T_TILE + tc) * NT) * sizeof(float)), xv * sv);
                }
            }
        }
        barrier();

        for (int tc = h; tc < T_TILE; tc += hc) {
            const int col = t0 + tc;
            if (col < T) {
                simd<float, NT> sum = slm_block_load<float, NT>((uint32_t) (tc * NT * sizeof(float)));
                for (int hh = 1; hh < hc; ++hh) {
                    sum += slm_block_load<float, NT>((uint32_t) (((hh * T_TILE + tc) * NT) * sizeof(float)));
                }
                block_store<float, NT>(dst + (size_t) col * D + d0, sum * scale);
            }
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> };
    }
};

template <int N_SUB>
static void bf16_xmx_hc_up_pre_tiled_launch(
        const uint16_t * w_up, const float * lo, const float * xn, float * dst,
        int D, int hc, int K, int T, float scale, dpct::queue_ptr stream) {
    constexpr int NT     = 16;
    constexpr int T_TILE = N_SUB * 8;
    const int n_dt = D / NT;
    const int n_tt = (T + T_TILE - 1) / T_TILE;
    const unsigned pitch = (unsigned) K * 2u - 1u;
    const unsigned h_max = (unsigned) (D * hc) - 1u;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_dt, (size_t) n_tt * hc),
                          sycl::range<2>(1, (size_t) hc)),
        bf16_xmx_hc_up_pre_tiled_functor<N_SUB>{
            w_up, lo, xn, dst, D, hc, K, T, scale, pitch, h_max });
}
#endif

int ggml_sycl_try_fuse_hc_up_pre(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    hc_up_pre_match m;
    if (!match_hc_up_pre_shape(cgraph, node_idx, m)) {
        return 0;
    }
    if (!m.w_up->buffer || m.w_up->buffer->buft != ggml_backend_sycl_buffer_type(ctx.device)) {
        return 0;
    }
    if (hc_tensors_overlap(m.pre, m.w_up) || hc_tensors_overlap(m.pre, m.lo) || hc_tensors_overlap(m.pre, m.xn)) {
        return 0;
    }
    scope_op_debug_print scope_dbg_print(__func__, m.pre, /*num_src=*/3, " : fused bf16_hc_up_pre");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const int D  = (int) m.xn->ne[0];
    const int hc = (int) m.xn->ne[1];
    const int K  = (int) m.w_up->ne[0];
    const int T  = (int) m.lo->ne[1];
    const uint16_t * wp = (const uint16_t *) m.w_up->data;
    const float *    lp = (const float *) m.lo->data;
    const float *    xp = (const float *) m.xn->data;
    float *          dp = (float *) m.pre->data;

#ifdef GGML_SYCL_HC_HAS_BF16_XMX
    static const int fuse_up_pre_xmx = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_UP_PRE_XMX", 1);
    static const int xmx_max_t       = ggml_sycl_get_env("GGML_SYCL_FUSE_HC_UP_PRE_XMX_MAX_T", 2048);
    if (T >= 2 && T <= std::max(8, xmx_max_t) && fuse_up_pre_xmx && g_ggml_sycl_enable_esimd && g_ggml_sycl_enable_xmx_esimd &&
        ggml_sycl_xmx_enabled(ctx.device) && (D % 16) == 0 && hc >= 1 && hc <= 4 && K >= 32 && (K % 16) == 0 &&
        ((uintptr_t) wp % 64) == 0 && ((uintptr_t) lp % 16) == 0 &&
        ((uintptr_t) xp % 16) == 0 && ((uintptr_t) dp % 16) == 0) {
        if (T <= 8) {
            switch (T) {
                case 2: bf16_xmx_hc_up_pre_launch<2, 2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
                case 3: bf16_xmx_hc_up_pre_launch<3, 2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
                case 4: bf16_xmx_hc_up_pre_launch<4, 2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
                case 5:
                case 6: bf16_xmx_hc_up_pre_launch<6, 2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
                default: bf16_xmx_hc_up_pre_launch<8, 2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
            }
        } else if (T <= 32) {
            bf16_xmx_hc_up_pre_tiled_launch<1>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream());
        } else {
            bf16_xmx_hc_up_pre_tiled_launch<2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream());
        }
        return m.skip;
    }
#endif
    if (T > 4) {
        return 0;
    }
    switch (T) {
        case 1: bf16_mm_hc_pre_t1_sycl(wp, lp, xp, dp, D, hc, K, m.scale, ctx.stream()); break;
        case 2: bf16_mm_hc_pre_multi_sycl<2>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
        case 3: bf16_mm_hc_pre_multi_sycl<3>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
        case 4: bf16_mm_hc_pre_multi_sycl<4>(wp, lp, xp, dp, D, hc, K, T, m.scale, ctx.stream()); break;
        default: GGML_ABORT("bf16_mm_hc_pre: unexpected T=%d", T);
    }
    return m.skip;
}

void ggml_sycl_hc_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    if (!hc_fusion_enabled()) {
        return;
    }
    auto add_dep = [&](const ggml_tensor * t, ggml_tensor * until) {
        if (t == nullptr || until == nullptr) {
            return;
        }
        ggml_tensor * base = const_cast<ggml_tensor *>(t);
        while (base->view_src != nullptr) {
            base = base->view_src;
        }
        if (base->buffer != nullptr) {
            return;
        }
        params->add_alloc_dep(params->user_data, base, until);
    };

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_op op = cgraph->nodes[i]->op;
        if (op == GGML_OP_UNARY || op == GGML_OP_SCALE) {
            hc_post_match pm;
            if (match_hc_post_shape(cgraph, i, pm)) {
                ggml_tensor * last = pm.with_norm ? pm.mul : pm.hc_post;
                add_dep(pm.post_in, last);
                add_dep(pm.hc_post->src[0], last);
                add_dep(pm.hc_post->src[1], last);
                add_dep(pm.hc_post->src[3], last);
                if (pm.with_norm) {
                    add_dep(pm.hc_post, last);
                }
                i += pm.skip;
                continue;
            }
        }
        if (op == GGML_OP_SCALE) {
            hc_scale_silu_match sm;
            if (match_hc_scale_silu_shape(cgraph, i, sm)) {
                add_dep(sm.scale_node->src[0], sm.silu_node);
                if (sm.has_view) {
                    add_dep(sm.scale_node, sm.silu_node);
                }
                i += sm.skip;
                continue;
            }
        }
        if (op == GGML_OP_MUL_MAT) {
            hc_up_pre_match um;
            if (match_hc_up_pre_shape(cgraph, i, um)) {
                add_dep(um.lo, um.pre);
                add_dep(um.xn, um.pre);
                add_dep(um.w_up, um.pre);
                i += um.skip;
                continue;
            }
        }
    }
}
