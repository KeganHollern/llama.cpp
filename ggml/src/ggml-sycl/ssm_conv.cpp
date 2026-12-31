#include "ssm_conv.hpp"
#include "common.hpp"
#include "element_wise.hpp"
#include "fusion.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>

using namespace sycl;

template <typename T>
static __dpct_inline__ float ssm_load_f32(T v) {
    if constexpr (std::is_same_v<T, float>) {
        return v;
    } else {
        return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16);
    }
}

template <typename T>
static __dpct_inline__ T ssm_store_from_f32(float f) {
    if constexpr (std::is_same_v<T, float>) {
        return f;
    } else {
        uint32_t u = sycl::bit_cast<uint32_t>(f);
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>(0x7FC0u);
        }
        u += 0x7FFFu + ((u >> 16) & 1u);
        return static_cast<uint16_t>(u >> 16);
    }
}

// One output element of the conv. DC is d_conv as a compile-time constant (0 keeps the
// runtime loop); unfused callers pass literal false/nullptr so the epilogue folds away.
template <typename T, int DC>
static __dpct_inline__ void ssm_conv_element(
    size_t idx,
    const T *src_data,
    const float *weights,
    T *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    // src is token-contiguous per channel, dst is channel-contiguous per token,
    // so indexing token-fastest coalesces the d_conv loads.
    const int token   = static_cast<int>(idx % n_t);
    const int channel = static_cast<int>((idx / n_t) % d_inner);
    const int seq     = static_cast<int>(idx / (static_cast<size_t>(n_t) * static_cast<size_t>(d_inner)));

    const T *s = src_data
        + static_cast<size_t>(seq) * static_cast<size_t>(src_stride_seq)
        + static_cast<size_t>(channel) * static_cast<size_t>(src_stride_inner)
        + static_cast<size_t>(token);

    const float *c = weights + static_cast<size_t>(channel) * static_cast<size_t>(d_conv);

    float sumf = 0.0f;
    if constexpr (DC > 0) {
#pragma unroll
        for (int i0 = 0; i0 < DC; ++i0) {
            sumf += ssm_load_f32(s[i0]) * c[i0];
        }
    } else {
        for (int i0 = 0; i0 < d_conv; ++i0) {
            sumf += ssm_load_f32(s[i0]) * c[i0];
        }
    }

    // fused bias add: the ADD node broadcasts a 1-D channel bias over tokens
    if (bias != nullptr) {
        sumf += bias[channel];
    }

    const size_t dst_idx =
        static_cast<size_t>(seq) * static_cast<size_t>(dst_stride_seq) +
        static_cast<size_t>(token) * static_cast<size_t>(dst_stride_token) +
        static_cast<size_t>(channel);

    dst_data[dst_idx] = ssm_store_from_f32<T>(apply_silu ? op_silu(sumf) : sumf);
}

// FUSED=false keeps apply_silu/bias out of the kernel capture list, so the unfused launch
// takes the pre-fusion argument list; matters at n_t == 1, where the op is launch-bound.
template <typename T, int DC, bool FUSED>
static void kernel_ssm_conv_impl(
    queue &q,
    const T *src_data,
    const float *weights,
    T *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int n_s,
    int ncs __attribute__((unused)),
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    const size_t total_work = static_cast<size_t>(d_inner) * static_cast<size_t>(n_t) * static_cast<size_t>(n_s);
    const size_t work_group_size = 256;
    const size_t num_work_groups = (total_work + work_group_size - 1) / work_group_size;

    const range<1> global_range(num_work_groups * work_group_size);
    const range<1> local_range(work_group_size);

    if constexpr (FUSED) {
        q.submit([&](handler &h) {
            h.parallel_for(
                nd_range<1>(global_range, local_range),
                [=](nd_item<1> item) {
                    const size_t idx = item.get_global_id(0);
                    if (idx >= total_work) {
                        return;
                    }

                    ssm_conv_element<T, DC>(idx, src_data, weights, dst_data, d_conv, d_inner, n_t,
                                         src_stride_inner, src_stride_seq, dst_stride_token,
                                         dst_stride_seq, apply_silu, bias);
                }
            );
        });
    } else {
        GGML_UNUSED(apply_silu);
        GGML_UNUSED(bias);

        q.submit([&](handler &h) {
            h.parallel_for(
                nd_range<1>(global_range, local_range),
                [=](nd_item<1> item) {
                    const size_t idx = item.get_global_id(0);
                    if (idx >= total_work) {
                        return;
                    }

                    ssm_conv_element<T, DC>(idx, src_data, weights, dst_data, d_conv, d_inner, n_t,
                                         src_stride_inner, src_stride_seq, dst_stride_token,
                                         dst_stride_seq, false, nullptr);
                }
            );
        });
    }
}

// SLM transpose tile: coalesces both the loads and the stores. The +1 pad makes the row
// stride 33, coprime with 32 banks, so both phases are bank-conflict-free.
// For BF16 (uint16_t), stage aligned 32-bit word loads through SLM and pack pairs into
// aligned 32-bit stores so Intel Xe2 LSC executes coalesced 32-bit transactions instead of
// slow 16-bit scattered loads/stores.
template <typename T, int DC, int TT, int TC, int WG>
static __dpct_inline__ void ssm_conv_tile(
    nd_item<1> it, local_accessor<float, 1> tile, local_accessor<float, 1> in_buf,
    const T *src_data, const float *weights, T *dst_data, int n_t, int nt_tiles, int nc_tiles,
    int src_stride_inner, int src_stride_seq, int dst_stride_token, int dst_stride_seq,
    bool apply_silu, const float *bias
) {
    constexpr int IN_STRIDE = TT + DC; // 36 for TT=32, DC=4
    const int    lid = static_cast<int>(it.get_local_id(0));
    const size_t g   = it.get_group(0);
    const int    tt  = static_cast<int>(g % nt_tiles);
    const int    ct  = static_cast<int>((g / nt_tiles) % nc_tiles);
    const int    seq = static_cast<int>(g / (static_cast<size_t>(nt_tiles) * nc_tiles));
    const int    t0 = tt * TT, c0 = ct * TC;

    const int ti = lid % TT;
    const int cj = lid / TT;
    if constexpr (std::is_same_v<T, uint16_t>) {
        constexpr int N_U32 = (TT + DC) / 2; // 18 aligned uint32_t words = 36 uint16_t elements
        if ((reinterpret_cast<uintptr_t>(src_data) & 3u) == 0u && t0 + TT < n_t) {
#pragma unroll
            for (int r = 0; r < TC / (WG / TT); ++r) {
                const int c = cj + r * (WG / TT);
                const size_t row_off = static_cast<size_t>(seq) * src_stride_seq
                                     + static_cast<size_t>(c0 + c) * src_stride_inner + t0;
                const size_t aligned_off = row_off & ~size_t(1);
                if (ti < N_U32) {
                    const uint32_t *src_u32 = reinterpret_cast<const uint32_t *>(src_data + aligned_off);
                    const uint32_t w = src_u32[ti];
                    in_buf[c * IN_STRIDE + 2 * ti    ] = sycl::bit_cast<float>((w & 0xFFFFu) << 16);
                    in_buf[c * IN_STRIDE + 2 * ti + 1] = sycl::bit_cast<float>(w & 0xFFFF0000u);
                }
            }
            it.barrier(access::fence_space::local_space);

#pragma unroll
            for (int r = 0; r < TC / (WG / TT); ++r) {
                const int c = cj + r * (WG / TT);
                const size_t row_off = static_cast<size_t>(seq) * src_stride_seq
                                     + static_cast<size_t>(c0 + c) * src_stride_inner + t0;
                const int skew = static_cast<int>(row_off & size_t(1));
                const float *cw = weights + static_cast<size_t>(c0 + c) * DC;
                float sumf = 0.0f;
#pragma unroll
                for (int i = 0; i < DC; ++i) sumf += in_buf[c * IN_STRIDE + skew + ti + i] * cw[i];
                if (bias != nullptr) sumf += bias[c0 + c];
                if (apply_silu) sumf = op_silu(sumf);
                tile[c * (TT + 1) + ti] = sumf;
            }
        } else {
#pragma unroll
            for (int r = 0; r < TC / (WG / TT); ++r) {
                const int c   = cj + r * (WG / TT);
                const int tok = t0 + ti;
                float sumf = 0.0f;
                if (tok < n_t) {
                    const T *s = src_data + static_cast<size_t>(seq) * src_stride_seq
                               + static_cast<size_t>(c0 + c) * src_stride_inner + tok;
                    const float *cw = weights + static_cast<size_t>(c0 + c) * DC;
#pragma unroll
                    for (int i = 0; i < DC; ++i) sumf += ssm_load_f32(s[i]) * cw[i];
                    if (bias != nullptr) sumf += bias[c0 + c];
                    if (apply_silu) sumf = op_silu(sumf);
                }
                tile[c * (TT + 1) + ti] = sumf;
            }
        }
    } else {
        (void) in_buf;
#pragma unroll
        for (int r = 0; r < TC / (WG / TT); ++r) {
            const int c   = cj + r * (WG / TT);
            const int tok = t0 + ti;
            float sumf = 0.0f;
            if (tok < n_t) {
                const T *s = src_data + static_cast<size_t>(seq) * src_stride_seq
                           + static_cast<size_t>(c0 + c) * src_stride_inner + tok;
                const float *cw = weights + static_cast<size_t>(c0 + c) * DC;
#pragma unroll
                for (int i = 0; i < DC; ++i) sumf += ssm_load_f32(s[i]) * cw[i];
                if (bias != nullptr) sumf += bias[c0 + c];
                if (apply_silu) sumf = op_silu(sumf);
            }
            tile[c * (TT + 1) + ti] = sumf;
        }
    }
    it.barrier(access::fence_space::local_space);

    if constexpr (std::is_same_v<T, uint16_t>) {
        if ((reinterpret_cast<uintptr_t>(dst_data) & 3u) == 0u) {
            constexpr int TC2 = TC / 2; // 16 uint32_t pairs per row
            const int cc2 = lid % TC2;
            const int tj  = lid / TC2;
#pragma unroll
            for (int r = 0; r < TT / (WG / TC2); ++r) {
                const int t   = tj + r * (WG / TC2);
                const int tok = t0 + t;
                if (tok < n_t) {
                    const uint16_t lo = ssm_store_from_f32<uint16_t>(tile[(2 * cc2    ) * (TT + 1) + t]);
                    const uint16_t hi = ssm_store_from_f32<uint16_t>(tile[(2 * cc2 + 1) * (TT + 1) + t]);
                    uint32_t *dst_u32 = reinterpret_cast<uint32_t *>(
                        dst_data + static_cast<size_t>(seq) * dst_stride_seq
                        + static_cast<size_t>(tok) * dst_stride_token + c0);
                    dst_u32[cc2] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
            return;
        }
    }

    const int cc = lid % TC;
    const int tj = lid / TC;
#pragma unroll
    for (int r = 0; r < TT / (WG / TC); ++r) {
        const int t   = tj + r * (WG / TC);
        const int tok = t0 + t;
        if (tok < n_t) {
            dst_data[static_cast<size_t>(seq) * dst_stride_seq
                     + static_cast<size_t>(tok) * dst_stride_token + c0 + cc]
                = ssm_store_from_f32<T>(tile[cc * (TT + 1) + t]);
        }
    }
}

// Same FUSED split as kernel_ssm_conv_impl. The fused instantiation keeps the runtime
// apply_silu/bias branches: at n_t >= 32 they are amortized over the whole tile.
template <typename T, int DC, bool FUSED>
static void kernel_ssm_conv_tiled(
    queue &q, const T *src_data, const float *weights, T *dst_data,
    int d_inner, int n_t, int n_s, int src_stride_inner, int src_stride_seq,
    int dst_stride_token, int dst_stride_seq, bool apply_silu, const float *bias
) {
    constexpr int TT = 32, TC = 32, WG = 256;
    constexpr size_t IN_SLM = std::is_same_v<T, uint16_t> ? static_cast<size_t>(TC * (TT + DC)) : 1;
    const int nt_tiles = (n_t + TT - 1) / TT;
    const int nc_tiles = d_inner / TC;
    const size_t groups = static_cast<size_t>(nt_tiles) * nc_tiles * n_s;

    if constexpr (FUSED) {
        q.submit([&](handler &h) {
            local_accessor<float, 1> tile(range<1>(TC * (TT + 1)), h);
            local_accessor<float, 1> in_buf(range<1>(IN_SLM), h);
            h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), [=](nd_item<1> it) {
                ssm_conv_tile<T, DC, TT, TC, WG>(it, tile, in_buf, src_data, weights, dst_data, n_t, nt_tiles,
                                              nc_tiles, src_stride_inner, src_stride_seq,
                                              dst_stride_token, dst_stride_seq, apply_silu, bias);
            });
        });
    } else {
        GGML_UNUSED(apply_silu);
        GGML_UNUSED(bias);

        q.submit([&](handler &h) {
            local_accessor<float, 1> tile(range<1>(TC * (TT + 1)), h);
            local_accessor<float, 1> in_buf(range<1>(IN_SLM), h);
            h.parallel_for(nd_range<1>(range<1>(groups * WG), range<1>(WG)), [=](nd_item<1> it) {
                ssm_conv_tile<T, DC, TT, TC, WG>(it, tile, in_buf, src_data, weights, dst_data, n_t, nt_tiles,
                                              nc_tiles, src_stride_inner, src_stride_seq,
                                              dst_stride_token, dst_stride_seq, false, nullptr);
            });
        });
    }
}

template <typename T>
static void kernel_ssm_conv(
    queue &q,
    const T *src_data,
    const float *weights,
    T *dst_data,
    int d_conv,
    int d_inner,
    int n_t,
    int n_s,
    int ncs,
    int src_stride_inner,
    int src_stride_seq,
    int dst_stride_token,
    int dst_stride_seq,
    bool apply_silu,
    const float *bias
) {
    // Only the fused instantiations carry apply_silu/bias as kernel arguments; the plain
    // ssm_conv launch keeps the argument list it had before the fusion landed.
    const bool fused = apply_silu || bias != nullptr;

    // d_inner must be a multiple of 32 so the channel tiles are exact; the transpose is only
    // worth it for n_t >= 32. d_conv == 4 is the only window with a DC-specialized kernel.
    if (d_conv == 4 && n_t >= 32 && (d_inner % 32) == 0) {
        if (fused) {
            kernel_ssm_conv_tiled<T, 4, true>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                           src_stride_inner, src_stride_seq, dst_stride_token,
                                           dst_stride_seq, apply_silu, bias);
        } else {
            kernel_ssm_conv_tiled<T, 4, false>(q, src_data, weights, dst_data, d_inner, n_t, n_s,
                                            src_stride_inner, src_stride_seq, dst_stride_token,
                                            dst_stride_seq, apply_silu, bias);
        }
        return;
    }

    if (d_conv == 4) {
        if (fused) {
            kernel_ssm_conv_impl<T, 4, true>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                          ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                          dst_stride_seq, apply_silu, bias);
        } else {
            kernel_ssm_conv_impl<T, 4, false>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                           ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                           dst_stride_seq, apply_silu, bias);
        }
        return;
    }

    if (fused) {
        kernel_ssm_conv_impl<T, 0, true>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                      ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                      dst_stride_seq, apply_silu, bias);
    } else {
        kernel_ssm_conv_impl<T, 0, false>(q, src_data, weights, dst_data, d_conv, d_inner, n_t, n_s,
                                       ncs, src_stride_inner, src_stride_seq, dst_stride_token,
                                       dst_stride_seq, apply_silu, bias);
    }
}

template <typename T>
inline void ggml_sycl_op_ssm_conv_t(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst = nullptr, const float * bias = nullptr) {
    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == src0->type);
    GGML_ASSERT(bias == nullptr || silu_dst != nullptr);

    const int d_conv   = src1->ne[0];
    const int ncs      = src0->ne[0];
    const int d_inner  = src0->ne[1];
    const int n_t      = dst->ne[1];
    const int n_s      = dst->ne[2];

    GGML_ASSERT(src0->ne[0] == d_conv - 1 + n_t);
    GGML_ASSERT(src0->ne[1] == d_inner);
    GGML_ASSERT(src1->ne[1] == d_inner);

    GGML_ASSERT(dst->ne[0] == d_inner);
    GGML_ASSERT(dst->ne[1] == n_t);
    GGML_ASSERT(dst->ne[2] == n_s);

    GGML_ASSERT(src0->nb[0] == sizeof(T));
    GGML_ASSERT(src1->nb[0] == sizeof(float));

    GGML_ASSERT(src0->nb[1] == src0->ne[0] * sizeof(T));

    const int src_stride_inner = ncs;
    const int src_stride_seq   = src0->nb[2] / sizeof(float);
    const int dst_stride_token = d_inner;
    const int dst_stride_seq   = d_inner * n_t;

    try {
        queue *q = ctx.stream();

        const T *src_data     = static_cast<const T *>(src0->data);
        const float *weights  = static_cast<const float *>(src1->data);
        const bool apply_silu = silu_dst != nullptr;
        T *dst_data           = static_cast<T *>((silu_dst ? silu_dst : dst)->data);

        GGML_ASSERT(src_data && weights && dst_data);

        const int32_t * tp = (dst->src[2] != nullptr && n_t <= 16 && d_conv <= 16)
            ? static_cast<const int32_t *>(dst->src[2]->data)
            : nullptr;
        if (tp != nullptr) {
            const size_t total_work = static_cast<size_t>(d_inner) * static_cast<size_t>(n_t) * static_cast<size_t>(n_s);
            const size_t wg         = 256;
            const size_t gsz        = ((total_work + wg - 1) / wg) * wg;
            q->parallel_for(nd_range<1>(range<1>(gsz), range<1>(wg)), [=](nd_item<1> item) {
                const size_t idx = item.get_global_id(0);
                if (idx >= total_work) {
                    return;
                }
                const int token   = static_cast<int>(idx % n_t);
                const int channel = static_cast<int>((idx / n_t) % d_inner);
                const int seq     = static_cast<int>(idx / (static_cast<size_t>(n_t) * static_cast<size_t>(d_inner)));

                const T * s_chan = src_data
                    + static_cast<size_t>(seq) * static_cast<size_t>(src_stride_seq)
                    + static_cast<size_t>(channel) * static_cast<size_t>(src_stride_inner);
                const float * c = weights + static_cast<size_t>(channel) * static_cast<size_t>(d_conv);

                float sumf = 0.0f;
                int cur = token;
                for (int k = d_conv - 1; k >= 0; --k) {
                    const int col = (d_conv - 1) + cur;
                    sumf += ssm_load_f32(s_chan[col]) * c[k];
                    cur = (cur >= 0) ? tp[cur] : (cur - 1);
                }
                if (bias != nullptr) {
                    sumf += bias[channel];
                }
                const size_t dst_idx =
                    static_cast<size_t>(seq) * static_cast<size_t>(dst_stride_seq) +
                    static_cast<size_t>(token) * static_cast<size_t>(dst_stride_token) +
                    static_cast<size_t>(channel);
                dst_data[dst_idx] = ssm_store_from_f32<T>(apply_silu ? op_silu(sumf) : sumf);
            });
            return;
        }

        kernel_ssm_conv<T>(
            *q,
            src_data,
            weights,
            dst_data,
            d_conv,
            d_inner,
            n_t,
            n_s,
            ncs,
            src_stride_inner,
            src_stride_seq,
            dst_stride_token,
            dst_stride_seq,
            apply_silu,
            bias
        );

    } catch (const std::exception &e) {
        std::fprintf(stderr, "[SYCL-SSM_CONV] ERROR: %s\n", e.what());
        throw;
    }
}

inline void ggml_sycl_op_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * silu_dst = nullptr, const float * bias = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_sycl_op_ssm_conv_t<float>(ctx, dst, silu_dst, bias);
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            ggml_sycl_op_ssm_conv_t<uint16_t>(ctx, dst, silu_dst, bias);
            break;
#endif
        default:
            GGML_ABORT("unsupported type in ggml_sycl_op_ssm_conv");
    }
}

void ggml_sycl_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_ssm_conv(ctx, dst);
}

// Fused ssm_conv + ADD + SiLU: write silu(conv(x) + b) straight into silu_dst, eliding the
// standalone SiLU launch and its HBM round-trip of the conv output.
void ggml_sycl_ssm_conv_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * add, ggml_tensor * silu_dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    GGML_ASSERT(silu_dst && ggml_are_same_shape(dst, silu_dst) && silu_dst->type == dst->type);
    // the fused kernel reads only the ADD's bias operand; the ADD result is never written
    const float * bias = nullptr;
    if (add != nullptr) {
        const ggml_tensor * bias_t = (add->src[0] == dst) ? add->src[1] : add->src[0];
        bias = static_cast<const float *>(bias_t->data);
    }
    ggml_sycl_op_ssm_conv(ctx, dst, silu_dst, bias);
}

static const ggml_tensor * conv_window_base(const ggml_tensor * t) {
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool conv_window_f32_strides(const ggml_tensor * t) {
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->nb[d] % sizeof(float) != 0) {
            return false;
        }
    }
    return true;
}

bool ggml_sycl_match_conv_window(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_conv_window_match & m) {
    if (!g_ggml_sycl_fuse_conv_window || !g_ggml_sycl_enable_fusion) {
        return false;
    }

    const ggml_tensor * concat = cgraph->nodes[node_idx];
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return false;
    }

    const ggml_tensor * state = concat->src[0];
    const ggml_tensor * xt    = concat->src[1];
    if (state->type != GGML_TYPE_F32 || xt->type != GGML_TYPE_F32 || !conv_window_f32_strides(state) ||
        !conv_window_f32_strides(xt)) {
        return false;
    }

    // the kernel is written for d_conv == 4: three state columns
    const int64_t state_cols = state->ne[0];
    const int64_t channels   = concat->ne[1];
    const int64_t n_seqs     = concat->ne[2];
    const int64_t n_t        = xt->ne[0];
    if (state_cols != 3 || channels <= 0 || channels > INT_MAX - 255 ||
        n_t <= 0 || n_t > INT_MAX - 7 || n_seqs <= 0 || n_seqs > INT_MAX) {
        return false;
    }

    constexpr size_t fs = sizeof(float);
    ggml_sycl_conv_window_match r;
    r.concat = concat;

    const ggml_tensor * cache   = nullptr;
    const ggml_tensor * pending = nullptr;  // a cont still waiting for its cpy
    const ggml_tensor * windows = nullptr;  // 4D view of concat used by build_conv_state_store SET_ROWS
    int                 n_views = 0;

    // Check intervening nodes after the cache is known.
    const int end = std::min(cgraph->n_nodes, node_idx + 64);
    for (int j = node_idx + 1; j < end && r.conv == nullptr; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->src[0] == concat) {
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            if (r.set_rows == nullptr && windows == nullptr &&
                n->ne[0] == state_cols && n->ne[1] == channels && n->ne[2] == n_seqs && n->ne[3] == 1 &&
                n->nb[1] == concat->nb[1] && n->nb[2] == concat->nb[2] && n->view_offs % fs == 0) {
                n_views++;
            } else if (n_views == 0 && r.n_slots == 0 && windows == nullptr &&
                       n->ne[0] == state_cols && n->ne[1] >= 1 && n->ne[1] <= GGML_SYCL_CONV_WINDOW_MAX_SLOTS &&
                       n->ne[2] == channels && n->ne[3] == n_seqs &&
                       n->nb[0] == fs && n->nb[1] == fs && n->nb[2] == concat->nb[1] && n->nb[3] == concat->nb[2] &&
                       n->view_offs == (size_t) (n_t - (n->ne[1] - 1)) * fs) {
                windows = n;
            } else {
                return false;
            }
        } else if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat) {
            if (windows != nullptr || pending != nullptr || r.n_slots == GGML_SYCL_CONV_WINDOW_MAX_SLOTS ||
                !ggml_node_has_n_uses(cgraph, j, 1)) {
                return false;
            }
            pending = n;
        } else if (n->op == GGML_OP_CPY && ((pending != nullptr && n->src[0] == pending) ||
                   (pending == nullptr && n->src[0]->op == GGML_OP_VIEW && n->src[0]->src[0] == concat))) {
            if (windows != nullptr || r.n_slots == GGML_SYCL_CONV_WINDOW_MAX_SLOTS) {
                return false;
            }
            // dst is a [state_cols * channels, n_seqs] view of the cache rows
            const ggml_tensor * dst = n->src[1];
            if (dst->type != GGML_TYPE_F32 || dst->ne[0] != state_cols * channels || dst->ne[1] != n_seqs ||
                dst->ne[2] != 1 || dst->ne[3] != 1 || dst->nb[0] != fs || dst->nb[1] % fs != 0 ||
                dst->nb[1] < (size_t) dst->ne[0] * fs) {
                return false;
            }
            if (cache == nullptr) {
                cache = conv_window_base(dst);
            }
            // one seq stride for all slots, and the tail must stay inside one channel row
            const ggml_tensor * tail = pending != nullptr ? pending->src[0] : n->src[0];
            const int64_t s_idx = tail->view_offs / fs;
            if (conv_window_base(dst) != cache || (r.n_slots > 0 && dst->nb[1] != r.cpy[0]->src[1]->nb[1]) ||
                s_idx + state_cols > concat->ne[0]) {
                return false;
            }
            for (int p = 0; p < r.n_slots; ++p) {
                const ggml_tensor * prev = r.cpy[p]->src[1];
                if (dst->view_offs >= prev->view_offs ? dst->view_offs - prev->view_offs < ggml_nbytes(prev) :
                                                      prev->view_offs - dst->view_offs < ggml_nbytes(dst)) {
                    return false;
                }
            }
            r.cont[r.n_slots] = pending;
            r.cpy[r.n_slots]  = n;
            r.n_slots++;
            pending = nullptr;
        } else if (n->op == GGML_OP_SET_ROWS && windows != nullptr && n->src[0] == windows) {
            if (r.set_rows != nullptr || r.n_slots != 0 || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_node_get_use_count(cgraph, j) != 0) {
                return false;
            }
            const ggml_tensor * slot_order = n->src[1];
            const ggml_tensor * slots_t    = n->src[2];
            const int64_t       Kw         = windows->ne[1];
            const int64_t       K          = slots_t->ne[1];
            if (slots_t->type != GGML_TYPE_F32 || slots_t->ne[0] != state_cols || K < 1 ||
                Kw != std::min<int64_t>(n_t, K) || slots_t->ne[2] != channels || slots_t->ne[3] != n_seqs ||
                slots_t->nb[0] != fs || slots_t->nb[1] % fs != 0 || slots_t->nb[2] != (size_t) state_cols * fs ||
                slots_t->nb[3] % fs != 0 || slots_t->nb[3] < (size_t) state_cols * channels * fs ||
                (K > 1 && slots_t->nb[1] < (size_t) n_seqs * slots_t->nb[3])) {
                return false;
            }
            // Validate build_conv_state_store() reverse slot order: {Kw-1, ..., 0}
            if (slot_order->op != GGML_OP_VIEW || slot_order->type != GGML_TYPE_I32 ||
                slot_order->ne[0] != Kw || slot_order->ne[1] != 1 || slot_order->ne[2] != 1 || slot_order->ne[3] != 1 ||
                slot_order->view_offs != (size_t) (K - Kw) * sizeof(int32_t)) {
                return false;
            }
            const ggml_tensor * cast_rev = slot_order->src[0];
            if (!cast_rev || cast_rev->op != GGML_OP_CPY || cast_rev->src[1] != cast_rev || cast_rev->type != GGML_TYPE_I32 ||
                cast_rev->ne[0] != K || cast_rev->ne[1] != 1 || cast_rev->ne[2] != 1 || cast_rev->ne[3] != 1) {
                return false;
            }
            const ggml_tensor * scale_rev = cast_rev->src[0];
            if (!scale_rev || scale_rev->op != GGML_OP_SCALE || scale_rev->type != GGML_TYPE_F32) {
                return false;
            }
            float sc_s = 0.0f, sc_b = 0.0f;
            memcpy(&sc_s, (const float *) scale_rev->op_params + 0, sizeof(float));
            memcpy(&sc_b, (const float *) scale_rev->op_params + 1, sizeof(float));
            if (sc_s != -1.0f || sc_b != (float) (K - 1)) {
                return false;
            }
            const ggml_tensor * arange = scale_rev->src[0];
            if (!arange || arange->op != GGML_OP_ARANGE || arange->type != GGML_TYPE_F32) {
                return false;
            }
            float ar_start = 0.0f, ar_stop = 0.0f, ar_step = 0.0f;
            memcpy(&ar_start, (const float *) arange->op_params + 0, sizeof(float));
            memcpy(&ar_stop,  (const float *) arange->op_params + 1, sizeof(float));
            memcpy(&ar_step,  (const float *) arange->op_params + 2, sizeof(float));
            if (ar_start != 0.0f || ar_stop != (float) K || ar_step != 1.0f) {
                return false;
            }
            // If arange -> scale -> cast -> slot_order are private to this SET_ROWS inside (node_idx, j), skip them too.
            int ar_idx = -1, sc_idx = -1, ca_idx = -1, so_idx = -1;
            for (int k = node_idx + 1; k < j; ++k) {
                if (cgraph->nodes[k] == arange)     ar_idx = k;
                if (cgraph->nodes[k] == scale_rev)  sc_idx = k;
                if (cgraph->nodes[k] == cast_rev)   ca_idx = k;
                if (cgraph->nodes[k] == slot_order) so_idx = k;
            }
            if (ar_idx > 0 && sc_idx > 0 && ca_idx > 0 && so_idx > 0 &&
                !(arange->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, ar_idx) == 1 &&
                !(scale_rev->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, sc_idx) == 1 &&
                !(cast_rev->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, ca_idx) == 2 &&
                !(slot_order->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, so_idx) == 1) {
                r.arange    = arange;
                r.scale_rev = scale_rev;
                r.cast_rev  = cast_rev;
            }
            cache      = conv_window_base(slots_t);
            r.set_rows = n;
        } else if (n->op == GGML_OP_SSM_CONV && n->src[0] == concat) {
            r.conv     = n;
            r.conv_idx = j;
        }
    }

    const int  concat_uses = ggml_node_get_use_count(cgraph, node_idx);
    const bool cpy_base    = r.set_rows == nullptr && r.n_slots > 0 && pending == nullptr && n_views == r.n_slots;
    const bool set_base    = r.set_rows != nullptr && r.n_slots == 0 && pending == nullptr && n_views == 0 && windows != nullptr;
    const bool cpy_ok      = cpy_base && (concat_uses == n_views + 1 || concat_uses == n_views + 5);
    const bool set_rows_ok = set_base && (concat_uses == 2 || concat_uses == 6);
    const bool need_dyn    = (cpy_base && concat_uses == n_views + 5) || (set_base && concat_uses == 6);
    if (r.conv == nullptr || (!cpy_ok && !set_rows_ok)) {
        return false;
    }

    const ggml_tensor * weights = r.conv->src[1];
    if (weights->type != GGML_TYPE_F32 || weights->ne[0] != state_cols + 1 || !ggml_is_contiguous(weights) ||
        r.conv->type != GGML_TYPE_F32 || conv_window_base(weights) == cache) {
        return false;
    }

    // the window reads state and x, the kernel writes the cache: x must not overlap cache;
    // state may alias the exact same single CPY cell (build_rs from_cache=true) when n_t <= 8:
    // the kernel uses TT=8 so n_tb==1, meaning one work-item per (s, c) loads sp[0..2] into
    // registers before writing cd[0..2]. Larger n_t keeps full multi-block prefill parallelism.
    const ggml_tensor * state_base = conv_window_base(state);
    const ggml_tensor * x_base     = conv_window_base(xt);
    if (x_base == cache) {
        return false;
    }
    if (state_base == cache) {
        // exception: the t0 == 0 work-item reads sp[0..2] into win[1..3] and writes cd[0..2] from registers before any other write;
        // work-items with t0 >= 8 only read xp (x_base != cache).
        if (r.set_rows != nullptr || r.n_slots != 1) {
            return false;
        }
        const ggml_tensor * cell = r.cpy[0]->src[1];
        if (state->view_offs != cell->view_offs ||
            state->nb[0] != fs || state->nb[1] != (size_t) state_cols * fs ||
            (n_seqs > 1 && state->nb[2] != cell->nb[1])) {
            return false;
        }
        r.in_place = true;
    }

    // Delayed cache copies must not cross a reader or an input write.
    for (int j = node_idx + 1; j < r.conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
            n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (std::find(r.cont, r.cont + r.n_slots, n) != r.cont + r.n_slots ||
            std::find(r.cpy, r.cpy + r.n_slots, n) != r.cpy + r.n_slots ||
            n == r.arange || n == r.scale_rev || n == r.cast_rev || n == r.set_rows) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr) {
                continue;
            }
            const ggml_tensor * b = conv_window_base(src);
            if (b == cache || b == concat ||
                std::find(r.cont, r.cont + r.n_slots, b) != r.cont + r.n_slots ||
                (r.arange && b == r.arange) || (r.scale_rev && b == r.scale_rev) ||
                (r.cast_rev && b == r.cast_rev) || (r.set_rows && b == r.set_rows)) {
                return false;
            }
        }
        const ggml_tensor * b = conv_window_base(n);
        if (b == cache || b == state_base || b == x_base) {
            return false;
        }
    }

    if (!need_dyn && ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.add        = cgraph->nodes[r.conv_idx + 1];
        r.out        = cgraph->nodes[r.conv_idx + 2];
        r.last_idx   = r.conv_idx + 2;
        r.apply_silu = true;
    } else if (!need_dyn && ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.out        = cgraph->nodes[r.conv_idx + 1];
        r.last_idx   = r.conv_idx + 1;
        r.apply_silu = true;
    } else {
        // Check for Inkling-style [4-lag dynamic taps] + residual + scale [+ trailing residual ADD] epilogue:
        //   SSM_CONV -> [RESHAPE] [-> 4x(VIEW, TRANSPOSE, CONT, RESHAPE, [RESHAPE(dyn)], VIEW(dyn), MUL, RESHAPE, ADD)]
        //   -> ADD(cur, out) -> SCALE(k, 0) [-> ADD(post_add, scaled)]
        bool matched_res_scale = false;
        if (!(r.conv->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, r.conv_idx) == 1) {
            int           conv_out_idx = r.conv_idx;
            ggml_tensor * conv_out     = r.conv;
            if (conv_out_idx + 1 < cgraph->n_nodes &&
                cgraph->nodes[conv_out_idx + 1]->op == GGML_OP_RESHAPE &&
                cgraph->nodes[conv_out_idx + 1]->src[0] == r.conv &&
                !(cgraph->nodes[conv_out_idx + 1]->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                ggml_node_get_use_count(cgraph, conv_out_idx + 1) == 1) {
                conv_out_idx++;
                conv_out = cgraph->nodes[conv_out_idx];
            }

            bool dyn_ok = !need_dyn;
            if (need_dyn) {
                const int64_t n_tokens = n_t * n_seqs;
                const ggml_tensor * dyn_rsh  = nullptr;
                const ggml_tensor * dyn_base = nullptr;
                int64_t             n_heads  = 0;
                int                 cur_idx  = conv_out_idx + 1;
                ggml_tensor *       prev_out = conv_out;
                bool                ok       = true;
                for (int lag = 0; lag < 4 && ok; ++lag) {
                    const int need_nodes = (lag == 0) ? 10 : 9;
                    if (cur_idx + need_nodes > cgraph->n_nodes) {
                        ok = false;
                        break;
                    }
                    const ggml_tensor * v_win  = cgraph->nodes[cur_idx + 0];
                    const ggml_tensor * tr_win = cgraph->nodes[cur_idx + 1];
                    const ggml_tensor * ct_win = cgraph->nodes[cur_idx + 2];
                    const ggml_tensor * rs_win = cgraph->nodes[cur_idx + 3];
                    if (v_win->op != GGML_OP_VIEW || v_win->src[0] != concat ||
                        v_win->ne[0] != n_t || v_win->ne[1] != channels || v_win->ne[2] != n_seqs || v_win->ne[3] != 1 ||
                        v_win->nb[0] != fs || v_win->nb[1] != concat->nb[1] || v_win->nb[2] != concat->nb[2] ||
                        v_win->view_offs != (size_t) (3 - lag) * fs ||
                        (v_win->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + 0) != 1 ||
                        tr_win->op != GGML_OP_TRANSPOSE || tr_win->src[0] != v_win ||
                        (tr_win->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + 1) != 1 ||
                        ct_win->op != GGML_OP_CONT || ct_win->src[0] != tr_win ||
                        (ct_win->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + 2) != 1 ||
                        rs_win->op != GGML_OP_RESHAPE || rs_win->src[0] != ct_win ||
                        (rs_win->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + 3) != 1) {
                        ok = false;
                        break;
                    }
                    int off = 4;
                    if (lag == 0) {
                        const ggml_tensor * dr = cgraph->nodes[cur_idx + off];
                        if (dr->op != GGML_OP_RESHAPE || dr->type != GGML_TYPE_F32 || !ggml_is_contiguous(dr) ||
                            dr->ne[0] != 4 || dr->ne[1] <= 0 || dr->ne[2] != n_tokens || dr->ne[3] != 1 ||
                            (channels % dr->ne[1]) != 0 ||
                            !dr->src[0] || dr->src[0]->type != GGML_TYPE_F32 || !ggml_is_contiguous(dr->src[0]) ||
                            (dr->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + off) != 4) {
                            ok = false;
                            break;
                        }
                        dyn_rsh  = dr;
                        dyn_base = dr->src[0];
                        n_heads  = dr->ne[1];
                        off++;
                    }
                    if (rs_win->ne[0] != channels / n_heads || rs_win->ne[1] != n_heads ||
                        rs_win->ne[2] != n_tokens || rs_win->ne[3] != 1) {
                        ok = false;
                        break;
                    }
                    const ggml_tensor * v_tap   = cgraph->nodes[cur_idx + off + 0];
                    const ggml_tensor * mul_n   = cgraph->nodes[cur_idx + off + 1];
                    const ggml_tensor * rs_term = cgraph->nodes[cur_idx + off + 2];
                    ggml_tensor *       add_lag = cgraph->nodes[cur_idx + off + 3];
                    if (v_tap->op != GGML_OP_VIEW || v_tap->src[0] != dyn_rsh ||
                        v_tap->ne[0] != 1 || v_tap->ne[1] != n_heads || v_tap->ne[2] != n_tokens || v_tap->ne[3] != 1 ||
                        v_tap->nb[1] != dyn_rsh->nb[1] || v_tap->nb[2] != dyn_rsh->nb[2] ||
                        v_tap->view_offs != (size_t) lag * fs ||
                        (v_tap->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + off + 0) != 1 ||
                        mul_n->op != GGML_OP_MUL ||
                        !((mul_n->src[0] == rs_win && mul_n->src[1] == v_tap) || (mul_n->src[0] == v_tap && mul_n->src[1] == rs_win)) ||
                        (mul_n->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + off + 1) != 1 ||
                        rs_term->op != GGML_OP_RESHAPE || rs_term->src[0] != mul_n ||
                        (rs_term->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + off + 2) != 1 ||
                        add_lag->op != GGML_OP_ADD || add_lag->type != GGML_TYPE_F32 ||
                        !((add_lag->src[0] == prev_out && add_lag->src[1] == rs_term) || (add_lag->src[0] == rs_term && add_lag->src[1] == prev_out)) ||
                        (add_lag->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, cur_idx + off + 3) != 1) {
                        ok = false;
                        break;
                    }
                    prev_out     = add_lag;
                    conv_out_idx = cur_idx + off + 3;
                    cur_idx      = conv_out_idx + 1;
                }
                if (ok && dyn_base != nullptr && conv_window_base(dyn_base) != cache) {
                    r.dyn_taps    = dyn_base;
                    r.dyn_n_heads = (int) n_heads;
                    conv_out      = prev_out;
                    dyn_ok        = true;
                }
            }

            if (dyn_ok && conv_out_idx + 2 < cgraph->n_nodes) {
                ggml_tensor * add_n = cgraph->nodes[conv_out_idx + 1];
                ggml_tensor * sc_n  = cgraph->nodes[conv_out_idx + 2];
                if (add_n->op == GGML_OP_ADD && add_n->type == GGML_TYPE_F32 &&
                    !(add_n->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, conv_out_idx + 1) == 1 &&
                    (add_n->src[0] == conv_out || add_n->src[1] == conv_out) &&
                    sc_n->op == GGML_OP_SCALE && sc_n->src[0] == add_n && sc_n->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(sc_n)) {
                    const ggml_tensor * other = (add_n->src[0] == conv_out) ? add_n->src[1] : add_n->src[0];
                    float sc_k = 0.0f, sc_b = 0.0f;
                    memcpy(&sc_k, (const float *) sc_n->op_params + 0, sizeof(float));
                    memcpy(&sc_b, (const float *) sc_n->op_params + 1, sizeof(float));
                    if (sc_b == 0.0f && other->type == GGML_TYPE_F32 && ggml_is_contiguous(other) &&
                        ggml_are_same_shape(other, conv_out) &&
                        conv_window_base(other) == x_base && other->view_offs == xt->view_offs &&
                        xt->nb[1] == fs && xt->nb[0] == (size_t) channels * fs &&
                        xt->nb[2] == (size_t) channels * (size_t) n_t * fs) {
                        r.residual_x      = true;
                        r.out_scale       = sc_k;
                        r.out             = sc_n;
                        r.last_idx        = conv_out_idx + 2;
                        r.apply_silu      = false;
                        matched_res_scale = true;

                        // Optional trailing residual ADD(post_add, sc_n) (e.g., inpSA + attn_out, ffn_inp + ffn_out)
                        if (!(sc_n->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            ggml_node_get_use_count(cgraph, r.last_idx) == 1 &&
                            r.last_idx + 1 < cgraph->n_nodes) {
                            ggml_tensor * pa = cgraph->nodes[r.last_idx + 1];
                            if (pa->op == GGML_OP_ADD && (pa->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                pa->type == GGML_TYPE_F32 && ggml_is_contiguous(pa) &&
                                ggml_are_same_shape(pa, sc_n) &&
                                (pa->src[0] == sc_n || pa->src[1] == sc_n)) {
                                const ggml_tensor * pa_other = (pa->src[0] == sc_n) ? pa->src[1] : pa->src[0];
                                const ggml_tensor * pa_base  = conv_window_base(pa_other);
                                const ggml_tensor * pa_out_b = conv_window_base(pa);
                                if (pa_other->type == GGML_TYPE_F32 && ggml_is_contiguous(pa_other) &&
                                    ggml_are_same_shape(pa_other, sc_n) &&
                                    pa_base != cache &&
                                    (pa_out_b != pa_base || pa->view_offs == pa_other->view_offs)) {
                                    r.post_add = pa_other;
                                    r.out      = pa;
                                    r.last_idx = r.last_idx + 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (!matched_res_scale) {
            if (need_dyn || !ggml_is_contiguous(r.conv)) {
                return false;
            }
            r.out        = r.conv;
            r.last_idx   = r.conv_idx;
            r.apply_silu = false;
        }
    }

    if (r.out->type != GGML_TYPE_F32 || !ggml_is_contiguous(r.out)) {
        return false;
    }
    const ggml_tensor * out_base = conv_window_base(r.out);
    if (out_base == cache || out_base == state_base || out_base == x_base ||
        (r.dyn_taps != nullptr && out_base == conv_window_base(r.dyn_taps))) {
        return false;
    }

    if (r.add != nullptr) {
        const ggml_tensor * bias = r.add->src[0] == r.conv ? r.add->src[1] : r.add->src[0];
        if (conv_window_base(bias) == cache) {
            return false;
        }
    }

    // Optionally absorb build_rs() GET_ROWS(cache, rs_s_copy) when n_seqs == 1 && n_t <= 32
    // so one work-item per channel loads sp[0..2] directly from cache[rs_s_copy[0]] before writing slots.
    static const int fuse_conv_get_rows = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_GET_ROWS", 1);
    if (fuse_conv_get_rows && !r.in_place && n_seqs == 1 && n_t <= 32 &&
        state_base->op == GGML_OP_GET_ROWS && !(state_base->flags & GGML_TENSOR_FLAG_OUTPUT) &&
        state_base->type == GGML_TYPE_F32 && state_base->ne[1] == 1 && state_base->ne[2] == 1 && state_base->ne[3] == 1 &&
        state->nb[0] == fs && state->nb[1] == (size_t) state_cols * fs && state->view_offs % fs == 0) {
        const ggml_tensor * gr_src = state_base->src[0];
        const ggml_tensor * gr_idx = state_base->src[1];
        if (gr_src && gr_idx && gr_src->type == GGML_TYPE_F32 && gr_src->ne[2] == 1 && gr_src->ne[3] == 1 &&
            gr_src->nb[0] == fs && gr_src->nb[1] % fs == 0 && gr_src->view_offs == 0 &&
            conv_window_base(gr_src) == cache &&
            gr_idx->type == GGML_TYPE_I32 && gr_idx->ne[0] == 1 && gr_idx->ne[1] == 1 && gr_idx->ne[2] == 1 && gr_idx->ne[3] == 1 &&
            ggml_is_contiguous(gr_idx) &&
            state->view_offs + (size_t) channels * (size_t) state_cols * fs <= (size_t) gr_src->ne[0] * fs) {
            bool dst_range_matches = false;
            if (r.set_rows != nullptr) {
                const ggml_tensor * slots_t = r.set_rows->src[2];
                dst_range_matches = (slots_t->nb[3] == gr_src->nb[1]) &&
                                    ((slots_t->view_offs % gr_src->nb[1]) == state->view_offs);
            } else if (r.n_slots == 1) {
                const ggml_tensor * cell = r.cpy[0]->src[1];
                dst_range_matches = (cell->nb[1] == gr_src->nb[1]) &&
                                    ((cell->view_offs % gr_src->nb[1]) == state->view_offs);
            }
            if (dst_range_matches) {
                r.state_get_rows = state_base;
                r.state_chan_off = (int64_t) (state->view_offs / fs);
                r.in_place       = true;
            }
        }
    }

    m = r;
    return true;
}

struct conv_window_slots {
    float * dst[GGML_SYCL_CONV_WINDOW_MAX_SLOTS];
    int     s_idx[GGML_SYCL_CONV_WINDOW_MAX_SLOTS];
    int     n;
};

// Each work-item slides a four-value window over up to eight tokens.
// Token max(0, w - 3) writes cache column w, so each cache value has one writer.
static void kernel_ssm_conv_window(queue & q, const float * state, const int32_t * state_rs_idx, int64_t state_chan_off,
                                   const float * x, const float * weights,
                                   const float * bias, const float * dyn_taps, const float * post_add,
                                   float * dst, conv_window_slots slots, int d_inner, int n_t,
                                   int n_s, int dyn_n_heads, int64_t st_col, int64_t st_ch, int64_t st_seq,
                                   int64_t x_tok, int64_t x_ch, int64_t x_seq, int64_t cache_seq,
                                   bool apply_silu, bool residual_x, bool in_place, float out_scale) {
    constexpr int DC = 4;
    constexpr int NC = DC - 1;
    const int tt_step = 8;
    GGML_UNUSED(in_place);

    // a 3D range: 64-bit div/mod of a flat index is emulated and costs a lot at the prefill shape
    const int wg    = 256;
    const int c_pad = (d_inner + wg - 1) / wg * wg;
    const int n_tb  = (n_t + tt_step - 1) / tt_step;

    q.parallel_for(nd_range<3>(range<3>(n_s, n_tb, c_pad), range<3>(1, 1, wg)), [=](nd_item<3> item) {
        const int c  = static_cast<int>(item.get_global_id(2));
        const int t0 = static_cast<int>(item.get_global_id(1)) * tt_step;
        const int s  = static_cast<int>(item.get_global_id(0));
        if (c >= d_inner) {
            return;
        }
        const int t1 = sycl::min(t0 + tt_step, n_t);

        const int64_t st_row = state_rs_idx != nullptr ? (int64_t) state_rs_idx[s] : (int64_t) s;
        const float * sp = state + st_row * st_seq + state_chan_off + c * st_ch;
        const float * xp = x + s * x_seq + c * x_ch;

        const auto column = [=](int w) { return w < NC ? sp[w * st_col] : xp[(w - NC) * x_tok]; };

        float win[DC];
#pragma unroll
        for (int k = 0; k < NC; ++k) {
            win[k + 1] = column(t0 + k);
        }

        // Only t0 == 0 touches sp[0..2]; read its cache tail into registers before writing cd[0..2] so state == cache is race-free for any n_t.
        for (int p = 0; t0 == 0 && p < slots.n; ++p) {
            float   tail[NC];
            float * cd = slots.dst[p] + s * cache_seq + static_cast<size_t>(c) * NC;
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                tail[k] = column(slots.s_idx[p] + k);
            }
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                cd[k] = tail[k];
            }
        }

        float cw[DC];
#pragma unroll
        for (int k = 0; k < DC; ++k) {
            cw[k] = weights[static_cast<size_t>(c) * DC + k];
        }
        const float b = bias != nullptr ? bias[c] : 0.0f;

        for (int t = t0; t < t1; ++t) {
#pragma unroll
            for (int k = 0; k < NC; ++k) {
                win[k] = win[k + 1];
            }
            win[NC] = xp[t * x_tok];

            const size_t out_idx = (static_cast<size_t>(s) * n_t + t) * d_inner + c;
            float sumf = 0.0f;
#pragma unroll
            for (int k = 0; k < DC; ++k) {
                sumf += win[k] * cw[k];
            }
            if (dyn_taps != nullptr) {
                const int     head_dim = d_inner / dyn_n_heads;
                const int     h        = c / head_dim;
                const float * tp       = dyn_taps + ((static_cast<size_t>(s) * n_t + t) * dyn_n_heads + h) * DC;
                sumf += win[3] * tp[0] + win[2] * tp[1] + win[1] * tp[2] + win[0] * tp[3];
            }
            if (bias != nullptr) {
                sumf += b;
            }
            if (apply_silu) {
                sumf = op_silu(sumf);
            } else {
                if (residual_x) {
                    sumf += win[NC];
                }
                if (out_scale != 1.0f) {
                    sumf *= out_scale;
                }
                if (post_add != nullptr) {
                    sumf += post_add[out_idx];
                }
            }
            dst[out_idx] = sumf;
        }
    });
}

void ggml_sycl_ssm_conv_window(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_window_match & m,
                               bool use_direct_cache_state) {
    const ggml_tensor * state = m.concat->src[0];
    const ggml_tensor * xt    = m.concat->src[1];

    const int d_inner = m.concat->ne[1];
    const int n_t     = xt->ne[0];
    const int n_s     = m.concat->ne[2];

    GGML_ASSERT(m.conv->ne[0] == d_inner && m.conv->ne[1] == n_t && m.conv->ne[2] == n_s);

    constexpr int64_t fs = sizeof(float);
    conv_window_slots slots = {};
    int64_t           cache_seq = 0;
    if (m.set_rows != nullptr) {
        const ggml_tensor * slots_t = m.set_rows->src[2];
        const int           Kw      = (int) m.set_rows->src[0]->ne[1];
        const int64_t       slot_st = slots_t->nb[1] / fs;
        slots.n = Kw;
        for (int p = 0; p < Kw; ++p) {
            slots.dst[p]   = static_cast<float *>(slots_t->data) + p * slot_st;
            slots.s_idx[p] = n_t - p;
        }
        cache_seq = slots_t->nb[3] / fs;
    } else {
        slots.n = m.n_slots;
        for (int p = 0; p < m.n_slots; ++p) {
            const ggml_tensor * tail = m.cpy[p]->src[0];
            if (tail->op == GGML_OP_CONT) {
                tail = tail->src[0];
            }
            slots.dst[p]   = static_cast<float *>(m.cpy[p]->src[1]->data);
            slots.s_idx[p] = static_cast<int>(tail->view_offs / fs);
        }
        cache_seq = m.cpy[0]->src[1]->nb[1] / fs;
    }

    const float * bias = nullptr;
    if (m.add != nullptr) {
        const ggml_tensor * bias_t = (m.add->src[0] == m.conv) ? m.add->src[1] : m.add->src[0];
        bias = static_cast<const float *>(bias_t->data);
    }

    const float *   state_p  = static_cast<const float *>(state->data);
    const int32_t * rs_idx_p = nullptr;
    int64_t         chan_off = 0;
    int64_t         st_seq   = state->nb[2] / fs;
    if (use_direct_cache_state && m.state_get_rows != nullptr) {
        state_p  = static_cast<const float *>(m.state_get_rows->src[0]->data);
        rs_idx_p = static_cast<const int32_t *>(m.state_get_rows->src[1]->data);
        chan_off = m.state_chan_off;
        st_seq   = m.state_get_rows->src[0]->nb[1] / fs;
    }
    const float * dyn_p  = m.dyn_taps ? static_cast<const float *>(m.dyn_taps->data) : nullptr;
    const float * padd_p = m.post_add ? static_cast<const float *>(m.post_add->data) : nullptr;
    kernel_ssm_conv_window(*ctx.stream(), state_p, rs_idx_p, chan_off,
                           static_cast<const float *>(xt->data), static_cast<const float *>(m.conv->src[1]->data),
                           bias, dyn_p, padd_p, static_cast<float *>(m.out->data), slots, d_inner, n_t, n_s,
                           m.dyn_n_heads, state->nb[0] / fs, state->nb[1] / fs, st_seq,
                           xt->nb[0] / fs, xt->nb[1] / fs, xt->nb[2] / fs,
                           cache_seq, m.apply_silu, m.residual_x, m.in_place, m.out_scale);
}


bool ggml_sycl_match_conv_replay(const ggml_cgraph * cgraph, int concat_idx, ggml_sycl_conv_replay_match & m) {
    static const int fuse_replay = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_REPLAY", 1);
    if (!fuse_replay || !g_ggml_sycl_fuse_conv_window || !g_ggml_sycl_enable_fusion) {
        return false;
    }

    const ggml_tensor * concat = cgraph->nodes[concat_idx];
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 1 || concat->type != GGML_TYPE_F32 ||
        (concat->flags & GGML_TENSOR_FLAG_OUTPUT) || concat->ne[3] != 1 || !ggml_is_contiguous(concat)) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, concat_idx) != 2) {
        return false;
    }

    const ggml_tensor * win = concat->src[0];
    const ggml_tensor * x   = concat->src[1];
    if (!win || !x || win->op != GGML_OP_GET_ROWS || win->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        (win->flags & GGML_TENSOR_FLAG_OUTPUT) || win->ne[3] != 1 || x->ne[3] != 1) {
        return false;
    }

    constexpr size_t fs = sizeof(float);
    const int64_t channels = concat->ne[0];
    const int64_t n_conv   = win->ne[1];
    const int64_t n_t      = x->ne[1];
    const int64_t n_seqs   = concat->ne[2];
    if (n_conv != 3 || channels <= 0 || n_t <= 0 || n_seqs <= 0 ||
        win->ne[0] != channels || win->ne[2] != n_seqs ||
        x->ne[0] != channels || x->ne[2] != n_seqs ||
        x->nb[0] != fs || (x->nb[1] % fs) != 0 || (x->nb[2] % fs) != 0) {
        return false;
    }

    const ggml_tensor * hist     = win->src[0];
    const ggml_tensor * win_cols = win->src[1];
    if (!hist || !win_cols || hist->type != GGML_TYPE_F32 || win_cols->type != GGML_TYPE_I32 ||
        hist->ne[0] != channels || hist->ne[2] != n_seqs || hist->ne[3] != 1 ||
        hist->nb[0] != fs || (hist->nb[1] % fs) != 0 || (hist->nb[2] % fs) != 0 ||
        win_cols->ne[0] != n_conv || (win_cols->ne[1] != 1 && win_cols->ne[1] != n_seqs) ||
        win_cols->ne[2] != 1 || win_cols->ne[3] != 1 || win_cols->nb[0] != sizeof(int32_t) ||
        (win_cols->nb[1] % sizeof(int32_t)) != 0) {
        return false;
    }

    // Locate win in cgraph before concat_idx and verify it has only 1 use (concat)
    int win_idx = -1;
    for (int k = concat_idx - 1; k >= std::max(0, concat_idx - 24); --k) {
        if (cgraph->nodes[k] == win) {
            win_idx = k;
            break;
        }
    }
    if (win_idx < 0 || ggml_node_get_use_count(cgraph, win_idx) != 1) {
        return false;
    }

    ggml_sycl_conv_replay_match r;
    r.win_get_rows = win;
    r.win_idx      = win_idx;
    r.concat       = concat;
    r.concat_idx   = concat_idx;

    // Optional build_rs GET_ROWS(conv_states_all, rs_s_copy) elision when n_seqs == 1
    if (n_seqs == 1) {
        const ggml_tensor * cur     = hist;
        size_t              tot_off = 0;
        while (cur && (cur->op == GGML_OP_VIEW || cur->op == GGML_OP_RESHAPE)) {
            if (cur->op == GGML_OP_VIEW) {
                tot_off += cur->view_offs;
            }
            cur = cur->src[0];
        }
        if (cur && cur->op == GGML_OP_GET_ROWS && (cur->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            cur->type == GGML_TYPE_F32 && cur->src[0] && cur->src[1] &&
            cur->src[0]->type == GGML_TYPE_F32 && cur->src[1]->type == GGML_TYPE_I32 &&
            cur->src[0]->ne[2] == 1 && cur->src[0]->ne[3] == 1 &&
            cur->src[0]->nb[0] == fs && (cur->src[0]->nb[1] % fs) == 0 &&
            cur->src[1]->ne[0] == 1 && ggml_is_contiguous(cur->src[1]) &&
            (tot_off % fs) == 0 && hist->nb[1] == (size_t) channels * fs) {
            for (int k = win_idx - 1; k >= std::max(0, win_idx - 32); --k) {
                if (cgraph->nodes[k] == cur) {
                    if (ggml_node_get_use_count(cgraph, k) == 1) {
                        r.hist_get_rows = cur;
                        r.hist_idx      = k;
                        r.hist_blk_off  = (int64_t) (tot_off / fs);
                    }
                    break;
                }
            }
        }
    }

    // Scan forward from concat_idx + 1 to find CPY(tail, hist_dst), CONT(TRANSPOSE(concat)), SSM_CONV
    const int end = std::min(cgraph->n_nodes, concat_idx + 128);
    const ggml_tensor * tail_view  = nullptr;
    const ggml_tensor * trans_view = nullptr;
    for (int j = concat_idx + 1; j < end && r.conv == nullptr; ++j) {
        ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->src[0] == concat && tail_view == nullptr &&
            (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, j) == 1) {
            if (n->ne[0] == channels && n->ne[1] >= 1 && n->ne[1] <= n_conv + n_t &&
                n->ne[2] == n_seqs && n->ne[3] == 1 &&
                n->nb[0] == fs && n->nb[1] == concat->nb[1] && n->nb[2] == concat->nb[2] &&
                (n->view_offs % concat->nb[1]) == 0) {
                const int64_t col0 = (int64_t) (n->view_offs / concat->nb[1]);
                if (col0 + n->ne[1] == n_conv + n_t) {
                    tail_view   = n;
                    r.tail_col0 = col0;
                    r.n_dst     = n->ne[1];
                }
            }
        } else if (n->op == GGML_OP_TRANSPOSE && n->src[0] == concat && trans_view == nullptr &&
                   (n->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_node_get_use_count(cgraph, j) == 1) {
            if (n->ne[0] == n_conv + n_t && n->ne[1] == channels && n->ne[2] == n_seqs && n->ne[3] == 1) {
                trans_view = n;
            }
        } else if (n->op == GGML_OP_CPY && tail_view != nullptr && n->src[0] == tail_view && r.cpy == nullptr) {
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                return false;
            }
            const ggml_tensor * dst = n->src[1];
            if (!dst || dst->type != GGML_TYPE_F32 ||
                dst->ne[0] != channels || dst->ne[1] != r.n_dst || dst->ne[2] != n_seqs || dst->ne[3] != 1 ||
                dst->nb[0] != fs || (dst->nb[1] % fs) != 0 || (dst->nb[2] % fs) != 0) {
                return false;
            }
            r.cpy = n;
        } else if (n->op == GGML_OP_CONT && trans_view != nullptr && n->src[0] == trans_view && r.cont == nullptr) {
            if ((n->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 || ggml_node_get_use_count(cgraph, j) != 1) {
                return false;
            }
            r.cont = n;
        } else if (n->op == GGML_OP_SSM_CONV && r.cont != nullptr && n->src[0] == r.cont) {
            r.conv     = n;
            r.conv_idx = j;
        }
    }

    if (r.cpy == nullptr || r.cont == nullptr || r.conv == nullptr) {
        return false;
    }

    const ggml_tensor * weights = r.conv->src[1];
    if (!weights || weights->type != GGML_TYPE_F32 || weights->ne[0] != n_conv + 1 ||
        weights->ne[1] != channels || !ggml_is_contiguous(weights) ||
        r.conv->type != GGML_TYPE_F32 ||
        r.conv->ne[0] != channels || r.conv->ne[1] != n_t || r.conv->ne[2] != n_seqs ||
        r.conv->nb[0] != fs || (r.conv->nb[1] % fs) != 0 || (r.conv->nb[2] % fs) != 0) {
        return false;
    }

    const ggml_tensor * cache    = conv_window_base(r.cpy->src[1]);
    const ggml_tensor * x_base   = conv_window_base(x);
    const ggml_tensor * w_base   = conv_window_base(weights);
    const ggml_tensor * h_base   = conv_window_base(hist);
    const ggml_tensor * wc_base  = conv_window_base(win_cols);
    const ggml_tensor * hist_dst = r.cpy->src[1];
    if (x_base == cache || w_base == cache || wc_base == cache) {
        return false;
    }
    if (h_base == cache) {
        if (n_seqs > 1) {
            const bool disjoint_seqs =
                hist == hist_dst ||
                (hist->view_offs == hist_dst->view_offs && hist->nb[1] == hist_dst->nb[1] &&
                 hist->nb[2] == hist_dst->nb[2] &&
                 hist->nb[2] >= (size_t) std::max(hist->ne[1], hist_dst->ne[1]) * hist->nb[1]);
            if (!disjoint_seqs) {
                return false;
            }
        } else if ((hist->view_offs % ((size_t) channels * fs)) != (hist_dst->view_offs % ((size_t) channels * fs))) {
            return false;
        }
    }

    // Check optional 1D per-channel bias + SiLU epilogue
    const ggml_tensor * bias_t = nullptr;
    if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_tensor * add_n = cgraph->nodes[r.conv_idx + 1];
        const ggml_tensor * bt = (add_n->src[0] == r.conv) ? add_n->src[1] : add_n->src[0];
        if (bt && bt->type == GGML_TYPE_F32 && bt->ne[0] == channels && bt->ne[1] == 1 &&
            bt->ne[2] == 1 && bt->ne[3] == 1 && ggml_is_contiguous(bt) && conv_window_base(bt) != cache) {
            r.add        = add_n;
            r.out        = cgraph->nodes[r.conv_idx + 2];
            r.last_idx   = r.conv_idx + 2;
            r.apply_silu = true;
            bias_t       = bt;
        } else {
            r.out        = r.conv;
            r.last_idx   = r.conv_idx;
            r.apply_silu = false;
        }
    } else if (ggml_sycl_can_fuse(cgraph, r.conv_idx, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        r.out        = cgraph->nodes[r.conv_idx + 1];
        r.last_idx   = r.conv_idx + 1;
        r.apply_silu = true;
    } else {
        r.out        = r.conv;
        r.last_idx   = r.conv_idx;
        r.apply_silu = false;
    }

    if (r.out->type != GGML_TYPE_F32 || r.out->nb[0] != fs || (r.out->nb[1] % fs) != 0 || (r.out->nb[2] % fs) != 0) {
        return false;
    }
    const ggml_tensor * out_base  = conv_window_base(r.out);
    const ggml_tensor * bias_base = bias_t ? conv_window_base(bias_t) : nullptr;
    if (out_base == cache || out_base == x_base || out_base == h_base || out_base == w_base || out_base == wc_base ||
        (bias_base && out_base == bias_base)) {
        return false;
    }

    // Verify no intervening compute node between win_idx (or hist_idx) and conv_idx reads/writes our buffers
    const int scan_beg = (r.hist_get_rows != nullptr) ? r.hist_idx : r.win_idx;
    const ggml_tensor * hr_src_base = r.hist_get_rows ? conv_window_base(r.hist_get_rows->src[0]) : nullptr;
    const ggml_tensor * hr_idx_base = r.hist_get_rows ? conv_window_base(r.hist_get_rows->src[1]) : nullptr;
    if (r.hist_get_rows != nullptr && hr_src_base == cache &&
        ((r.hist_blk_off % channels) != 0 || (hist_dst->view_offs % ((size_t) channels * fs)) != 0)) {
        return false;
    }
    for (int j = scan_beg + 1; j < r.conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE ||
            n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n == r.win_get_rows || n == r.concat || n == r.cpy || n == r.cont) {
            continue;
        }
        const ggml_tensor * nb = conv_window_base(n);
        if (nb == cache || (j > concat_idx && nb == x_base) || nb == h_base || nb == w_base || nb == wc_base ||
            (bias_base && nb == bias_base) ||
            (hr_src_base && nb == hr_src_base) || (hr_idx_base && nb == hr_idx_base)) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) continue;
            const ggml_tensor * sb = conv_window_base(src);
            if (sb == cache || sb == concat || sb == win || sb == r.cont ||
                (r.hist_get_rows && sb == r.hist_get_rows)) {
                return false;
            }
        }
        if (n->op == GGML_OP_CPY && n->src[1]) {
            const ggml_tensor * db = conv_window_base(n->src[1]);
            if (db == cache || (j > concat_idx && db == x_base) || db == h_base || db == w_base || db == wc_base ||
                (bias_base && db == bias_base) ||
                (hr_src_base && db == hr_src_base) || (hr_idx_base && db == hr_idx_base)) {
                return false;
            }
        }
    }

    m = r;
    return true;
}

void ggml_sycl_ssm_conv_replay(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_replay_match & m,
                               bool use_direct_cache_state) {
    constexpr int64_t fs = sizeof(float);
    const ggml_tensor * win      = m.win_get_rows;
    const ggml_tensor * hist     = win->src[0];
    const ggml_tensor * win_cols = win->src[1];
    const ggml_tensor * x        = m.concat->src[1];
    const ggml_tensor * hist_dst = m.cpy->src[1];
    const ggml_tensor * weights  = m.conv->src[1];

    const int channels = (int) m.concat->ne[0];
    const int n_t      = (int) x->ne[1];
    const int n_seqs   = (int) m.concat->ne[2];
    const int tail_c0  = (int) m.tail_col0;

    const float *   hist_p     = static_cast<const float *>(hist->data);
    const int32_t * rs_idx_p   = nullptr;
    int64_t         blk_off    = 0;
    int64_t         hist_st1   = hist->nb[1] / fs;
    int64_t         hist_st2   = hist->nb[2] / fs;
    if (use_direct_cache_state && m.hist_get_rows != nullptr && n_seqs == 1) {
        hist_p   = static_cast<const float *>(m.hist_get_rows->src[0]->data);
        rs_idx_p = static_cast<const int32_t *>(m.hist_get_rows->src[1]->data);
        blk_off  = m.hist_blk_off;
        hist_st1 = channels;
        hist_st2 = m.hist_get_rows->src[0]->nb[1] / fs;
    }

    const int32_t * wc_p       = static_cast<const int32_t *>(win_cols->data);
    const int       wc_ne1     = (int) win_cols->ne[1];
    const int64_t   wc_st1     = win_cols->nb[1] / sizeof(int32_t);
    const float *   x_p        = static_cast<const float *>(x->data);
    const int64_t   x_st1      = x->nb[1] / fs;
    const int64_t   x_st2      = x->nb[2] / fs;
    const float *   w_p        = static_cast<const float *>(weights->data);
    float *         hdst_p     = static_cast<float *>(hist_dst->data);
    const int64_t   hdst_st1   = hist_dst->nb[1] / fs;
    const int64_t   hdst_st2   = hist_dst->nb[2] / fs;
    float *         out_p      = static_cast<float *>(m.out->data);
    const int64_t   out_st1    = m.out->nb[1] / fs;
    const int64_t   out_st2    = m.out->nb[2] / fs;
    const float *   bias_p     = nullptr;
    if (m.add != nullptr) {
        const ggml_tensor * bt = (m.add->src[0] == m.conv) ? m.add->src[1] : m.add->src[0];
        bias_p = static_cast<const float *>(bt->data);
    }
    const bool apply_silu = m.apply_silu;
    const int32_t * tp_p  = (m.conv->src[2] != nullptr && n_t <= 16)
        ? static_cast<const int32_t *>(m.conv->src[2]->data)
        : nullptr;

    const size_t total = (size_t) channels * (size_t) n_seqs;
    const size_t wg    = 256;
    const size_t gsz   = ((total + wg - 1) / wg) * wg;

    ctx.stream()->parallel_for(nd_range<1>(range<1>(gsz), range<1>(wg)), [=](nd_item<1> it) {
        const size_t gid = it.get_global_id(0);
        if (gid >= total) {
            return;
        }
        const int c = (int) (gid % (size_t) channels);
        const int s = (int) (gid / (size_t) channels);

        const int32_t * wc = wc_p + (wc_ne1 > 1 ? (int64_t) s * wc_st1 : 0);
        const int32_t i0 = wc[0];
        const int32_t i1 = wc[1];
        const int32_t i2 = wc[2];

        const float * hp = rs_idx_p
            ? (hist_p + (int64_t) rs_idx_p[s] * hist_st2 + blk_off + c)
            : (hist_p + (int64_t) s * hist_st2 + c);

        // Load all 3 history values into registers BEFORE any write to hdst (100% in-place safe).
        float w0 = hp[(int64_t) i0 * hist_st1];
        float w1 = hp[(int64_t) i1 * hist_st1];
        float w2 = hp[(int64_t) i2 * hist_st1];

        const float * kw = w_p + (int64_t) c * 4;
        const float k0 = kw[0];
        const float k1 = kw[1];
        const float k2 = kw[2];
        const float k3 = kw[3];
        const float bval = bias_p ? bias_p[c] : 0.0f;

        float * hdst = hdst_p + (int64_t) s * hdst_st2 + c;
        if (0 >= tail_c0) hdst[(int64_t) (0 - tail_c0) * hdst_st1] = w0;
        if (1 >= tail_c0) hdst[(int64_t) (1 - tail_c0) * hdst_st1] = w1;
        if (2 >= tail_c0) hdst[(int64_t) (2 - tail_c0) * hdst_st1] = w2;

        const float * xp = x_p + (int64_t) s * x_st2 + c;
        float *       op = out_p + (int64_t) s * out_st2 + c;

        if (tp_p != nullptr) {
            float hist_reg[19];
            hist_reg[0] = w0;
            hist_reg[1] = w1;
            hist_reg[2] = w2;
            for (int t = 0; t < n_t; ++t) {
                const float xt = xp[(int64_t) t * x_st1];
                hist_reg[3 + t] = xt;
                const int col   = 3 + t;
                if (col >= tail_c0) {
                    hdst[(int64_t) (col - tail_c0) * hdst_st1] = xt;
                }
                const int p1 = tp_p[t];
                const int p2 = (p1 >= 0) ? tp_p[p1] : (p1 - 1);
                const int p3 = (p2 >= 0) ? tp_p[p2] : (p2 - 1);
                float sum = hist_reg[3 + p3] * k0 + hist_reg[3 + p2] * k1 + hist_reg[3 + p1] * k2 + xt * k3 + bval;
                op[(int64_t) t * out_st1] = apply_silu ? op_silu(sum) : sum;
            }
        } else {
            for (int t = 0; t < n_t; ++t) {
                const float xt = xp[(int64_t) t * x_st1];
                const int col  = 3 + t;
                if (col >= tail_c0) {
                    hdst[(int64_t) (col - tail_c0) * hdst_st1] = xt;
                }
                float sum = w0 * k0 + w1 * k1 + w2 * k2 + xt * k3 + bval;
                op[(int64_t) t * out_st1] = apply_silu ? op_silu(sum) : sum;
                w0 = w1;
                w1 = w2;
                w2 = xt;
            }
        }
    });
}
