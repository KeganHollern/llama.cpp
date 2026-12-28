#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"
#include "gated_delta_net.hpp"

#ifdef GGML_SYCL_SUPPORT_XMX
#    include "grouped-gemm-core.hpp"
#endif
#include <mutex>
#include <vector>
#include <cmath>

template <typename QKV_T>
static __dpct_inline__ float gdn_read_f32(QKV_T x) {
    if constexpr (std::is_same_v<QKV_T, float>) {
        return x;
    } else if constexpr (std::is_same_v<QKV_T, uint16_t>) {
        return sycl::bit_cast<float>((uint32_t) x << 16);
    } else {
        return static_cast<float>(x);
    }
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
#    include <sycl/ext/intel/esimd.hpp>
#    if defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_F16)
#        include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#        include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#        define GGML_SYCL_GDN_HAS_F16_XMX 1
#    endif

template <typename QKV_T, int N>
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, N> gdn_load_f32(const QKV_T * p) {
    using namespace sycl::ext::intel::esimd;
    if constexpr (std::is_same_v<QKV_T, float>) {
        return block_load<float, N>(p);
    } else {
        simd<uint16_t, N> h = block_load<uint16_t, N>(p, element_aligned);
        simd<uint32_t, N> u = convert<uint32_t>(h) << 16;
        return u.template bit_cast_view<float>();
    }
}

template <typename QKV_T = float>
static void launch_gated_delta_net_esimd(const QKV_T *   q,
                                         const QKV_T *   k,
                                         const QKV_T *   v,
                                         const float *   g,
                                         const float *   beta,
                                         const float *   curr_state,
                                         float *         dst,
                                         float *         state,
                                         int64_t         H,
                                         int64_t         n_tokens,
                                         int64_t         n_seqs,
                                         int64_t         sq1,
                                         int64_t         sq2,
                                         int64_t         sq3,
                                         int64_t         sk1,
                                         int64_t         sk2,
                                         int64_t         sk3,
                                         int64_t         sv1,
                                         int64_t         sv2,
                                         int64_t         sv3,
                                         int64_t         sb1,
                                         int64_t         sb2,
                                         int64_t         sb3,
                                         int64_t         neqk1,
                                         int64_t         rq3,
                                         float           scale,
                                         int64_t         state_slot_stride,
                                         int             K,
                                         dpct::queue_ptr stream) {
    constexpr int S_v = 128;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, S_v), sycl::range<3>(1, 1, 16)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int col      = it.get_global_id(2);
            const int h_idx    = it.get_group(1);
            const int sequence = it.get_group(0);
            const int iq1      = h_idx % (int) neqk1;
            const int iq3      = sequence / (int) rq3;

            const int64_t    head      = sequence * H + h_idx;
            simd<float, S_v> s         = block_load<float, S_v>(curr_state + head * S_v * S_v + col * S_v);
            float *          state_col = state + head * S_v * S_v + col * S_v;
            float *          attn      = dst + (sequence * n_tokens * H + h_idx) * S_v + col;

            for (int t = 0; t < n_tokens; ++t) {
                const simd<float, S_v> q_t      = gdn_load_f32<QKV_T, S_v>(q + iq3 * sq3 + t * sq2 + iq1 * sq1);
                const simd<float, S_v> k_t      = gdn_load_f32<QKV_T, S_v>(k + iq3 * sk3 + t * sk2 + iq1 * sk1);
                const float            v_val    = gdn_read_f32(v[sequence * sv3 + t * sv2 + h_idx * sv1 + col]);
                const int64_t          gb       = sequence * sb3 + t * sb2 + h_idx * sb1;
                const float            g_val    = exp(g[gb]);
                const float            beta_val = beta[gb];

                // kv = S^T k, delta = (v - g kv) beta, S = g S + k delta, attn = S^T q
                const float kv              = reduce<float>(s * k_t, std::plus<>());
                const float delta           = (v_val - g_val * kv) * beta_val;
                s                           = g_val * s + k_t * delta;
                attn[(int64_t) t * S_v * H] = reduce<float>(s * q_t, std::plus<>()) * scale;

                const int slot = (int) n_tokens - 1 - t;
                if (slot < K) {
                    block_store<float, S_v>(state_col + slot * state_slot_stride, s);
                }
            }
        });
}

// Zero-barrier C=4 multi-column ESIMD GDN (32 ESIMD threads/head, 4 cols/thread, ~48 GRFs).
// Eliminates workgroup barriers and warp shuffles while cutting q/k loads 4x vs C=1 ESIMD.
// Beats the C=4 scalar warp kernel by up to 1.28x on H > 16 (H=24, 32, 48) across Arc Pro B70.
template <bool PROLOGUE = false, typename QKV_T = float>
static void launch_gated_delta_net_esimd_c4(const QKV_T *   q,
                                            const QKV_T *   k,
                                            const QKV_T *   v,
                                            const float *   g,
                                            const float *   beta,
                                            const float *   curr_state,
                                            float *         dst,
                                            float *         state,
                                            int64_t         H,
                                            int64_t         n_tokens,
                                            int64_t         n_seqs,
                                            int64_t         sq1,
                                            int64_t         sq2,
                                            int64_t         sq3,
                                            int64_t         sk1,
                                            int64_t         sk2,
                                            int64_t         sk3,
                                            int64_t         sv1,
                                            int64_t         sv2,
                                            int64_t         sv3,
                                            int64_t         sb1,
                                            int64_t         sb2,
                                            int64_t         sb3,
                                            int64_t         neqk1,
                                            int64_t         rq3,
                                            float           scale,
                                            int64_t         state_slot_stride,
                                            int             K,
                                            float           eps,
                                            float           qk_scale,
                                            dpct::queue_ptr stream) {
    constexpr int S_v = 128;
    constexpr int C   = 4;
    constexpr int NT  = S_v / C; // 32 threads/head
    constexpr int WG  = 16;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, (size_t) NT),
                          sycl::range<3>(1, 1, WG)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int col0     = (int) it.get_global_id(2) * C;
            const int h_idx    = (int) it.get_group(1);
            const int sequence = (int) it.get_group(0);
            const int iq1      = h_idx % (int) neqk1;
            const int iq3      = sequence / (int) rq3;

            const int64_t head  = (int64_t) sequence * H + h_idx;
            const float * s_in0 = curr_state + head * S_v * S_v + (int64_t) col0 * S_v;
            simd<float, S_v> s0 = block_load<float, S_v>(s_in0);
            simd<float, S_v> s1 = block_load<float, S_v>(s_in0 + S_v);
            simd<float, S_v> s2 = block_load<float, S_v>(s_in0 + 2 * S_v);
            simd<float, S_v> s3 = block_load<float, S_v>(s_in0 + 3 * S_v);

            float * state_col0 = state + head * S_v * S_v + (int64_t) col0 * S_v;
            float * attn_base  = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v + col0;

            const QKV_T * q_base = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
            const QKV_T * k_base = k + (int64_t) iq3 * sk3 + (int64_t) iq1 * sk1;
            const QKV_T * v_base = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
            const float * g_base = g + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
            const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;

            for (int t = 0; t < (int) n_tokens; ++t) {
                simd<float, S_v> q_t = gdn_load_f32<QKV_T, S_v>(q_base + (int64_t) t * sq2);
                simd<float, S_v> k_t = gdn_load_f32<QKV_T, S_v>(k_base + (int64_t) t * sk2);
                if constexpr (PROLOGUE) {
                    const float inv_q = sycl::ext::intel::esimd::rsqrt(simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) S_v) + eps))[0];
                    const float inv_k = sycl::ext::intel::esimd::rsqrt(simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) S_v) + eps))[0];
                    q_t = (q_t * inv_q) * qk_scale;
                    k_t = (k_t * inv_k) * qk_scale;
                }
                const simd<float, 4>   vv  = gdn_load_f32<QKV_T, 4>(v_base + (int64_t) t * sv2);
                const float g_val          = sycl::ext::intel::esimd::exp(g_base[(int64_t) t * sb2]);
                const float beta_val       = b_base[(int64_t) t * sb2];

                const float d0 = ((float) vv[0] - g_val * reduce<float>(s0 * k_t, std::plus<>())) * beta_val;
                const float d1 = ((float) vv[1] - g_val * reduce<float>(s1 * k_t, std::plus<>())) * beta_val;
                const float d2 = ((float) vv[2] - g_val * reduce<float>(s2 * k_t, std::plus<>())) * beta_val;
                const float d3 = ((float) vv[3] - g_val * reduce<float>(s3 * k_t, std::plus<>())) * beta_val;

                s0 = g_val * s0 + k_t * d0;
                s1 = g_val * s1 + k_t * d1;
                s2 = g_val * s2 + k_t * d2;
                s3 = g_val * s3 + k_t * d3;

                simd<float, 4> out4;
                out4[0] = reduce<float>(s0 * q_t, std::plus<>()) * scale;
                out4[1] = reduce<float>(s1 * q_t, std::plus<>()) * scale;
                out4[2] = reduce<float>(s2 * q_t, std::plus<>()) * scale;
                out4[3] = reduce<float>(s3 * q_t, std::plus<>()) * scale;
                block_store<float, 4>(attn_base + (int64_t) t * S_v * H, out4);

                const int slot = (int) n_tokens - 1 - t;
                if (slot < K) {
                    float * dst_s = state_col0 + (int64_t) slot * state_slot_stride;
                    block_store<float, S_v>(dst_s,           s0);
                    block_store<float, S_v>(dst_s + S_v,     s1);
                    block_store<float, S_v>(dst_s + 2 * S_v, s2);
                    block_store<float, S_v>(dst_s + 3 * S_v, s3);
                }
            }
        });
}

#endif

// Warps per work-group. 2 is 13% faster than 4 at 4 columns per warp on Arc Pro B70.
static constexpr int gdn_warps = 2;
// State columns per warp when there are enough heads, see launch_gated_delta_net.
static constexpr int gdn_cols_wide = 4;

// replay: pending tokens to run before the new ones (see ggml_gated_delta_net_ext)
struct gdn_replay_args {
    const float *   pk;    // [S_v, H_k, n_pend, n_seqs]
    const float *   pv;    // [S_v, H, n_pend, n_seqs]
    const float *   pgb;   // [g0, H, 2*n_pend, n_seqs], gates then betas
    const int32_t * n_rep; // [n_seqs]
    int64_t         sk1, sk2, sk3; // head, token and seq strides in floats
    int64_t         sv1, sv2, sv3;
    int64_t         sg1, sg2, sg3;
    int             n_pend;
    bool            keep;  // write the state after the replay, not the final one

    // optional (not KDA): store the k, v, g, beta inputs of the new tokens as pending (fused cpys)
    float *         st[4];
    int64_t         st2[4]; // token stride in floats
    int64_t         st3[4]; // seq stride in floats

    // optional prologue (in-register q/k RMS_NORM + SCALE) & direct pending-cache row lookup
    float           eps;
    float           qk_scale;
    const int32_t * pend_rows; // [n_seqs] cache row index when reading spk/spv/spgb directly

    // optional extended replay + tree DFS: n_rep layout [65, n_seqs] = [n_r, rep_idx[0..31], tree_parent[0..31]]
    bool            has_ext;
    float *         fork_buf;  // [8, n_seqs, H, S_v, S_v] device scratch for tree state forks
};

struct gdn_fork_scratch {
    dpct::queue_ptr stream = nullptr;
    sycl::context   ctx;
    sycl::device    dev;
    float *         ptr    = nullptr;
    size_t          elems  = 0;
};

static float * gdn_get_fork_buf(dpct::queue_ptr stream, size_t need_elems) {
    static std::mutex mtx;
    static std::vector<gdn_fork_scratch> pool;
    std::lock_guard<std::mutex> lock(mtx);
    for (auto & e : pool) {
        if (e.stream == stream) {
            if (e.elems < need_elems) {
                if (e.ptr != nullptr) {
                    sycl::free(e.ptr, e.ctx);
                }
                e.ptr   = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
                e.elems = need_elems;
            }
            return e.ptr;
        }
    }
    gdn_fork_scratch e;
    e.stream = stream;
    e.ctx    = stream->get_context();
    e.dev    = stream->get_device();
    e.ptr    = sycl::malloc_device<float>(need_elems, e.dev, e.ctx);
    e.elems  = need_elems;
    pool.push_back(e);
    return e.ptr;
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// Zero-barrier (or 1-barrier for in-place direct pending cache replay) C=4 multi-column ESIMD GDN
// with speculative replay, optional in-register q/k rms_norm+scale prologue, and fused pending-input stores.
#if defined(GGML_SYCL_GDN_HAS_F16_XMX)
// Tile-contiguous FP16 hi+lo Xe2 XMX (DPAS) chunked WY-representation GATED_DELTA_NET prefill kernel.
// C=16, D=128, V=16 (8 value slices/head -> 128 WGs for H=16 = 4 WGs/Xe2-core in 1 wave), WG=8, grf_size<128>.
// Total SLM = 31,872 B (< 32 KiB -> 4 resident WGs per 128 KiB Xe2 core).
// Uses FP16 hi+lo residual splitting on state S, K, P, inv, delta, solved, u_dec for full FP32 accuracy.
template <bool PROLOGUE = false, typename QKV_T = float>
static void launch_gated_delta_net_chunk_xmx_v16(const QKV_T *   q,
                                             const QKV_T *   k,
                                             const QKV_T *   v,
                                             const float *   g,
                                             const float *   beta,
                                             const float *   curr_state,
                                             float *         dst,
                                             float *         state,
                                             int64_t         H,
                                             int64_t         n_tokens,
                                             int64_t         n_seqs,
                                             int64_t         sq1,
                                             int64_t         sq2,
                                             int64_t         sq3,
                                             int64_t         sk1,
                                             int64_t         sk2,
                                             int64_t         sk3,
                                             int64_t         sv1,
                                             int64_t         sv2,
                                             int64_t         sv3,
                                             int64_t         sb1,
                                             int64_t         sb2,
                                             int64_t         sb3,
                                             int64_t         neqk1,
                                             int64_t         rq3,
                                             float           scale,
                                             float           eps,
                                             float           qk_scale,
                                             gdn_replay_args rep,
                                             dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using half    = sycl::half;

    constexpr int D  = 128;
    constexpr int C  = 16;
    constexpr int V  = 16;
    constexpr int NV = D / V; // 8 slices of 16 value columns
    constexpr int WG = 8;

    // SLM layout (total 31,872 B <= 32 KiB -> 4 WGs per 128 KiB Xe2 core)
    constexpr uint32_t SLM_Q_A_HI    = 0u;                          // [2 th][8 kb][8x16 half]      = 4096 B
    constexpr uint32_t SLM_K_A_HI    = SLM_Q_A_HI    + 4096u;       // [2 th][8 kb][8x16 half]      = 4096 B
    constexpr uint32_t SLM_K_A_LO    = SLM_K_A_HI    + 4096u;       // [2 th][8 kb][8x16 half]      = 4096 B
    constexpr uint32_t SLM_K_BT_HI   = SLM_K_A_LO    + 4096u;       // [8 kb][8 k-pair][16 t] u32   = 4096 B
    constexpr uint32_t SLM_K_BT_LO   = SLM_K_BT_HI   + 4096u;       // [8 kb][8 k-pair][16 t] u32   = 4096 B
    constexpr uint32_t SLM_S_BT_HI   = SLM_K_BT_LO   + 4096u;       // [8 kb][8 d-pair][16 v] u32   = 4096 B
    constexpr uint32_t SLM_S_BT_LO   = SLM_S_BT_HI   + 4096u;       // [8 kb][8 d-pair][16 v] u32   = 4096 B
    constexpr uint32_t SLM_LOWER     = SLM_S_BT_LO   + 4096u;       // [16][16] f32                 = 1024 B
    constexpr uint32_t SLM_PREFIX    = SLM_LOWER     + 1024u;       // [16] f32                     =   64 B
    constexpr uint32_t SLM_BETA      = SLM_PREFIX    +   64u;       // [16] f32                     =   64 B
    constexpr uint32_t SLM_P_A_HI    = SLM_BETA      +   64u;       // [2 th][8x16 half]            =  512 B
    constexpr uint32_t SLM_P_A_LO    = SLM_P_A_HI    +  512u;       // [2 th][8x16 half]            =  512 B
    constexpr uint32_t SLM_DELTA_HI  = SLM_P_A_LO    +  512u;       // [8 t-pair][16 v] u32         =  512 B
    constexpr uint32_t SLM_DELTA_LO  = SLM_DELTA_HI  +  512u;       // [8 t-pair][16 v] u32         =  512 B
    constexpr uint32_t SLM_BYTES     = SLM_DELTA_LO  +  512u;       // 31,872 B

    // Post-Phase-2 aliases (SLM_K_BT_HI/LO and SLM_S_BT_HI/LO are dead after Phase 2 barrier)
    constexpr uint32_t SLM_K_B_HI    = SLM_K_BT_HI;                 // [8 kb][8 t-pair][16 d] u32   = 4096 B
    constexpr uint32_t SLM_K_B_LO    = SLM_K_BT_LO;                 // [8 kb][8 t-pair][16 d] u32   = 4096 B
    constexpr uint32_t SLM_INV_A_HI  = SLM_S_BT_HI;                 // [2 th][8x16 half]            =  512 B
    constexpr uint32_t SLM_INV_A_LO  = SLM_INV_A_HI  +  512u;       // [2 th][8x16 half]            =  512 B
    constexpr uint32_t SLM_SOLVED_HI = SLM_INV_A_LO  +  512u;       // [8 t-pair][16 v] u32         =  512 B
    constexpr uint32_t SLM_SOLVED_LO = SLM_SOLVED_HI +  512u;       // [8 t-pair][16 v] u32         =  512 B
    constexpr uint32_t SLM_UDEC_T_HI = SLM_SOLVED_LO +  512u;       // [2 v8][8x16 half]            =  512 B
    constexpr uint32_t SLM_UDEC_T_LO = SLM_UDEC_T_HI +  512u;       // [2 v8][8x16 half]            =  512 B

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<128> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, (size_t) (NV * WG)),
                              sycl::range<3>(1, 1, (size_t) WG)),
            props,
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                slm_init<SLM_BYTES>();

                const int sequence = (int) it.get_group(0);
                const int h_idx    = (int) it.get_group(1);
                const int v_slice  = (int) it.get_group(2);
                const int lid      = (int) it.get_local_id(2);
                const int v0       = v_slice * V;

                const int iq1 = h_idx % (int) neqk1;
                const int iq3 = sequence / (int) rq3;
                const int64_t head = (int64_t) sequence * H + h_idx;

                const QKV_T * q_base = q    + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
                const QKV_T * k_base = k    + (int64_t) iq3 * sk3 + (int64_t) iq1 * sk1;
                const QKV_T * v_base = v    + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + v0;
                const float * g_base = g    + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
                const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
                float * attn_base    = dst  + ((int64_t) sequence * n_tokens * H + h_idx) * D + v0;

                // Thread lid owns [v8_s*8 .. +7][kb_s*16 .. +31] of S_mem[V=16][D=128]:
                // only 256 floats (16 GRFs) per thread!
                const int v8_s   = lid & 1;         // 0 (v=0..7) or 1 (v=8..15)
                const int kb_s   = (lid >> 1) * 2;  // 0, 2, 4, 6
                const int sv_off = v8_s * 8;
                const int sd_off = kb_s * 16;

                simd<float, 128> S0, S1;
                const float * s_in = curr_state + head * (D * D) + (int64_t) (v0 + sv_off) * D + sd_off;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simd<float, 32> row = block_load<float, 32>(s_in + (size_t) i * D);
                    S0.template select<16, 1>(i * 16) = row.template select<16, 1>(0);
                    S1.template select<16, 1>(i * 16) = row.template select<16, 1>(16);
                }

                // Write 8x16 float block (v=0..7 or v=8..15) into half of a 16x16 VNNI B^T tile [8 k-pairs][16 v]
                auto store_half_vnni_bt = [](uint32_t slm_hi, uint32_t slm_lo, int v8, const simd<float, 128> & x) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> xh = convert<half>(x);
                    simd<half, 128> xl = convert<half>(x - convert<float>(xh));
                    auto uh = xh.template bit_cast_view<uint32_t>();
                    auto ul = xl.template bit_cast_view<uint32_t>();
                    simd<uint32_t, 64> vh, vl;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        vh.template select<8, 8>(n) = uh.template select<8, 1>(n * 8);
                        vl.template select<8, 8>(n) = ul.template select<8, 1>(n * 8);
                    }
                    // Store each k-pair 8 v-cols into [p][v8*8 .. +7]
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t po = (uint32_t) (p * 64 + v8 * 32);
                        slm_block_store<uint32_t, 8>(slm_hi + po, simd<uint32_t, 8>(vh.template select<8, 1>(p * 8)));
                        slm_block_store<uint32_t, 8>(slm_lo + po, simd<uint32_t, 8>(vl.template select<8, 1>(p * 8)));
                    }
                };

                auto dpas3 = [](simd<float, 128> & acc,
                                const simd<half, 256> & bh, const simd<half, 256> & bl,
                                const simd<half, 128> & ah, const simd<half, 128> & al) [[intel::sycl_explicit_simd]] {
                    acc = xmx::dpas<8, 8, float, float>(acc, bh, al);
                    acc = xmx::dpas<8, 8, float, float>(acc, bl, ah);
                    acc = xmx::dpas<8, 8, float, float>(acc, bh, ah);
                };


                // Optional replay of kept pending tokens (e.g. DFlash2 prefill when n_r > 0; 0 cost when n_r == 0)
                const int32_t * nr_row = (rep.n_rep != nullptr) ? (rep.n_rep + (rep.has_ext ? (int64_t) sequence * 65 : (int64_t) sequence)) : nullptr;
                const int n_r = (nr_row != nullptr) ? nr_row[0] : 0;
                if (n_r > 0) {
                    const int     kb_g     = lid >> 1;
                    const int64_t p_seq    = (rep.pend_rows != nullptr) ? (int64_t) rep.pend_rows[sequence] : (int64_t) sequence;
                    const float * pk_base  = rep.pk  + p_seq * rep.sk3 + (int64_t) iq1   * rep.sk1;
                    const float * pv_base  = rep.pv  + p_seq * rep.sv3 + (int64_t) h_idx * rep.sv1 + v0;
                    const float * pgb_base = rep.pgb + p_seq * rep.sg3 + (int64_t) h_idx * rep.sg1;
                    for (int rt = 0; rt < n_r; ++rt) {
                        const int rslot = (rep.has_ext && rt < 32) ? nr_row[1 + rt] : rt;
                        simd<float, 32> kt32 = block_load<float, 32>(pk_base + (int64_t) rslot * rep.sk2 + sd_off);
                        const simd<float, 16> kt0  = kt32.template select<16, 1>(0);
                        const simd<float, 16> kt1  = kt32.template select<16, 1>(16);
                        simd<float, 8> pdot;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            pdot[i] = reduce<float>(simd<float, 16>(S0.template select<16, 1>(i * 16)) * kt0, std::plus<>()) +
                                      reduce<float>(simd<float, 16>(S1.template select<16, 1>(i * 16)) * kt1, std::plus<>());
                        }
                        slm_block_store<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + kb_g) * 32), pdot);
                        barrier();
                        simd<float, 8> dot =
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 0) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 1) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 2) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 3) * 32));
                        const float g_val    = sycl::ext::intel::esimd::exp(simd<float, 1>(pgb_base[(int64_t) rslot * rep.sg2]))[0];
                        const float beta_val = pgb_base[(int64_t) (rep.n_pend + rslot) * rep.sg2];
                        const simd<float, 8> vv = block_load<float, 8>(pv_base + (int64_t) rslot * rep.sv2 + sv_off);
                        const simd<float, 8> d  = (vv - g_val * dot) * beta_val;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            S0.template select<16, 1>(i * 16) = g_val * S0.template select<16, 1>(i * 16) + kt0 * d[i];
                            S1.template select<16, 1>(i * 16) = g_val * S1.template select<16, 1>(i * 16) + kt1 * d[i];
                        }
                        barrier();
                    }
                }

                for (int t0 = 0; t0 < (int) n_tokens; t0 += C) {
                    const int valid = ((int) n_tokens - t0 < C) ? ((int) n_tokens - t0) : C;

                    // Phase 1a: spill current S_reg into tile-contiguous VNNI SLM_S_BT_HI/LO [8 kb]
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) (kb_s * 512),       SLM_S_BT_LO + (uint32_t) (kb_s * 512),       v8_s, S0);
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) ((kb_s + 1) * 512), SLM_S_BT_LO + (uint32_t) ((kb_s + 1) * 512), v8_s, S1);

                    // Phase 1b: each thread loads 2 tokens (2*lid, 2*lid+1) into SLM_Q_A_HI and SLM_K_A_HI/LO
                    const int t_even = lid * 2;
                    const int t_odd  = lid * 2 + 1;
                    const int th     = lid >> 2;
                    const int r_even = (lid & 3) * 2;

                    simd<half, D> qh0 = 0, qh1 = 0;
                    simd<half, D> kh0 = 0, kl0 = 0, kh1 = 0, kl1 = 0;
                    if (t_even < valid) {
                        simd<float, D> q_t = gdn_load_f32<QKV_T, D>(q_base + (int64_t) (t0 + t_even) * sq2);
                        simd<float, D> k_t = gdn_load_f32<QKV_T, D>(k_base + (int64_t) (t0 + t_even) * sk2);
                        if constexpr (PROLOGUE) {
                            const float inv_q = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            const float inv_k = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            q_t = (q_t * inv_q) * qk_scale;
                            k_t = (k_t * inv_k) * qk_scale;
                        }
                        qh0 = convert<half>(q_t);
                        kh0 = convert<half>(k_t);
                        kl0 = convert<half>(k_t - convert<float>(kh0));
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_even * 4), g_base[(int64_t) (t0 + t_even) * sb2]);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_even * 4), b_base[(int64_t) (t0 + t_even) * sb2]);
                    } else {
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_even * 4), 0.0f);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_even * 4), 0.0f);
                    }
                    if (t_odd < valid) {
                        simd<float, D> q_t = gdn_load_f32<QKV_T, D>(q_base + (int64_t) (t0 + t_odd) * sq2);
                        simd<float, D> k_t = gdn_load_f32<QKV_T, D>(k_base + (int64_t) (t0 + t_odd) * sk2);
                        if constexpr (PROLOGUE) {
                            const float inv_q = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            const float inv_k = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            q_t = (q_t * inv_q) * qk_scale;
                            k_t = (k_t * inv_k) * qk_scale;
                        }
                        qh1 = convert<half>(q_t);
                        kh1 = convert<half>(k_t);
                        kl1 = convert<half>(k_t - convert<float>(kh1));
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_odd * 4), g_base[(int64_t) (t0 + t_odd) * sb2]);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_odd * 4), b_base[(int64_t) (t0 + t_odd) * sb2]);
                    } else {
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_odd * 4), 0.0f);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_odd * 4), 0.0f);
                    }

#pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const uint32_t tile_off = (uint32_t) ((th * 8 + kb) * 256 + r_even * 32);
                        simd<half, 32> qpair, khpair, klpair;
                        qpair.template select<16, 1>(0)   = qh0.template select<16, 1>(kb * 16);
                        qpair.template select<16, 1>(16)  = qh1.template select<16, 1>(kb * 16);
                        khpair.template select<16, 1>(0)  = kh0.template select<16, 1>(kb * 16);
                        khpair.template select<16, 1>(16) = kh1.template select<16, 1>(kb * 16);
                        klpair.template select<16, 1>(0)  = kl0.template select<16, 1>(kb * 16);
                        klpair.template select<16, 1>(16) = kl1.template select<16, 1>(kb * 16);
                        slm_block_store<half, 32>(SLM_Q_A_HI + tile_off, qpair);
                        slm_block_store<half, 32>(SLM_K_A_HI + tile_off, khpair);
                        slm_block_store<half, 32>(SLM_K_A_LO + tile_off, klpair);
                    }
                    barrier();

                    // Phase 1c: all 8 threads build VNNI SLM_K_BT_HI/LO[lid] + prefix sum
                    {
                        auto pack_bt = [&](uint32_t src_a, uint32_t dst_bt) [[intel::sycl_explicit_simd]] {
                            simd<half, 128> k0 = slm_block_load<half, 128>(src_a + (uint32_t) (lid * 256));
                            simd<half, 128> k1 = slm_block_load<half, 128>(src_a + (uint32_t) ((8 + lid) * 256));
                            auto u0 = k0.template bit_cast_view<uint32_t>();
                            auto u1 = k1.template bit_cast_view<uint32_t>();
                            simd<uint32_t, 128> vnni;
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                vnni.template select<8, 16>(n)     = u0.template select<8, 1>(n * 8);
                                vnni.template select<8, 16>(n + 8) = u1.template select<8, 1>(n * 8);
                            }
                            slm_block_store<uint32_t, 128>(dst_bt + (uint32_t) (lid * 512), vnni);
                        };
                        pack_bt(SLM_K_A_HI, SLM_K_BT_HI);
                        pack_bt(SLM_K_A_LO, SLM_K_BT_LO);
                    }
                    if (lid == 0) {
                        simd<float, C> gp = slm_block_load<float, C>(SLM_PREFIX);
                        float acc = 0.0f;
#pragma unroll
                        for (int t = 0; t < C; ++t) {
                            if (t < valid) {
                                acc += gp[t];
                            }
                            gp[t] = acc;
                        }
                        slm_block_store<float, C>(SLM_PREFIX, gp);
                    }
                    barrier();

                    const simd<float, C> prefix = slm_block_load<float, C>(SLM_PREFIX);
                    const simd<float, C> beta_v = slm_block_load<float, C>(SLM_BETA);

                    // Phase 2: 8-way split! Every thread runs ONLY ONE 8x16 matmul over D=128:
                    //   lid 0,1: K@K^T (3-DPAS) -> SLM_LOWER
                    //   lid 2,3: Q@K^T (2-DPAS) -> SLM_P_A_HI/LO
                    //   lid 4,5: Q@S   (2-DPAS) -> base_out (held in registers!)
                    //   lid 6,7: K@S   (3-DPAS) -> delta -> VNNI SLM_DELTA_HI/LO
                    simd<float, 128> base_out = 0.0f;
                    if (lid < 2) {
                        const int th_i = lid;
                        const int tr0  = th_i * 8;
                        simd<float, 128> kk = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> ah = slm_block_load<half, 128>(SLM_K_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 128> al = slm_block_load<half, 128>(SLM_K_A_LO + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> bh = slm_block_load<half, 256>(SLM_K_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> bl = slm_block_load<half, 256>(SLM_K_BT_LO + (uint32_t) (kb * 512));
                            dpas3(kk, bh, bl, ah, al);
                        }
                        const simd<int32_t, 16> c_idx(0, 1);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rr = tr0 + r;
                            simd<float, 16> row = 0.0f;
                            if (rr < valid) {
                                simd<float, 16> diff = simd<float, 16>(prefix[rr]) - prefix;
                                simd_mask<16> m = c_idx < rr;
                                diff.merge(0.0f, !m);
                                row = kk.template select<16, 1>(r * 16) * sycl::ext::intel::esimd::exp(diff) * beta_v[rr];
                                row.merge(0.0f, !m);
                            }
                            slm_block_store<float, 16>(SLM_LOWER + (uint32_t) (rr * 64), row);
                        }
                    } else if (lid < 4) {
                        const int th_i = lid - 2;
                        const int tr0  = th_i * 8;
                        simd<float, 128> qk = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> ah = slm_block_load<half, 128>(SLM_Q_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> bh = slm_block_load<half, 256>(SLM_K_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> bl = slm_block_load<half, 256>(SLM_K_BT_LO + (uint32_t) (kb * 512));
                            qk = xmx::dpas<8, 8, float, float>(qk, bl, ah);
                            qk = xmx::dpas<8, 8, float, float>(qk, bh, ah);
                        }
                        const simd<int32_t, 16> c_idx(0, 1);
                        simd<half, 128> ph = 0, pl = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rr = tr0 + r;
                            if (rr < valid) {
                                simd<float, 16> diff = simd<float, 16>(prefix[rr]) - prefix;
                                simd_mask<16> m = c_idx <= rr;
                                diff.merge(0.0f, !m);
                                simd<float, 16> row = qk.template select<16, 1>(r * 16) * sycl::ext::intel::esimd::exp(diff);
                                row.merge(0.0f, !m);
                                simd<half, 16> rh = convert<half>(row);
                                ph.template select<16, 1>(r * 16) = rh;
                                pl.template select<16, 1>(r * 16) = convert<half>(row - convert<float>(rh));
                            }
                        }
                        slm_block_store<half, 128>(SLM_P_A_HI + (uint32_t) (th_i * 256), ph);
                        slm_block_store<half, 128>(SLM_P_A_LO + (uint32_t) (th_i * 256), pl);
                    } else if (lid < 6) {
                        const int th_i = lid - 4;
                        const int tr0  = th_i * 8;
                        simd<float, 128> qs = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> qa = slm_block_load<half, 128>(SLM_Q_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            qs = xmx::dpas<8, 8, float, float>(qs, sl, qa);
                            qs = xmx::dpas<8, 8, float, float>(qs, sh, qa);
                        }
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t]))[0];
                                base_out.template select<16, 1>(r * 16) = qs.template select<16, 1>(r * 16) * dec;
                            }
                        }
                    } else {
                        const int th_i = lid - 6;
                        const int tr0  = th_i * 8;
                        simd<float, 128> ks = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> kh = slm_block_load<half, 128>(SLM_K_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 128> kl = slm_block_load<half, 128>(SLM_K_A_LO + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            dpas3(ks, sh, sl, kh, kl);
                        }
                        simd<uint32_t, 64> dh_vnni, dl_vnni;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r0 = p * 2, r1 = p * 2 + 1;
                            const int t_a = tr0 + r0, t_b = tr0 + r1;
                            simd<float, 16> dr0 = 0.0f, dr1 = 0.0f;
                            if (t_a < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_a]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + (int64_t) (t0 + t_a) * sv2);
                                dr0 = (vv - dec * ks.template select<16, 1>(r0 * 16)) * beta_v[t_a];
                            }
                            if (t_b < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_b]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + (int64_t) (t0 + t_b) * sv2);
                                dr1 = (vv - dec * ks.template select<16, 1>(r1 * 16)) * beta_v[t_b];
                            }
                            simd<half, 16> h0 = convert<half>(dr0), l0 = convert<half>(dr0 - convert<float>(h0));
                            simd<half, 16> h1 = convert<half>(dr1), l1 = convert<half>(dr1 - convert<float>(h1));
                            dh_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(h0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(h1.template bit_cast_view<uint16_t>())) << 16);
                            dl_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(l0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(l1.template bit_cast_view<uint16_t>())) << 16);
                        }
                        slm_block_store<uint32_t, 64>(SLM_DELTA_HI + (uint32_t) (th_i * 256), dh_vnni);
                        slm_block_store<uint32_t, 64>(SLM_DELTA_LO + (uint32_t) (th_i * 256), dl_vnni);
                    }
                    barrier();

                    // Phase 3: (a) forward substitution inv = (I+A)^-1 -> SLM_INV_A_HI/LO (aliased in SLM_S_BT)
                    //          (b) pack SLM_K_B_HI/LO[lid] from SLM_K_A_HI/LO (aliased in SLM_K_BT)
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const int row = lid + ri * 8;
                        simd<float, 16> x = -slm_block_load<float, 16>(SLM_LOWER + (uint32_t) (row * 64));
                        x[row] = 1.0f;
                        for (int pivot = row - 1; pivot > 0; --pivot) {
                            const float xp = x[pivot];
                            simd<float, 16> lp = slm_block_load<float, 16>(SLM_LOWER + (uint32_t) (pivot * 64));
                            x -= xp * lp;
                        }
                        simd<half, 16> xh = convert<half>(x);
                        simd<half, 16> xl = convert<half>(x - convert<float>(xh));
                        slm_block_store<half, 16>(SLM_INV_A_HI + (uint32_t) (row * 32), xh);
                        slm_block_store<half, 16>(SLM_INV_A_LO + (uint32_t) (row * 32), xl);
                    }
                    {
                        auto pack_kb = [&](uint32_t src_a, uint32_t dst_kb) [[intel::sycl_explicit_simd]] {
                            simd<half, 128> k0 = slm_block_load<half, 128>(src_a + (uint32_t) (lid * 256));
                            simd<half, 128> k1 = slm_block_load<half, 128>(src_a + (uint32_t) ((8 + lid) * 256));
                            auto u0 = k0.template bit_cast_view<uint16_t>();
                            auto u1 = k1.template bit_cast_view<uint16_t>();
                            simd<uint32_t, 128> vnni;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                vnni.template select<16, 1>(p * 16) =
                                    convert<uint32_t>(simd<uint16_t, 16>(u0.template select<16, 1>((2 * p) * 16))) |
                                    (convert<uint32_t>(simd<uint16_t, 16>(u0.template select<16, 1>((2 * p + 1) * 16))) << 16);
                                vnni.template select<16, 1>((p + 4) * 16) =
                                    convert<uint32_t>(simd<uint16_t, 16>(u1.template select<16, 1>((2 * p) * 16))) |
                                    (convert<uint32_t>(simd<uint16_t, 16>(u1.template select<16, 1>((2 * p + 1) * 16))) << 16);
                            }
                            slm_block_store<uint32_t, 128>(dst_kb + (uint32_t) (lid * 512), vnni);
                        };
                        pack_kb(SLM_K_A_HI, SLM_K_B_HI);
                        pack_kb(SLM_K_A_LO, SLM_K_B_LO);
                    }
                    barrier();

                    // Phase 4a: lid 0,1 compute solved = inv @ delta (3-DPAS) -> VNNI SLM_SOLVED & transposed SLM_UDEC_T
                    const float p_end = prefix[valid - 1];
                    if (lid < 2) {
                        const int th_i = lid;
                        const int tr0  = th_i * 8;
                        simd<half, 128> ih = slm_block_load<half, 128>(SLM_INV_A_HI + (uint32_t) (th_i * 256));
                        simd<half, 128> il = slm_block_load<half, 128>(SLM_INV_A_LO + (uint32_t) (th_i * 256));
                        simd<half, 256> dh = slm_block_load<half, 256>(SLM_DELTA_HI);
                        simd<half, 256> dl = slm_block_load<half, 256>(SLM_DELTA_LO);
                        simd<float, 128> sol = 0.0f;
                        dpas3(sol, dh, dl, ih, il);

                        simd<uint32_t, 64> sh_vnni, sl_vnni;
                        simd<float, 128>   udec = 0.0f;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r0 = p * 2, r1 = p * 2 + 1;
                            const int t_a = tr0 + r0, t_b = tr0 + r1;
                            simd<float, 16> sr0 = (t_a < valid) ? simd<float, 16>(sol.template select<16, 1>(r0 * 16)) : simd<float, 16>(0.0f);
                            simd<float, 16> sr1 = (t_b < valid) ? simd<float, 16>(sol.template select<16, 1>(r1 * 16)) : simd<float, 16>(0.0f);
                            simd<half, 16> h0 = convert<half>(sr0), l0 = convert<half>(sr0 - convert<float>(h0));
                            simd<half, 16> h1 = convert<half>(sr1), l1 = convert<half>(sr1 - convert<float>(h1));
                            sh_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(h0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(h1.template bit_cast_view<uint16_t>())) << 16);
                            sl_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(l0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(l1.template bit_cast_view<uint16_t>())) << 16);
                            if (t_a < valid) {
                                udec.template select<16, 1>(r0 * 16) = sr0 * (float) sycl::ext::intel::esimd::exp(simd<float, 1>(p_end - prefix[t_a]))[0];
                            }
                            if (t_b < valid) {
                                udec.template select<16, 1>(r1 * 16) = sr1 * (float) sycl::ext::intel::esimd::exp(simd<float, 1>(p_end - prefix[t_b]))[0];
                            }
                        }
                        slm_block_store<uint32_t, 64>(SLM_SOLVED_HI + (uint32_t) (th_i * 256), sh_vnni);
                        slm_block_store<uint32_t, 64>(SLM_SOLVED_LO + (uint32_t) (th_i * 256), sl_vnni);

#pragma unroll
                        for (int vc = 0; vc < 16; ++vc) {
                            simd<float, 8> col = udec.template select<8, 16>(vc);
                            simd<half, 8> ch = convert<half>(col);
                            simd<half, 8> cl = convert<half>(col - convert<float>(ch));
                            const uint32_t uo = (uint32_t) (vc * 32 + tr0 * 2);
                            slm_block_store<half, 8>(SLM_UDEC_T_HI + uo, ch);
                            slm_block_store<half, 8>(SLM_UDEC_T_LO + uo, cl);
                        }
                    }
                    barrier();

                    // Phase 4b: lid 4,5 write final output = (base_out + P @ solved) * scale
                    if (lid == 4 || lid == 5) {
                        const int th_i = lid - 4;
                        const int tr0  = th_i * 8;
                        simd<half, 128> ph = slm_block_load<half, 128>(SLM_P_A_HI + (uint32_t) (th_i * 256));
                        simd<half, 128> pl = slm_block_load<half, 128>(SLM_P_A_LO + (uint32_t) (th_i * 256));
                        simd<half, 256> sh = slm_block_load<half, 256>(SLM_SOLVED_HI);
                        simd<half, 256> sl = slm_block_load<half, 256>(SLM_SOLVED_LO);
                        dpas3(base_out, sh, sl, ph, pl);
                        base_out *= scale;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                block_store<float, 16>(attn_base + (int64_t) (t0 + t) * (D * H),
                                                       base_out.template select<16, 1>(r * 16));
                            }
                        }
                    }

                    // Phase 5: all 8 threads update their [8x32] S_reg = decay * S_reg + u_dec^T @ K (only 2 DPAS-3x!)
                    const float decay_chunk = sycl::ext::intel::esimd::exp(simd<float, 1>(p_end))[0];
                    S0 *= decay_chunk;
                    S1 *= decay_chunk;

                    simd<half, 128> uh  = slm_block_load<half, 128>(SLM_UDEC_T_HI + (uint32_t) (v8_s * 256));
                    simd<half, 128> ul  = slm_block_load<half, 128>(SLM_UDEC_T_LO + (uint32_t) (v8_s * 256));
                    simd<half, 256> k0h = slm_block_load<half, 256>(SLM_K_B_HI + (uint32_t) (kb_s * 512));
                    simd<half, 256> k0l = slm_block_load<half, 256>(SLM_K_B_LO + (uint32_t) (kb_s * 512));
                    simd<half, 256> k1h = slm_block_load<half, 256>(SLM_K_B_HI + (uint32_t) ((kb_s + 1) * 512));
                    simd<half, 256> k1l = slm_block_load<half, 256>(SLM_K_B_LO + (uint32_t) ((kb_s + 1) * 512));

                    dpas3(S0, k0h, k0l, uh, ul);
                    dpas3(S1, k1h, k1l, uh, ul);

                    barrier();
                }

                // Store final [8x32] S_reg back to state_out
                float * s_out = state + head * (D * D) + (int64_t) (v0 + sv_off) * D + sd_off;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simd<float, 32> row;
                    row.template select<16, 1>(0)  = S0.template select<16, 1>(i * 16);
                    row.template select<16, 1>(16) = S1.template select<16, 1>(i * 16);
                    block_store<float, 32>(s_out + (size_t) i * D, row);
                }
            });
    });
}

// Tile-contiguous FP16 hi+lo Xe2 XMX (DPAS) chunked WY-representation GATED_DELTA_NET prefill kernel (v4).
// C=16, D=128, V=32 (4 value slices/head -> 64 WGs for H=16, 96 for H=24, 128 for H=32 = 1 wave!), WG=8, grf_size<128>.
// Total SLM = 32,768 B (32 KiB exact -> up to 4 resident WGs per 128 KiB Xe2 core).
// Halves redundant Q/K loads, K@K^T, Q@K^T, and (I+A)^-1 work vs V=16 while preserving full FP16 hi+lo accuracy.
template <bool PROLOGUE = false, typename QKV_T = float>
static void launch_gated_delta_net_chunk_xmx_v32(const QKV_T *   q,
                                             const QKV_T *   k,
                                             const QKV_T *   v,
                                             const float *   g,
                                             const float *   beta,
                                             const float *   curr_state,
                                             float *         dst,
                                             float *         state,
                                             int64_t         H,
                                             int64_t         n_tokens,
                                             int64_t         n_seqs,
                                             int64_t         sq1,
                                             int64_t         sq2,
                                             int64_t         sq3,
                                             int64_t         sk1,
                                             int64_t         sk2,
                                             int64_t         sk3,
                                             int64_t         sv1,
                                             int64_t         sv2,
                                             int64_t         sv3,
                                             int64_t         sb1,
                                             int64_t         sb2,
                                             int64_t         sb3,
                                             int64_t         neqk1,
                                             int64_t         rq3,
                                             float           scale,
                                             float           eps,
                                             float           qk_scale,
                                             gdn_replay_args rep,
                                             dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using half    = sycl::half;

    constexpr int D  = 128;
    constexpr int C  = 16;
    constexpr int V  = 32;
    constexpr int NV = D / V; // 4 slices of 32 value columns
    constexpr int WG = 8;

    // SLM layout: 32,768 B (32 KiB exact -> 4 WGs per 128 KiB Xe2 core)
    constexpr uint32_t SLM_Q_A_HI    = 0u;                          // [2 th][8 kb][8x16 half]          = 4096 B
    constexpr uint32_t SLM_K_A_HI    = SLM_Q_A_HI    + 4096u;       // [2 th][8 kb][8x16 half]          = 4096 B
    constexpr uint32_t SLM_K_A_LO    = SLM_K_A_HI    + 4096u;       // [2 th][8 kb][8x16 half]          = 4096 B
    constexpr uint32_t SLM_K_BT_HI   = SLM_K_A_LO    + 4096u;       // [8 kb][8 k-pair][16 t] u32       = 4096 B (Ph1c..2a)
    constexpr uint32_t SLM_K_BT_LO   = SLM_K_BT_HI   + 4096u;       // [8 kb][8 k-pair][16 t] u32       = 4096 B (Ph1c..2a)
    constexpr uint32_t SLM_S_BT_HI   = SLM_K_BT_LO   + 4096u;       // [8 kb][8 d-pair][16 v] u32       = 4096 B (Ph1a..2b, reused vs=0 then vs=1)
    constexpr uint32_t SLM_S_BT_LO   = SLM_S_BT_HI   + 4096u;       // [8 kb][8 d-pair][16 v] u32       = 4096 B (Ph1a..2b, reused vs=0 then vs=1)
    constexpr uint32_t SLM_LOWER     = SLM_S_BT_LO   + 4096u;       // [16][16] f32                     = 1024 B
    constexpr uint32_t SLM_P_A_HI    = SLM_LOWER     + 1024u;       // [2 th][8x16 half]                =  512 B
    constexpr uint32_t SLM_P_A_LO    = SLM_P_A_HI    +  512u;       // [2 th][8x16 half]                =  512 B
    constexpr uint32_t SLM_DELTA_HI  = SLM_P_A_LO    +  512u;       // [2 vs][8 t-pair][16 v] u32       = 1024 B
    constexpr uint32_t SLM_DELTA_LO  = SLM_DELTA_HI  + 1024u;       // [2 vs][8 t-pair][16 v] u32       = 1024 B
    constexpr uint32_t SLM_BYTES     = SLM_DELTA_LO  + 1024u;       // 32,768 B exact!
    static_assert(SLM_BYTES == 32768u, "SLM_BYTES must be <= 32 KiB");

    // Pre-Ph2b alias: SLM_PREFIX/SLM_BETA are loaded into registers after Ph1c barrier;
    // SLM_DELTA_HI[vs=1] is not written until Ph2b (after Ph2a barrier).
    constexpr uint32_t SLM_PREFIX    = SLM_DELTA_HI + 512u;         // [16] f32 = 64 B
    constexpr uint32_t SLM_BETA      = SLM_PREFIX   +  64u;         // [16] f32 = 64 B

    // Post-Phase-2a aliases inside SLM_K_BT_HI/LO (8192 B, dead after Ph2a barrier)
    constexpr uint32_t SLM_INV_A_HI  = SLM_K_BT_HI;                 // [2 th][8x16 half]                =  512 B
    constexpr uint32_t SLM_INV_A_LO  = SLM_INV_A_HI  +  512u;       // [2 th][8x16 half]                =  512 B
    constexpr uint32_t SLM_SOLVED_HI = SLM_INV_A_LO  +  512u;       // [2 vs][8 t-pair][16 v] u32       = 1024 B
    constexpr uint32_t SLM_SOLVED_LO = SLM_SOLVED_HI + 1024u;       // [2 vs][8 t-pair][16 v] u32       = 1024 B
    constexpr uint32_t SLM_UDEC_T_HI = SLM_SOLVED_LO + 1024u;       // [4 v8][8x16 half]                = 1024 B
    constexpr uint32_t SLM_UDEC_T_LO = SLM_UDEC_T_HI + 1024u;       // [4 v8][8x16 half]                = 1024 B

    // Post-Phase-2b aliases inside SLM_S_BT_HI/LO (8192 B, dead after Ph2b barrier)
    constexpr uint32_t SLM_K_B_HI    = SLM_S_BT_HI;                 // [8 kb][8 t-pair][16 d] u32       = 4096 B
    constexpr uint32_t SLM_K_B_LO    = SLM_S_BT_LO;                 // [8 kb][8 t-pair][16 d] u32       = 4096 B

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<128> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, (size_t) (NV * WG)),
                              sycl::range<3>(1, 1, (size_t) WG)),
            props,
            [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                slm_init<SLM_BYTES>();

                const int sequence = (int) it.get_group(0);
                const int h_idx    = (int) it.get_group(1);
                const int v_slice  = (int) it.get_group(2);
                const int lid      = (int) it.get_local_id(2);
                const int v0       = v_slice * V;

                const int iq1 = h_idx % (int) neqk1;
                const int iq3 = sequence / (int) rq3;
                const int64_t head = (int64_t) sequence * H + h_idx;

                const QKV_T * q_base = q    + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
                const QKV_T * k_base = k    + (int64_t) iq3 * sk3 + (int64_t) iq1 * sk1;
                const QKV_T * v_base = v    + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + v0;
                const float * g_base = g    + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
                const float * b_base = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
                float * attn_base    = dst  + ((int64_t) sequence * n_tokens * H + h_idx) * D + v0;

                // Thread lid owns [v8_s*8 .. +7] in BOTH vs=0 (v=0..15) and vs=1 (v=16..31),
                // across [kb_s*16 .. +31] of S_mem[V=32][D=128]: 512 floats (32 GRFs) per thread.
                const int v8_s   = lid & 1;         // 0 or 1 within each 16-col V half
                const int kb_s   = (lid >> 1) * 2;  // 0, 2, 4, 6
                const int sv_off = v8_s * 8;
                const int sd_off = kb_s * 16;

                simd<float, 128> S0_v0, S1_v0, S0_v1, S1_v1;
                const float * s_in0 = curr_state + head * (D * D) + (int64_t) (v0 + sv_off) * D + sd_off;
                const float * s_in1 = s_in0 + 16 * D;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simd<float, 32> r0 = block_load<float, 32>(s_in0 + (size_t) i * D);
                    S0_v0.template select<16, 1>(i * 16) = r0.template select<16, 1>(0);
                    S1_v0.template select<16, 1>(i * 16) = r0.template select<16, 1>(16);
                    simd<float, 32> r1 = block_load<float, 32>(s_in1 + (size_t) i * D);
                    S0_v1.template select<16, 1>(i * 16) = r1.template select<16, 1>(0);
                    S1_v1.template select<16, 1>(i * 16) = r1.template select<16, 1>(16);
                }

                // Write 8x16 float block (v=0..7 or v=8..15) into half of a 16x16 VNNI B^T tile [8 k-pairs][16 v]
                auto store_half_vnni_bt = [](uint32_t slm_hi, uint32_t slm_lo, int v8, const simd<float, 128> & x) [[intel::sycl_explicit_simd]] {
                    simd<half, 128> xh = convert<half>(x);
                    simd<half, 128> xl = convert<half>(x - convert<float>(xh));
                    auto uh = xh.template bit_cast_view<uint32_t>();
                    auto ul = xl.template bit_cast_view<uint32_t>();
                    simd<uint32_t, 64> vh, vl;
#pragma unroll
                    for (int n = 0; n < 8; ++n) {
                        vh.template select<8, 8>(n) = uh.template select<8, 1>(n * 8);
                        vl.template select<8, 8>(n) = ul.template select<8, 1>(n * 8);
                    }
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t po = (uint32_t) (p * 64 + v8 * 32);
                        slm_block_store<uint32_t, 8>(slm_hi + po, simd<uint32_t, 8>(vh.template select<8, 1>(p * 8)));
                        slm_block_store<uint32_t, 8>(slm_lo + po, simd<uint32_t, 8>(vl.template select<8, 1>(p * 8)));
                    }
                };

                auto dpas3 = [](simd<float, 128> & acc,
                                const simd<half, 256> & bh, const simd<half, 256> & bl,
                                const simd<half, 128> & ah, const simd<half, 128> & al) [[intel::sycl_explicit_simd]] {
                    acc = xmx::dpas<8, 8, float, float>(acc, bh, al);
                    acc = xmx::dpas<8, 8, float, float>(acc, bl, ah);
                    acc = xmx::dpas<8, 8, float, float>(acc, bh, ah);
                };

                auto solve_vslice = [&](int vs, int th_i, int valid, float p_end, const simd<float, C> & prefix) [[intel::sycl_explicit_simd]] {
                    const int tr0 = th_i * 8;
                    simd<half, 128> ih = slm_block_load<half, 128>(SLM_INV_A_HI + (uint32_t) (th_i * 256));
                    simd<half, 128> il = slm_block_load<half, 128>(SLM_INV_A_LO + (uint32_t) (th_i * 256));
                    simd<half, 256> dh = slm_block_load<half, 256>(SLM_DELTA_HI + (uint32_t) (vs * 512));
                    simd<half, 256> dl = slm_block_load<half, 256>(SLM_DELTA_LO + (uint32_t) (vs * 512));
                    simd<float, 128> sol = 0.0f;
                    dpas3(sol, dh, dl, ih, il);

                    simd<uint32_t, 64> sh_vnni, sl_vnni;
                    simd<float, 128>   udec = 0.0f;
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int r0 = p * 2, r1 = p * 2 + 1;
                        const int t_a = tr0 + r0, t_b = tr0 + r1;
                        simd<float, 16> sr0 = (t_a < valid) ? simd<float, 16>(sol.template select<16, 1>(r0 * 16)) : simd<float, 16>(0.0f);
                        simd<float, 16> sr1 = (t_b < valid) ? simd<float, 16>(sol.template select<16, 1>(r1 * 16)) : simd<float, 16>(0.0f);
                        simd<half, 16> h0 = convert<half>(sr0), l0 = convert<half>(sr0 - convert<float>(h0));
                        simd<half, 16> h1 = convert<half>(sr1), l1 = convert<half>(sr1 - convert<float>(h1));
                        sh_vnni.template select<16, 1>(p * 16) =
                            convert<uint32_t>(simd<uint16_t, 16>(h0.template bit_cast_view<uint16_t>())) |
                            (convert<uint32_t>(simd<uint16_t, 16>(h1.template bit_cast_view<uint16_t>())) << 16);
                        sl_vnni.template select<16, 1>(p * 16) =
                            convert<uint32_t>(simd<uint16_t, 16>(l0.template bit_cast_view<uint16_t>())) |
                            (convert<uint32_t>(simd<uint16_t, 16>(l1.template bit_cast_view<uint16_t>())) << 16);
                        if (t_a < valid) {
                            udec.template select<16, 1>(r0 * 16) = sr0 * (float) sycl::ext::intel::esimd::exp(simd<float, 1>(p_end - prefix[t_a]))[0];
                        }
                        if (t_b < valid) {
                            udec.template select<16, 1>(r1 * 16) = sr1 * (float) sycl::ext::intel::esimd::exp(simd<float, 1>(p_end - prefix[t_b]))[0];
                        }
                    }
                    slm_block_store<uint32_t, 64>(SLM_SOLVED_HI + (uint32_t) (vs * 512 + th_i * 256), sh_vnni);
                    slm_block_store<uint32_t, 64>(SLM_SOLVED_LO + (uint32_t) (vs * 512 + th_i * 256), sl_vnni);

#pragma unroll
                    for (int vc = 0; vc < 16; ++vc) {
                        simd<float, 8> col = udec.template select<8, 16>(vc);
                        simd<half, 8> ch = convert<half>(col);
                        simd<half, 8> cl = convert<half>(col - convert<float>(ch));
                        const uint32_t uo = (uint32_t) ((vs * 16 + vc) * 32 + tr0 * 2);
                        slm_block_store<half, 8>(SLM_UDEC_T_HI + uo, ch);
                        slm_block_store<half, 8>(SLM_UDEC_T_LO + uo, cl);
                    }
                };


                // Optional replay of kept pending tokens (e.g. DFlash2 prefill when n_r > 0; 0 cost when n_r == 0)
                const int32_t * nr_row = (rep.n_rep != nullptr) ? (rep.n_rep + (rep.has_ext ? (int64_t) sequence * 65 : (int64_t) sequence)) : nullptr;
                const int n_r = (nr_row != nullptr) ? nr_row[0] : 0;
                if (n_r > 0) {
                    const int     kb_g     = lid >> 1;
                    const int64_t p_seq    = (rep.pend_rows != nullptr) ? (int64_t) rep.pend_rows[sequence] : (int64_t) sequence;
                    const float * pk_base  = rep.pk  + p_seq * rep.sk3 + (int64_t) iq1   * rep.sk1;
                    const float * pv_base  = rep.pv  + p_seq * rep.sv3 + (int64_t) h_idx * rep.sv1 + v0;
                    const float * pgb_base = rep.pgb + p_seq * rep.sg3 + (int64_t) h_idx * rep.sg1;
                    for (int rt = 0; rt < n_r; ++rt) {
                        const int rslot = (rep.has_ext && rt < 32) ? nr_row[1 + rt] : rt;
                        simd<float, 32> kt32 = block_load<float, 32>(pk_base + (int64_t) rslot * rep.sk2 + sd_off);
                        const simd<float, 16> kt0  = kt32.template select<16, 1>(0);
                        const simd<float, 16> kt1  = kt32.template select<16, 1>(16);
                        simd<float, 8> pdot0, pdot1;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            pdot0[i] = reduce<float>(simd<float, 16>(S0_v0.template select<16, 1>(i * 16)) * kt0, std::plus<>()) +
                                       reduce<float>(simd<float, 16>(S1_v0.template select<16, 1>(i * 16)) * kt1, std::plus<>());
                            pdot1[i] = reduce<float>(simd<float, 16>(S0_v1.template select<16, 1>(i * 16)) * kt0, std::plus<>()) +
                                       reduce<float>(simd<float, 16>(S1_v1.template select<16, 1>(i * 16)) * kt1, std::plus<>());
                        }
                        slm_block_store<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + kb_g) * 32), pdot0);
                        slm_block_store<float, 8>(SLM_LOWER + 256u + (uint32_t) ((v8_s * 4 + kb_g) * 32), pdot1);
                        barrier();
                        simd<float, 8> dot0 =
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 0) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 1) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 2) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + (uint32_t) ((v8_s * 4 + 3) * 32));
                        simd<float, 8> dot1 =
                            slm_block_load<float, 8>(SLM_LOWER + 256u + (uint32_t) ((v8_s * 4 + 0) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + 256u + (uint32_t) ((v8_s * 4 + 1) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + 256u + (uint32_t) ((v8_s * 4 + 2) * 32)) +
                            slm_block_load<float, 8>(SLM_LOWER + 256u + (uint32_t) ((v8_s * 4 + 3) * 32));
                        const float g_val    = sycl::ext::intel::esimd::exp(simd<float, 1>(pgb_base[(int64_t) rslot * rep.sg2]))[0];
                        const float beta_val = pgb_base[(int64_t) (rep.n_pend + rslot) * rep.sg2];
                        const simd<float, 8> vv0 = block_load<float, 8>(pv_base + (int64_t) rslot * rep.sv2 + sv_off);
                        const simd<float, 8> vv1 = block_load<float, 8>(pv_base + (int64_t) rslot * rep.sv2 + 16 + sv_off);
                        const simd<float, 8> d0  = (vv0 - g_val * dot0) * beta_val;
                        const simd<float, 8> d1  = (vv1 - g_val * dot1) * beta_val;
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            S0_v0.template select<16, 1>(i * 16) = g_val * S0_v0.template select<16, 1>(i * 16) + kt0 * d0[i];
                            S1_v0.template select<16, 1>(i * 16) = g_val * S1_v0.template select<16, 1>(i * 16) + kt1 * d0[i];
                            S0_v1.template select<16, 1>(i * 16) = g_val * S0_v1.template select<16, 1>(i * 16) + kt0 * d1[i];
                            S1_v1.template select<16, 1>(i * 16) = g_val * S1_v1.template select<16, 1>(i * 16) + kt1 * d1[i];
                        }
                        barrier();
                    }
                }

                for (int t0 = 0; t0 < (int) n_tokens; t0 += C) {
                    const int valid = ((int) n_tokens - t0 < C) ? ((int) n_tokens - t0) : C;

                    // Phase 1a: spill S[vs=0] into tile-contiguous VNNI SLM_S_BT_HI/LO [8 kb]
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) (kb_s * 512),       SLM_S_BT_LO + (uint32_t) (kb_s * 512),       v8_s, S0_v0);
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) ((kb_s + 1) * 512), SLM_S_BT_LO + (uint32_t) ((kb_s + 1) * 512), v8_s, S1_v0);

                    // Phase 1b: each thread loads 2 tokens (2*lid, 2*lid+1) into SLM_Q_A_HI and SLM_K_A_HI/LO
                    const int t_even = lid * 2;
                    const int t_odd  = lid * 2 + 1;
                    const int th     = lid >> 2;
                    const int r_even = (lid & 3) * 2;

                    simd<half, D> qh0 = 0, qh1 = 0;
                    simd<half, D> kh0 = 0, kl0 = 0, kh1 = 0, kl1 = 0;
                    if (t_even < valid) {
                        simd<float, D> q_t = gdn_load_f32<QKV_T, D>(q_base + (int64_t) (t0 + t_even) * sq2);
                        simd<float, D> k_t = gdn_load_f32<QKV_T, D>(k_base + (int64_t) (t0 + t_even) * sk2);
                        if constexpr (PROLOGUE) {
                            const float inv_q = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            const float inv_k = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            q_t = (q_t * inv_q) * qk_scale;
                            k_t = (k_t * inv_k) * qk_scale;
                        }
                        qh0 = convert<half>(q_t);
                        kh0 = convert<half>(k_t);
                        kl0 = convert<half>(k_t - convert<float>(kh0));
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_even * 4), g_base[(int64_t) (t0 + t_even) * sb2]);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_even * 4), b_base[(int64_t) (t0 + t_even) * sb2]);
                    } else {
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_even * 4), 0.0f);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_even * 4), 0.0f);
                    }
                    if (t_odd < valid) {
                        simd<float, D> q_t = gdn_load_f32<QKV_T, D>(q_base + (int64_t) (t0 + t_odd) * sq2);
                        simd<float, D> k_t = gdn_load_f32<QKV_T, D>(k_base + (int64_t) (t0 + t_odd) * sk2);
                        if constexpr (PROLOGUE) {
                            const float inv_q = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            const float inv_k = sycl::ext::intel::esimd::rsqrt(
                                simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) D) + eps))[0];
                            q_t = (q_t * inv_q) * qk_scale;
                            k_t = (k_t * inv_k) * qk_scale;
                        }
                        qh1 = convert<half>(q_t);
                        kh1 = convert<half>(k_t);
                        kl1 = convert<half>(k_t - convert<float>(kh1));
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_odd * 4), g_base[(int64_t) (t0 + t_odd) * sb2]);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_odd * 4), b_base[(int64_t) (t0 + t_odd) * sb2]);
                    } else {
                        slm_scalar_store<float>(SLM_PREFIX + (uint32_t) (t_odd * 4), 0.0f);
                        slm_scalar_store<float>(SLM_BETA   + (uint32_t) (t_odd * 4), 0.0f);
                    }

#pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const uint32_t tile_off = (uint32_t) ((th * 8 + kb) * 256 + r_even * 32);
                        simd<half, 32> qpair, khpair, klpair;
                        qpair.template select<16, 1>(0)   = qh0.template select<16, 1>(kb * 16);
                        qpair.template select<16, 1>(16)  = qh1.template select<16, 1>(kb * 16);
                        khpair.template select<16, 1>(0)  = kh0.template select<16, 1>(kb * 16);
                        khpair.template select<16, 1>(16) = kh1.template select<16, 1>(kb * 16);
                        klpair.template select<16, 1>(0)  = kl0.template select<16, 1>(kb * 16);
                        klpair.template select<16, 1>(16) = kl1.template select<16, 1>(kb * 16);
                        slm_block_store<half, 32>(SLM_Q_A_HI + tile_off, qpair);
                        slm_block_store<half, 32>(SLM_K_A_HI + tile_off, khpair);
                        slm_block_store<half, 32>(SLM_K_A_LO + tile_off, klpair);
                    }
                    barrier();

                    // Phase 1c: all 8 threads build VNNI SLM_K_BT_HI/LO[lid] + prefix sum
                    {
                        auto pack_bt = [&](uint32_t src_a, uint32_t dst_bt) [[intel::sycl_explicit_simd]] {
                            simd<half, 128> k0 = slm_block_load<half, 128>(src_a + (uint32_t) (lid * 256));
                            simd<half, 128> k1 = slm_block_load<half, 128>(src_a + (uint32_t) ((8 + lid) * 256));
                            auto u0 = k0.template bit_cast_view<uint32_t>();
                            auto u1 = k1.template bit_cast_view<uint32_t>();
                            simd<uint32_t, 128> vnni;
#pragma unroll
                            for (int n = 0; n < 8; ++n) {
                                vnni.template select<8, 16>(n)     = u0.template select<8, 1>(n * 8);
                                vnni.template select<8, 16>(n + 8) = u1.template select<8, 1>(n * 8);
                            }
                            slm_block_store<uint32_t, 128>(dst_bt + (uint32_t) (lid * 512), vnni);
                        };
                        pack_bt(SLM_K_A_HI, SLM_K_BT_HI);
                        pack_bt(SLM_K_A_LO, SLM_K_BT_LO);
                    }
                    if (lid == 0) {
                        simd<float, C> gp = slm_block_load<float, C>(SLM_PREFIX);
                        float acc = 0.0f;
#pragma unroll
                        for (int t = 0; t < C; ++t) {
                            if (t < valid) {
                                acc += gp[t];
                            }
                            gp[t] = acc;
                        }
                        slm_block_store<float, C>(SLM_PREFIX, gp);
                    }
                    barrier();

                    const simd<float, C> prefix = slm_block_load<float, C>(SLM_PREFIX);
                    const simd<float, C> beta_v = slm_block_load<float, C>(SLM_BETA);
                    const float          p_end  = prefix[valid - 1];

                    // Phase 2a: 8-way split over vs=0 + Q/K Gram matrices:
                    //   lid 0,1: K@K^T     (3-DPAS) -> SLM_LOWER
                    //   lid 2,3: Q@K^T     (2-DPAS) -> SLM_P_A_HI/LO
                    //   lid 4,5: Q@S[vs=0] (2-DPAS) -> base_out (held in registers!)
                    //   lid 6,7: K@S[vs=0] (3-DPAS) -> SLM_DELTA_HI/LO[vs=0]
                    simd<float, 128> base_out = 0.0f;
                    if (lid < 2) {
                        const int th_i = lid;
                        const int tr0  = th_i * 8;
                        simd<float, 128> kk = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> ah = slm_block_load<half, 128>(SLM_K_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 128> al = slm_block_load<half, 128>(SLM_K_A_LO + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> bh = slm_block_load<half, 256>(SLM_K_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> bl = slm_block_load<half, 256>(SLM_K_BT_LO + (uint32_t) (kb * 512));
                            dpas3(kk, bh, bl, ah, al);
                        }
                        const simd<int32_t, 16> c_idx(0, 1);
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rr = tr0 + r;
                            simd<float, 16> row = 0.0f;
                            if (rr < valid) {
                                simd<float, 16> diff = simd<float, 16>(prefix[rr]) - prefix;
                                simd_mask<16> m = c_idx < rr;
                                diff.merge(0.0f, !m);
                                row = kk.template select<16, 1>(r * 16) * sycl::ext::intel::esimd::exp(diff) * beta_v[rr];
                                row.merge(0.0f, !m);
                            }
                            slm_block_store<float, 16>(SLM_LOWER + (uint32_t) (rr * 64), row);
                        }
                    } else if (lid < 4) {
                        const int th_i = lid - 2;
                        const int tr0  = th_i * 8;
                        simd<float, 128> qk = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> ah = slm_block_load<half, 128>(SLM_Q_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> bh = slm_block_load<half, 256>(SLM_K_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> bl = slm_block_load<half, 256>(SLM_K_BT_LO + (uint32_t) (kb * 512));
                            qk = xmx::dpas<8, 8, float, float>(qk, bl, ah);
                            qk = xmx::dpas<8, 8, float, float>(qk, bh, ah);
                        }
                        const simd<int32_t, 16> c_idx(0, 1);
                        simd<half, 128> ph = 0, pl = 0;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int rr = tr0 + r;
                            if (rr < valid) {
                                simd<float, 16> diff = simd<float, 16>(prefix[rr]) - prefix;
                                simd_mask<16> m = c_idx <= rr;
                                diff.merge(0.0f, !m);
                                simd<float, 16> row = qk.template select<16, 1>(r * 16) * sycl::ext::intel::esimd::exp(diff);
                                row.merge(0.0f, !m);
                                simd<half, 16> rh = convert<half>(row);
                                ph.template select<16, 1>(r * 16) = rh;
                                pl.template select<16, 1>(r * 16) = convert<half>(row - convert<float>(rh));
                            }
                        }
                        slm_block_store<half, 128>(SLM_P_A_HI + (uint32_t) (th_i * 256), ph);
                        slm_block_store<half, 128>(SLM_P_A_LO + (uint32_t) (th_i * 256), pl);
                    } else if (lid < 6) {
                        const int th_i = lid - 4;
                        const int tr0  = th_i * 8;
                        simd<float, 128> qs = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> qa = slm_block_load<half, 128>(SLM_Q_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            qs = xmx::dpas<8, 8, float, float>(qs, sl, qa);
                            qs = xmx::dpas<8, 8, float, float>(qs, sh, qa);
                        }
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t]))[0];
                                base_out.template select<16, 1>(r * 16) = qs.template select<16, 1>(r * 16) * dec;
                            }
                        }
                    } else {
                        const int th_i = lid - 6;
                        const int tr0  = th_i * 8;
                        simd<float, 128> ks = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> kh = slm_block_load<half, 128>(SLM_K_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 128> kl = slm_block_load<half, 128>(SLM_K_A_LO + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            dpas3(ks, sh, sl, kh, kl);
                        }
                        simd<uint32_t, 64> dh_vnni, dl_vnni;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r0 = p * 2, r1 = p * 2 + 1;
                            const int t_a = tr0 + r0, t_b = tr0 + r1;
                            simd<float, 16> dr0 = 0.0f, dr1 = 0.0f;
                            if (t_a < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_a]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + (int64_t) (t0 + t_a) * sv2);
                                dr0 = (vv - dec * ks.template select<16, 1>(r0 * 16)) * beta_v[t_a];
                            }
                            if (t_b < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_b]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + (int64_t) (t0 + t_b) * sv2);
                                dr1 = (vv - dec * ks.template select<16, 1>(r1 * 16)) * beta_v[t_b];
                            }
                            simd<half, 16> h0 = convert<half>(dr0), l0 = convert<half>(dr0 - convert<float>(h0));
                            simd<half, 16> h1 = convert<half>(dr1), l1 = convert<half>(dr1 - convert<float>(h1));
                            dh_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(h0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(h1.template bit_cast_view<uint16_t>())) << 16);
                            dl_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(l0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(l1.template bit_cast_view<uint16_t>())) << 16);
                        }
                        slm_block_store<uint32_t, 64>(SLM_DELTA_HI + (uint32_t) (th_i * 256), dh_vnni);
                        slm_block_store<uint32_t, 64>(SLM_DELTA_LO + (uint32_t) (th_i * 256), dl_vnni);
                    }
                    barrier();

                    // Phase 2a->2b transition (all 8 threads):
                    //   (a) overwrite SLM_S_BT_HI/LO with S[vs=1]
                    //   (b) forward substitution inv = (I+A)^-1 -> SLM_INV_A_HI/LO (aliased in SLM_K_BT_HI)
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) (kb_s * 512),       SLM_S_BT_LO + (uint32_t) (kb_s * 512),       v8_s, S0_v1);
                    store_half_vnni_bt(SLM_S_BT_HI + (uint32_t) ((kb_s + 1) * 512), SLM_S_BT_LO + (uint32_t) ((kb_s + 1) * 512), v8_s, S1_v1);
#pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        const int row = lid + ri * 8;
                        simd<float, 16> x = -slm_block_load<float, 16>(SLM_LOWER + (uint32_t) (row * 64));
                        x[row] = 1.0f;
                        for (int pivot = row - 1; pivot > 0; --pivot) {
                            const float xp = x[pivot];
                            simd<float, 16> lp = slm_block_load<float, 16>(SLM_LOWER + (uint32_t) (pivot * 64));
                            x -= xp * lp;
                        }
                        simd<half, 16> xh = convert<half>(x);
                        simd<half, 16> xl = convert<half>(x - convert<float>(xh));
                        slm_block_store<half, 16>(SLM_INV_A_HI + (uint32_t) (row * 32), xh);
                        slm_block_store<half, 16>(SLM_INV_A_LO + (uint32_t) (row * 32), xl);
                    }
                    barrier();

                    // Phase 2b:
                    //   lid 0,1: solved[vs=0] = inv @ delta[vs=0] -> SLM_SOLVED[vs=0] + SLM_UDEC_T[v8=0,1]
                    //   lid 2,3: K@S[vs=1] (3-DPAS) -> SLM_DELTA_HI/LO[vs=1]
                    //   lid 6,7: Q@S[vs=1] (2-DPAS) -> base_out (held in registers!)
                    if (lid < 2) {
                        solve_vslice(0, lid, valid, p_end, prefix);
                    } else if (lid < 4) {
                        const int th_i = lid - 2;
                        const int tr0  = th_i * 8;
                        simd<float, 128> ks = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> kh = slm_block_load<half, 128>(SLM_K_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 128> kl = slm_block_load<half, 128>(SLM_K_A_LO + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            dpas3(ks, sh, sl, kh, kl);
                        }
                        simd<uint32_t, 64> dh_vnni, dl_vnni;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const int r0 = p * 2, r1 = p * 2 + 1;
                            const int t_a = tr0 + r0, t_b = tr0 + r1;
                            simd<float, 16> dr0 = 0.0f, dr1 = 0.0f;
                            if (t_a < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_a]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + 16 + (int64_t) (t0 + t_a) * sv2);
                                dr0 = (vv - dec * ks.template select<16, 1>(r0 * 16)) * beta_v[t_a];
                            }
                            if (t_b < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t_b]))[0];
                                simd<float, 16> vv = gdn_load_f32<QKV_T, 16>(v_base + 16 + (int64_t) (t0 + t_b) * sv2);
                                dr1 = (vv - dec * ks.template select<16, 1>(r1 * 16)) * beta_v[t_b];
                            }
                            simd<half, 16> h0 = convert<half>(dr0), l0 = convert<half>(dr0 - convert<float>(h0));
                            simd<half, 16> h1 = convert<half>(dr1), l1 = convert<half>(dr1 - convert<float>(h1));
                            dh_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(h0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(h1.template bit_cast_view<uint16_t>())) << 16);
                            dl_vnni.template select<16, 1>(p * 16) =
                                convert<uint32_t>(simd<uint16_t, 16>(l0.template bit_cast_view<uint16_t>())) |
                                (convert<uint32_t>(simd<uint16_t, 16>(l1.template bit_cast_view<uint16_t>())) << 16);
                        }
                        slm_block_store<uint32_t, 64>(SLM_DELTA_HI + (uint32_t) (512 + th_i * 256), dh_vnni);
                        slm_block_store<uint32_t, 64>(SLM_DELTA_LO + (uint32_t) (512 + th_i * 256), dl_vnni);
                    } else if (lid >= 6) {
                        const int th_i = lid - 6;
                        const int tr0  = th_i * 8;
                        simd<float, 128> qs = 0.0f;
#pragma unroll
                        for (int kb = 0; kb < 8; ++kb) {
                            simd<half, 128> qa = slm_block_load<half, 128>(SLM_Q_A_HI + (uint32_t) ((th_i * 8 + kb) * 256));
                            simd<half, 256> sh = slm_block_load<half, 256>(SLM_S_BT_HI + (uint32_t) (kb * 512));
                            simd<half, 256> sl = slm_block_load<half, 256>(SLM_S_BT_LO + (uint32_t) (kb * 512));
                            qs = xmx::dpas<8, 8, float, float>(qs, sl, qa);
                            qs = xmx::dpas<8, 8, float, float>(qs, sh, qa);
                        }
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                const float dec = sycl::ext::intel::esimd::exp(simd<float, 1>(prefix[t]))[0];
                                base_out.template select<16, 1>(r * 16) = qs.template select<16, 1>(r * 16) * dec;
                            }
                        }
                    }
                    barrier();

                    // Phase 3:
                    //   all 8 threads: pack SLM_K_B_HI/LO[lid] from SLM_K_A_HI/LO (aliased in dead SLM_S_BT)
                    //   lid 0,1: solved[vs=1] = inv @ delta[vs=1] -> SLM_SOLVED[vs=1] + SLM_UDEC_T[v8=2,3]
                    //   lid 4,5: write final output[vs=0] = (base_out + P @ solved[vs=0]) * scale
                    {
                        auto pack_kb = [&](uint32_t src_a, uint32_t dst_kb) [[intel::sycl_explicit_simd]] {
                            simd<half, 128> k0 = slm_block_load<half, 128>(src_a + (uint32_t) (lid * 256));
                            simd<half, 128> k1 = slm_block_load<half, 128>(src_a + (uint32_t) ((8 + lid) * 256));
                            auto u0 = k0.template bit_cast_view<uint16_t>();
                            auto u1 = k1.template bit_cast_view<uint16_t>();
                            simd<uint32_t, 128> vnni;
#pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                vnni.template select<16, 1>(p * 16) =
                                    convert<uint32_t>(simd<uint16_t, 16>(u0.template select<16, 1>((2 * p) * 16))) |
                                    (convert<uint32_t>(simd<uint16_t, 16>(u0.template select<16, 1>((2 * p + 1) * 16))) << 16);
                                vnni.template select<16, 1>((p + 4) * 16) =
                                    convert<uint32_t>(simd<uint16_t, 16>(u1.template select<16, 1>((2 * p) * 16))) |
                                    (convert<uint32_t>(simd<uint16_t, 16>(u1.template select<16, 1>((2 * p + 1) * 16))) << 16);
                            }
                            slm_block_store<uint32_t, 128>(dst_kb + (uint32_t) (lid * 512), vnni);
                        };
                        pack_kb(SLM_K_A_HI, SLM_K_B_HI);
                        pack_kb(SLM_K_A_LO, SLM_K_B_LO);
                    }
                    if (lid < 2) {
                        solve_vslice(1, lid, valid, p_end, prefix);
                    } else if (lid == 4 || lid == 5) {
                        const int th_i = lid - 4;
                        const int tr0  = th_i * 8;
                        simd<half, 128> ph = slm_block_load<half, 128>(SLM_P_A_HI + (uint32_t) (th_i * 256));
                        simd<half, 128> pl = slm_block_load<half, 128>(SLM_P_A_LO + (uint32_t) (th_i * 256));
                        simd<half, 256> sh = slm_block_load<half, 256>(SLM_SOLVED_HI);
                        simd<half, 256> sl = slm_block_load<half, 256>(SLM_SOLVED_LO);
                        dpas3(base_out, sh, sl, ph, pl);
                        base_out *= scale;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                block_store<float, 16>(attn_base + (int64_t) (t0 + t) * (D * H),
                                                       base_out.template select<16, 1>(r * 16));
                            }
                        }
                    }
                    barrier();

                    // Phase 4: lid 6,7 write final output[vs=1] = (base_out + P @ solved[vs=1]) * scale
                    if (lid >= 6) {
                        const int th_i = lid - 6;
                        const int tr0  = th_i * 8;
                        simd<half, 128> ph = slm_block_load<half, 128>(SLM_P_A_HI + (uint32_t) (th_i * 256));
                        simd<half, 128> pl = slm_block_load<half, 128>(SLM_P_A_LO + (uint32_t) (th_i * 256));
                        simd<half, 256> sh = slm_block_load<half, 256>(SLM_SOLVED_HI + 512u);
                        simd<half, 256> sl = slm_block_load<half, 256>(SLM_SOLVED_LO + 512u);
                        dpas3(base_out, sh, sl, ph, pl);
                        base_out *= scale;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const int t = tr0 + r;
                            if (t < valid) {
                                block_store<float, 16>(attn_base + 16 + (int64_t) (t0 + t) * (D * H),
                                                       base_out.template select<16, 1>(r * 16));
                            }
                        }
                    }

                    // Phase 5: all 8 threads update [2 vs][8x32] S_reg = decay * S_reg + u_dec^T @ K
                    // Reuses loaded k0h/k0l/k1h/k1l across BOTH vs=0 and vs=1!
                    const float decay_chunk = sycl::ext::intel::esimd::exp(simd<float, 1>(p_end))[0];
                    S0_v0 *= decay_chunk;
                    S1_v0 *= decay_chunk;
                    S0_v1 *= decay_chunk;
                    S1_v1 *= decay_chunk;

                    simd<half, 256> k0h = slm_block_load<half, 256>(SLM_K_B_HI + (uint32_t) (kb_s * 512));
                    simd<half, 256> k0l = slm_block_load<half, 256>(SLM_K_B_LO + (uint32_t) (kb_s * 512));
                    simd<half, 256> k1h = slm_block_load<half, 256>(SLM_K_B_HI + (uint32_t) ((kb_s + 1) * 512));
                    simd<half, 256> k1l = slm_block_load<half, 256>(SLM_K_B_LO + (uint32_t) ((kb_s + 1) * 512));

                    simd<half, 128> uh0 = slm_block_load<half, 128>(SLM_UDEC_T_HI + (uint32_t) (v8_s * 256));
                    simd<half, 128> ul0 = slm_block_load<half, 128>(SLM_UDEC_T_LO + (uint32_t) (v8_s * 256));
                    dpas3(S0_v0, k0h, k0l, uh0, ul0);
                    dpas3(S1_v0, k1h, k1l, uh0, ul0);

                    simd<half, 128> uh1 = slm_block_load<half, 128>(SLM_UDEC_T_HI + (uint32_t) ((2 + v8_s) * 256));
                    simd<half, 128> ul1 = slm_block_load<half, 128>(SLM_UDEC_T_LO + (uint32_t) ((2 + v8_s) * 256));
                    dpas3(S0_v1, k0h, k0l, uh1, ul1);
                    dpas3(S1_v1, k1h, k1l, uh1, ul1);

                    barrier();
                }

                // Store final [2 vs][8x32] S_reg back to state_out
                float * s_out0 = state + head * (D * D) + (int64_t) (v0 + sv_off) * D + sd_off;
                float * s_out1 = s_out0 + 16 * D;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    simd<float, 32> r0, r1;
                    r0.template select<16, 1>(0)  = S0_v0.template select<16, 1>(i * 16);
                    r0.template select<16, 1>(16) = S1_v0.template select<16, 1>(i * 16);
                    block_store<float, 32>(s_out0 + (size_t) i * D, r0);
                    r1.template select<16, 1>(0)  = S0_v1.template select<16, 1>(i * 16);
                    r1.template select<16, 1>(16) = S1_v1.template select<16, 1>(i * 16);
                    block_store<float, 32>(s_out1 + (size_t) i * D, r1);
                }
            });
    });
}
#endif

template <bool PROLOGUE = false, bool DIRECT_PEND = false, typename QKV_T = float>
static void launch_gated_delta_net_esimd_c4_replay(const QKV_T *         q,
                                                   const QKV_T *         k,
                                                   const QKV_T *         v,
                                                   const float *         g,
                                                   const float *         beta,
                                                   const float *         curr_state,
                                                   float *               dst,
                                                   float *               state,
                                                   int64_t               H,
                                                   int64_t               n_tokens,
                                                   int64_t               n_seqs,
                                                   int64_t               sq1,
                                                   int64_t               sq2,
                                                   int64_t               sq3,
                                                   int64_t               sk1,
                                                   int64_t               sk2,
                                                   int64_t               sk3,
                                                   int64_t               sv1,
                                                   int64_t               sv2,
                                                   int64_t               sv3,
                                                   int64_t               sb1,
                                                   int64_t               sb2,
                                                   int64_t               sb3,
                                                   int64_t               neqk1,
                                                   int64_t               rq3,
                                                   float                 scale,
                                                   const gdn_replay_args rep,
                                                   dpct::queue_ptr       stream) {
    constexpr int S_v = 128;
    constexpr int C   = 4;
    constexpr int NT  = S_v / C; // 32 threads/head
    const size_t G_v  = DIRECT_PEND ? (size_t) (H / neqk1) : 1u;
    const size_t wg_z = DIRECT_PEND ? (G_v * NT) : 16u;
    const size_t gl_y = DIRECT_PEND ? (size_t) neqk1 : (size_t) H;
    const size_t gl_z = DIRECT_PEND ? (G_v * NT) : (size_t) NT;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, gl_y, gl_z),
                          sycl::range<3>(1, 1, wg_z)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int sequence = (int) it.get_group(0);
            int col0, h_idx, iq1;
            if constexpr (DIRECT_PEND) {
                const int tid     = (int) it.get_local_id(2);
                const int g_local = tid / NT;
                col0              = (tid % NT) * C;
                iq1               = (int) it.get_group(1);
                h_idx             = iq1 + g_local * (int) neqk1;
            } else {
                col0  = (int) it.get_global_id(2) * C;
                h_idx = (int) it.get_group(1);
                iq1   = h_idx % (int) neqk1;
            }
            const int iq3 = sequence / (int) rq3;

            const int64_t head  = (int64_t) sequence * H + h_idx;
            const float * s_in0 = curr_state + head * S_v * S_v + (int64_t) col0 * S_v;
            simd<float, S_v> s0 = block_load<float, S_v>(s_in0);
            simd<float, S_v> s1 = block_load<float, S_v>(s_in0 + S_v);
            simd<float, S_v> s2 = block_load<float, S_v>(s_in0 + 2 * S_v);
            simd<float, S_v> s3 = block_load<float, S_v>(s_in0 + 3 * S_v);

            float * state_col0 = state + head * S_v * S_v + (int64_t) col0 * S_v;

            // 1) Replay kept pending tokens (no attn output)
            const int32_t * nr_row = rep.n_rep + (rep.has_ext ? (int64_t) sequence * 65 : (int64_t) sequence);
            const int     n_r      = nr_row[0];
            const int64_t p_seq    = DIRECT_PEND ? (int64_t) rep.pend_rows[sequence] : (int64_t) sequence;
            const float * pk_base  = rep.pk  + p_seq * rep.sk3 + (int64_t) iq1   * rep.sk1;
            const float * pv_base  = rep.pv  + p_seq * rep.sv3 + (int64_t) h_idx * rep.sv1 + col0;
            const float * pgb_base = rep.pgb + p_seq * rep.sg3 + (int64_t) h_idx * rep.sg1;
            for (int t = 0; t < n_r; ++t) {
                const int rslot = (rep.has_ext && t < 32) ? nr_row[1 + t] : t;
                const simd<float, S_v> k_t = block_load<float, S_v>(pk_base + (int64_t) rslot * rep.sk2);
                const simd<float, 4>   vv  = block_load<float, 4>(pv_base + (int64_t) rslot * rep.sv2);
                const float g_val          = sycl::ext::intel::esimd::exp(pgb_base[(int64_t) rslot * rep.sg2]);
                const float beta_val       = pgb_base[(int64_t) (rep.n_pend + rslot) * rep.sg2];

                const float d0 = ((float) vv[0] - g_val * reduce<float>(s0 * k_t, std::plus<>())) * beta_val;
                const float d1 = ((float) vv[1] - g_val * reduce<float>(s1 * k_t, std::plus<>())) * beta_val;
                const float d2 = ((float) vv[2] - g_val * reduce<float>(s2 * k_t, std::plus<>())) * beta_val;
                const float d3 = ((float) vv[3] - g_val * reduce<float>(s3 * k_t, std::plus<>())) * beta_val;

                s0 = g_val * s0 + k_t * d0;
                s1 = g_val * s1 + k_t * d1;
                s2 = g_val * s2 + k_t * d2;
                s3 = g_val * s3 + k_t * d3;
            }

            if (rep.keep) {
                block_store<float, S_v>(state_col0,           s0);
                block_store<float, S_v>(state_col0 + S_v,     s1);
                block_store<float, S_v>(state_col0 + 2 * S_v, s2);
                block_store<float, S_v>(state_col0 + 3 * S_v, s3);
            }

            if constexpr (DIRECT_PEND) {
                // Ensure all value heads sharing iq1 finish reading pending rows before Step 2 overwrites them in place.
                // n_r is uniform across the work-group, so skipping the barrier when n_r == 0 is convergent.
                if (n_r > 0) {
                    barrier();
                }
            }

            // 2) Process new tokens (and optionally store new inputs as pending)
            float *       attn_base = dst + ((int64_t) sequence * n_tokens * H + h_idx) * S_v + col0;
            const QKV_T * q_base    = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
            const QKV_T * k_base    = k + (int64_t) iq3 * sk3 + (int64_t) iq1 * sk1;
            const QKV_T * v_base    = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
            const float * g_base    = g + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;
            const float * b_base    = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;

            bool is_tree = false;
            int8_t save_slot[16];
            int8_t load_slot[16];
            int8_t root_slot = -1;
            const int64_t fork_slot_stride = n_seqs * H * S_v * S_v;
            float * fork_head = (rep.fork_buf != nullptr)
                ? (rep.fork_buf + head * S_v * S_v + (int64_t) col0 * S_v)
                : nullptr;
            if (rep.has_ext && fork_head != nullptr && n_tokens >= 2 && n_tokens <= 16) {
                const int32_t * tp_src = nr_row + 33;
                int8_t tp[16];
                for (int t = 0; t < (int) n_tokens; ++t) {
                    const int p = tp_src[t];
                    tp[t] = (int8_t) p;
                    if (p != t - 1) {
                        is_tree = true;
                    }
                }
                if (is_tree) {
                    int8_t last_reload[16];
                    for (int i = 0; i < (int) n_tokens; ++i) {
                        save_slot[i]   = -1;
                        load_slot[i]   = -1;
                        last_reload[i] = -1;
                    }
                    int8_t root_last = -1;
                    for (int t = 1; t < (int) n_tokens; ++t) {
                        const int p = (int) tp[t];
                        if (p == -1) {
                            root_last = (int8_t) t;
                        } else if (p != t - 1) {
                            last_reload[p] = (int8_t) t;
                        }
                    }
                    uint32_t used_mask = 0;
                    if (root_last >= 0) {
                        used_mask |= 1u;
                        root_slot = 0;
                    }
                    for (int t = 0; t < (int) n_tokens; ++t) {
                        const int p = (int) tp[t];
                        if (t > 0 && p != t - 1) {
                            const int8_t sl = (p == -1) ? root_slot : save_slot[p];
                            load_slot[t] = sl;
                            if (p == -1) {
                                if (t == root_last) used_mask &= ~(1u << sl);
                            } else {
                                if (t == last_reload[p]) used_mask &= ~(1u << sl);
                            }
                        }
                        if (last_reload[t] >= 0) {
                            int8_t sl = 0;
                            for (int s = 0; s < 8; ++s) {
                                if ((used_mask & (1u << s)) == 0) {
                                    used_mask |= (1u << s);
                                    sl = (int8_t) s;
                                    break;
                                }
                            }
                            save_slot[t] = sl;
                        }
                    }
                    if (root_slot >= 0) {
                        float * fp = fork_head + (int64_t) root_slot * fork_slot_stride;
                        block_store<float, S_v>(fp,           s0);
                        block_store<float, S_v>(fp + S_v,     s1);
                        block_store<float, S_v>(fp + 2 * S_v, s2);
                        block_store<float, S_v>(fp + 3 * S_v, s3);
                    }
                }
            }

            for (int t = 0; t < (int) n_tokens; ++t) {
                if (is_tree && load_slot[t] >= 0) {
                    const float * fp = fork_head + (int64_t) load_slot[t] * fork_slot_stride;
                    s0 = block_load<float, S_v>(fp);
                    s1 = block_load<float, S_v>(fp + S_v);
                    s2 = block_load<float, S_v>(fp + 2 * S_v);
                    s3 = block_load<float, S_v>(fp + 3 * S_v);
                }
                simd<float, S_v> q_t = gdn_load_f32<QKV_T, S_v>(q_base + (int64_t) t * sq2);
                simd<float, S_v> k_t = gdn_load_f32<QKV_T, S_v>(k_base + (int64_t) t * sk2);
                if constexpr (PROLOGUE) {
                    const float inv_q = sycl::ext::intel::esimd::rsqrt(simd<float, 1>(reduce<float>(q_t * q_t, std::plus<>()) * (1.0f / (float) S_v) + rep.eps))[0];
                    const float inv_k = sycl::ext::intel::esimd::rsqrt(simd<float, 1>(reduce<float>(k_t * k_t, std::plus<>()) * (1.0f / (float) S_v) + rep.eps))[0];
                    q_t = (q_t * inv_q) * rep.qk_scale;
                    k_t = (k_t * inv_k) * rep.qk_scale;
                }
                const simd<float, 4>   vv       = gdn_load_f32<QKV_T, 4>(v_base + (int64_t) t * sv2);
                const float            g_raw    = g_base[(int64_t) t * sb2];
                const float            g_val    = sycl::ext::intel::esimd::exp(g_raw);
                const float            beta_val = b_base[(int64_t) t * sb2];

                if (rep.st[0] != nullptr) {
                    if (col0 == 0 && h_idx < (int) neqk1) {
                        block_store<float, S_v>(rep.st[0] + (int64_t) sequence * rep.st3[0] + (int64_t) t * rep.st2[0] + (int64_t) h_idx * S_v, k_t);
                    }
                    block_store<float, 4>(rep.st[1] + (int64_t) sequence * rep.st3[1] + (int64_t) t * rep.st2[1] + (int64_t) h_idx * S_v + col0, vv);
                    if (col0 == 0) {
                        rep.st[2][(int64_t) sequence * rep.st3[2] + (int64_t) t * rep.st2[2] + h_idx] = g_raw;
                        rep.st[3][(int64_t) sequence * rep.st3[3] + (int64_t) t * rep.st2[3] + h_idx] = beta_val;
                    }
                }

                const float d0 = ((float) vv[0] - g_val * reduce<float>(s0 * k_t, std::plus<>())) * beta_val;
                const float d1 = ((float) vv[1] - g_val * reduce<float>(s1 * k_t, std::plus<>())) * beta_val;
                const float d2 = ((float) vv[2] - g_val * reduce<float>(s2 * k_t, std::plus<>())) * beta_val;
                const float d3 = ((float) vv[3] - g_val * reduce<float>(s3 * k_t, std::plus<>())) * beta_val;

                s0 = g_val * s0 + k_t * d0;
                s1 = g_val * s1 + k_t * d1;
                s2 = g_val * s2 + k_t * d2;
                s3 = g_val * s3 + k_t * d3;

                simd<float, 4> out4;
                out4[0] = reduce<float>(s0 * q_t, std::plus<>()) * scale;
                out4[1] = reduce<float>(s1 * q_t, std::plus<>()) * scale;
                out4[2] = reduce<float>(s2 * q_t, std::plus<>()) * scale;
                out4[3] = reduce<float>(s3 * q_t, std::plus<>()) * scale;
                block_store<float, 4>(attn_base + (int64_t) t * S_v * H, out4);

                if (is_tree && save_slot[t] >= 0) {
                    float * fp = fork_head + (int64_t) save_slot[t] * fork_slot_stride;
                    block_store<float, S_v>(fp,           s0);
                    block_store<float, S_v>(fp + S_v,     s1);
                    block_store<float, S_v>(fp + 2 * S_v, s2);
                    block_store<float, S_v>(fp + 3 * S_v, s3);
                }
            }

            if (!rep.keep) {
                block_store<float, S_v>(state_col0,           s0);
                block_store<float, S_v>(state_col0 + S_v,     s1);
                block_store<float, S_v>(state_col0 + 2 * S_v, s2);
                block_store<float, S_v>(state_col0 + 3 * S_v, s3);
            }
        });
}
#endif


// C is the number of state columns per warp: a token's q/k shard is loaded once and shared by these columns.
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// Native rectangular Gated DeltaProduct (S_k=128, S_v=64, r=3 Householder updates per token).
// Zero state padding (half state DRAM traffic), decay once on u=0, query read once on u=2,
// optional in-register L2_NORM prologue on q & k, and full rs_replay + fused pending-input stores.
template <bool PROLOGUE>
SYCL_ESIMD_FUNCTION static inline sycl::ext::intel::esimd::simd<float, 128> gdp_load_norm_128(
        const float * ptr, float eps, float qk_scale) {
    using namespace sycl::ext::intel::esimd;
    simd<float, 128> vec = block_load<float, 128>(ptr);
    if constexpr (PROLOGUE) {
        const float inv = rsqrt(simd<float, 1>(reduce<float>(vec * vec, std::plus<>()) * (1.0f / 128.0f) + eps))[0];
        vec = (vec * inv) * qk_scale;
    }
    return vec;
}

template <bool PROLOGUE = false, bool REPLAY = false, bool DIRECT_PEND = false>
static void launch_gated_delta_net_gdp_esimd(
        const float *         q,
        const float *         k,
        const float *         v,
        const float *         g,
        const float *         beta,
        const float *         curr_state,
        float *               dst,
        float *               state,
        int64_t               H,
        int64_t               n_out,
        int64_t               n_seqs,
        int64_t               sq1,
        int64_t               sq2,
        int64_t               sq3,
        int64_t               sk1,
        int64_t               sk2,
        int64_t               sk_tok,
        int64_t               sk3,
        int64_t               sv1,
        int64_t               sv2,
        int64_t               sv_tok,
        int64_t               sv3,
        int64_t               sg1,
        int64_t               sg2,
        int64_t               sg3,
        int64_t               sb1,
        int64_t               sb2,
        int64_t               sb3,
        int64_t               neqk1,
        int64_t               rq3,
        float                 scale,
        int64_t               state_slot_stride,
        int                   K,
        float                 eps,
        float                 qk_scale,
        const gdn_replay_args rep,
        dpct::queue_ptr       stream) {
    constexpr int S_k = 128;
    constexpr int S_v = 64;
    constexpr int C   = 2;
    constexpr int NT  = S_v / C; // 32 ESIMD threads/head
    constexpr int WG  = DIRECT_PEND ? NT : 16;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, (size_t) NT),
                          sycl::range<3>(1, 1, (size_t) WG)),
        [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const int sequence = (int) it.get_group(0);
            const int h_idx    = (int) it.get_group(1);
            const int col0     = (int) it.get_global_id(2) * C;
            const int iq1      = h_idx % (int) neqk1;
            const int iq3      = sequence / (int) rq3;

            const int64_t head  = (int64_t) sequence * H + h_idx;
            const float * s_in0 = curr_state + head * (S_k * S_v) + (int64_t) col0 * S_k;
            simd<float, S_k> s0 = block_load<float, S_k>(s_in0);
            simd<float, S_k> s1 = block_load<float, S_k>(s_in0 + S_k);

            float * state_col0 = state + head * (S_k * S_v) + (int64_t) col0 * S_k;

            if constexpr (REPLAY) {
                const int32_t * nr_row = rep.n_rep + (rep.has_ext ? (int64_t) sequence * 65 : (int64_t) sequence);
                const int       n_r    = nr_row[0];
                const int64_t   pseq   = DIRECT_PEND ? (int64_t) rep.pend_rows[sequence] : (int64_t) sequence;
                const float *   pk     = rep.pk  + pseq * rep.sk3 + (int64_t) iq1   * rep.sk1;
                const float *   pv     = rep.pv  + pseq * rep.sv3 + (int64_t) h_idx * rep.sv1 + col0;
                const float *   pgb    = rep.pgb + pseq * rep.sg3 + (int64_t) h_idx * rep.sg1;

                for (int u = 0; u < n_r; ++u) {
                    const int rslot = (rep.has_ext && u < 32) ? nr_row[1 + u] : u;
                    simd<float, S_k> ku = block_load<float, S_k>(pk + (int64_t) rslot * rep.sk2);
                    simd<float, 2>   vu = block_load<float, 2>(pv + (int64_t) rslot * rep.sv2);
                    const float      bu = pgb[(int64_t) (rep.n_pend + rslot) * rep.sg2];

                    if ((rslot % 3) == 0) {
                        const float gu = sycl::ext::intel::esimd::exp(pgb[(int64_t) (rslot / 3) * rep.sg2]);
                        const float d0 = ((float) vu[0] - gu * reduce<float>(s0 * ku, std::plus<>())) * bu;
                        const float d1 = ((float) vu[1] - gu * reduce<float>(s1 * ku, std::plus<>())) * bu;
                        s0 = gu * s0 + ku * d0;
                        s1 = gu * s1 + ku * d1;
                    } else {
                        const float d0 = ((float) vu[0] - reduce<float>(s0 * ku, std::plus<>())) * bu;
                        const float d1 = ((float) vu[1] - reduce<float>(s1 * ku, std::plus<>())) * bu;
                        s0 += ku * d0;
                        s1 += ku * d1;
                    }
                }

                if (rep.keep) {
                    block_store<float, S_k>(state_col0,       s0);
                    block_store<float, S_k>(state_col0 + S_k, s1);
                }
                if constexpr (DIRECT_PEND) {
                    if (n_r > 0) {
                        barrier();
                    }
                }
            }

            float *       attn_base = dst + ((int64_t) sequence * n_out * H + h_idx) * S_v + col0;
            const float * q_base    = q + (int64_t) iq3 * sq3 + (int64_t) iq1 * sq1;
            const float * k_base    = k + (int64_t) iq3 * sk3 + (int64_t) iq1 * sk1;
            const float * v_base    = v + (int64_t) sequence * sv3 + (int64_t) h_idx * sv1 + col0;
            const float * g_base    = g + (int64_t) sequence * sg3 + (int64_t) h_idx * sg1;
            const float * b_base    = beta + (int64_t) sequence * sb3 + (int64_t) h_idx * sb1;


            const bool fuse_pend_st = REPLAY && (rep.st[0] != nullptr);

            bool is_tree = false;
            int8_t save_slot[16];
            int8_t load_slot[16];
            int8_t root_slot = -1;
            const int64_t fork_slot_stride = n_seqs * H * S_k * S_v;
            float * fork_head = (rep.fork_buf != nullptr)
                ? (rep.fork_buf + head * (S_k * S_v) + (int64_t) col0 * S_k)
                : nullptr;
            if constexpr (REPLAY) {
                if (rep.has_ext && fork_head != nullptr && n_out >= 2 && n_out <= 16) {
                    const int32_t * tp_src = rep.n_rep + (int64_t) sequence * 65 + 33;
                    int8_t tp[16];
                    for (int tk = 0; tk < (int) n_out; ++tk) {
                        const int p = tp_src[tk];
                        tp[tk] = (int8_t) p;
                        if (p != tk - 1) {
                            is_tree = true;
                        }
                    }
                    if (is_tree) {
                        int8_t last_reload[16];
                        for (int i = 0; i < (int) n_out; ++i) {
                            save_slot[i]   = -1;
                            load_slot[i]   = -1;
                            last_reload[i] = -1;
                        }
                        int8_t root_last = -1;
                        for (int tk = 1; tk < (int) n_out; ++tk) {
                            const int p = (int) tp[tk];
                            if (p == -1) {
                                root_last = (int8_t) tk;
                            } else if (p != tk - 1) {
                                last_reload[p] = (int8_t) tk;
                            }
                        }
                        uint32_t used_mask = 0;
                        if (root_last >= 0) {
                            used_mask |= 1u;
                            root_slot = 0;
                        }
                        for (int tk = 0; tk < (int) n_out; ++tk) {
                            const int p = (int) tp[tk];
                            if (tk > 0 && p != tk - 1) {
                                const int8_t sl = (p == -1) ? root_slot : save_slot[p];
                                load_slot[tk] = sl;
                                if (p == -1) {
                                    if (tk == root_last) used_mask &= ~(1u << sl);
                                } else {
                                    if (tk == last_reload[p]) used_mask &= ~(1u << sl);
                                }
                            }
                            if (last_reload[tk] >= 0) {
                                int8_t sl = 0;
                                for (int s = 0; s < 8; ++s) {
                                    if ((used_mask & (1u << s)) == 0) {
                                        used_mask |= (1u << s);
                                        sl = (int8_t) s;
                                        break;
                                    }
                                }
                                save_slot[tk] = sl;
                            }
                        }
                        if (root_slot >= 0) {
                            float * fp = fork_head + (int64_t) root_slot * fork_slot_stride;
                            block_store<float, S_k>(fp,       s0);
                            block_store<float, S_k>(fp + S_k, s1);
                        }
                    }
                }
            }

            for (int tok = 0; tok < (int) n_out; ++tok) {
                if constexpr (REPLAY) {
                    if (is_tree && load_slot[tok] >= 0) {
                        const float * fp = fork_head + (int64_t) load_slot[tok] * fork_slot_stride;
                        s0 = block_load<float, S_k>(fp);
                        s1 = block_load<float, S_k>(fp + S_k);
                    }
                }
                const float g_raw = g_base[(int64_t) tok * sg2];
                const float g_val = sycl::ext::intel::esimd::exp(g_raw);
                const int   st0   = tok * 3;
                const float * k_tok = k_base + (int64_t) tok * sk_tok;
                const float * v_tok = v_base + (int64_t) tok * sv_tok;

                // Householder step 0: decay + rank-1 delta update
                {
                    simd<float, S_k> k0 = gdp_load_norm_128<PROLOGUE>(k_tok, eps, qk_scale);
                    simd<float, 2>   v0 = block_load<float, 2>(v_tok);
                    const float      b0 = b_base[(int64_t) st0 * sb2];
                    if (fuse_pend_st && st0 < rep.n_pend) {
                        if (col0 == 0 && h_idx < neqk1) {
                            block_store<float, S_k>(rep.st[0] + (int64_t) sequence * rep.st3[0] + (int64_t) st0 * rep.st2[0] + (int64_t) iq1 * S_k, k0);
                        }
                        block_store<float, 2>(rep.st[1] + (int64_t) sequence * rep.st3[1] + (int64_t) st0 * rep.st2[1] + (int64_t) h_idx * S_v + col0, v0);
                        if (col0 == 0) {
                            if (tok < rep.n_pend / 3) {
                                rep.st[2][(int64_t) sequence * rep.st3[2] + (int64_t) tok * rep.st2[2] + h_idx] = g_raw;
                            }
                            rep.st[3][(int64_t) sequence * rep.st3[3] + (int64_t) st0 * rep.st2[3] + h_idx] = b0;
                        }
                    }
                    const float d0 = ((float) v0[0] - g_val * reduce<float>(s0 * k0, std::plus<>())) * b0;
                    const float d1 = ((float) v0[1] - g_val * reduce<float>(s1 * k0, std::plus<>())) * b0;
                    s0 = g_val * s0 + k0 * d0;
                    s1 = g_val * s1 + k0 * d1;
                }

                // Householder step 1: pure delta update (no decay, no query read)
                {
                    const int st1 = st0 + 1;
                    simd<float, S_k> k1 = gdp_load_norm_128<PROLOGUE>(k_tok + sk2, eps, qk_scale);
                    simd<float, 2>   v1 = block_load<float, 2>(v_tok + sv2);
                    const float      b1 = b_base[(int64_t) st1 * sb2];
                    if (fuse_pend_st && st1 < rep.n_pend) {
                        if (col0 == 0 && h_idx < neqk1) {
                            block_store<float, S_k>(rep.st[0] + (int64_t) sequence * rep.st3[0] + (int64_t) st1 * rep.st2[0] + (int64_t) iq1 * S_k, k1);
                        }
                        block_store<float, 2>(rep.st[1] + (int64_t) sequence * rep.st3[1] + (int64_t) st1 * rep.st2[1] + (int64_t) h_idx * S_v + col0, v1);
                        if (col0 == 0) {
                            rep.st[3][(int64_t) sequence * rep.st3[3] + (int64_t) st1 * rep.st2[3] + h_idx] = b1;
                        }
                    }
                    const float d0 = ((float) v1[0] - reduce<float>(s0 * k1, std::plus<>())) * b1;
                    const float d1 = ((float) v1[1] - reduce<float>(s1 * k1, std::plus<>())) * b1;
                    s0 += k1 * d0;
                    s1 += k1 * d1;
                }

                // Householder step 2: pure delta update + query read
                {
                    const int st2 = st0 + 2;
                    simd<float, S_k> k2 = gdp_load_norm_128<PROLOGUE>(k_tok + 2 * sk2, eps, qk_scale);
                    simd<float, 2>   v2 = block_load<float, 2>(v_tok + 2 * sv2);
                    const float      b2 = b_base[(int64_t) st2 * sb2];
                    if (fuse_pend_st && st2 < rep.n_pend) {
                        if (col0 == 0 && h_idx < neqk1) {
                            block_store<float, S_k>(rep.st[0] + (int64_t) sequence * rep.st3[0] + (int64_t) st2 * rep.st2[0] + (int64_t) iq1 * S_k, k2);
                        }
                        block_store<float, 2>(rep.st[1] + (int64_t) sequence * rep.st3[1] + (int64_t) st2 * rep.st2[1] + (int64_t) h_idx * S_v + col0, v2);
                        if (col0 == 0) {
                            rep.st[3][(int64_t) sequence * rep.st3[3] + (int64_t) st2 * rep.st2[3] + h_idx] = b2;
                        }
                    }
                    const float d0 = ((float) v2[0] - reduce<float>(s0 * k2, std::plus<>())) * b2;
                    const float d1 = ((float) v2[1] - reduce<float>(s1 * k2, std::plus<>())) * b2;
                    s0 += k2 * d0;
                    s1 += k2 * d1;

                    simd<float, S_k> qt = gdp_load_norm_128<PROLOGUE>(q_base + (int64_t) tok * sq2, eps, qk_scale);
                    simd<float, 2> out2;
                    out2[0] = reduce<float>(s0 * qt, std::plus<>()) * scale;
                    out2[1] = reduce<float>(s1 * qt, std::plus<>()) * scale;
                    block_store<float, 2>(attn_base + (int64_t) tok * S_v * H, out2);
                }

                if constexpr (REPLAY) {
                    if (is_tree && save_slot[tok] >= 0) {
                        float * fp = fork_head + (int64_t) save_slot[tok] * fork_slot_stride;
                        block_store<float, S_k>(fp,       s0);
                        block_store<float, S_k>(fp + S_k, s1);
                    }
                } else {
                    const int slot = (int) n_out - 1 - tok;
                    if (slot < K) {
                        float * dst_s = state_col0 + (int64_t) slot * state_slot_stride;
                        block_store<float, S_k>(dst_s,       s0);
                        block_store<float, S_k>(dst_s + S_k, s1);
                    }
                }
            }

            if constexpr (REPLAY) {
                if (!rep.keep) {
                    block_store<float, S_k>(state_col0,       s0);
                    block_store<float, S_k>(state_col0 + S_k, s1);
                }
            }
        });
}
#endif

// Generic non-ESIMD SYCL fallback for rectangular Gated DeltaProduct (S_k != S_v or r > 1)
template <typename QKV_T>
static void launch_gated_delta_net_gdp_generic(
        const QKV_T *         q,
        const QKV_T *         k,
        const QKV_T *         v,
        const float *         g,
        const float *         beta,
        const float *         curr_state,
        float *               dst,
        float *               state,
        int64_t               S_k,
        int64_t               S_v,
        int64_t               H,
        int64_t               n_out,
        int64_t               r_upd,
        int64_t               n_seqs,
        int64_t               sq1, int64_t sq2, int64_t sq3,
        int64_t               sk1, int64_t sk2, int64_t sk3,
        int64_t               sv1, int64_t sv2, int64_t sv3,
        int64_t               sg1, int64_t sg2, int64_t sg3,
        int64_t               sb1, int64_t sb2, int64_t sb3,
        int64_t               neqk1,
        int64_t               rq3,
        float                 scale,
        int64_t               state_slot_stride,
        int                   K,
        bool                  replay,
        const gdn_replay_args rep,
        dpct::queue_ptr       stream) {
    const size_t wg = (size_t) std::min<int64_t>(S_v, 64);
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>((size_t) n_seqs, (size_t) H, (size_t) S_v),
                          sycl::range<3>(1, 1, wg)),
        [=](sycl::nd_item<3> it) {
            const int64_t seq   = (int64_t) it.get_group(0);
            const int64_t h_idx = (int64_t) it.get_group(1);
            const int64_t col   = (int64_t) it.get_global_id(2);
            const int64_t iq1   = h_idx % neqk1;
            const int64_t iq3   = seq / rq3;

            const int64_t S_state = S_k * S_v;
            const int64_t head    = seq * H + h_idx;
            const float * s_in    = curr_state + head * S_state + col * S_k;
            float *       s_out   = state + head * S_state + col * S_k;

            float s_loc[256];
            for (int64_t i = 0; i < S_k; ++i) s_loc[i] = s_in[i];

            if (replay) {
                const int32_t * nr_row = rep.n_rep + (rep.has_ext ? seq * 65 : seq);
                const int64_t   n_r    = nr_row[0];
                const float *   pk     = rep.pk  + seq * rep.sk3 + iq1   * rep.sk1;
                const float *   pv     = rep.pv  + seq * rep.sv3 + h_idx * rep.sv1 + col;
                const float *   pgb    = rep.pgb + seq * rep.sg3 + h_idx * rep.sg1;
                for (int64_t u = 0; u < n_r; ++u) {
                    const int64_t rslot = (rep.has_ext && u < 32) ? nr_row[1 + u] : u;
                    const float * ku    = pk + rslot * rep.sk2;
                    const float   vu    = pv[rslot * rep.sv2];
                    const float   bu    = pgb[(rep.n_pend + rslot) * rep.sg2];
                    const float   gu    = ((rslot % r_upd) == 0) ? sycl::exp(pgb[(rslot / r_upd) * rep.sg2]) : 1.0f;
                    float dot = 0.0f;
                    for (int64_t i = 0; i < S_k; ++i) dot += s_loc[i] * ku[i];
                    const float d = (vu - gu * dot) * bu;
                    for (int64_t i = 0; i < S_k; ++i) s_loc[i] = gu * s_loc[i] + ku[i] * d;
                }
                if (rep.keep) {
                    for (int64_t i = 0; i < S_k; ++i) s_out[i] = s_loc[i];
                }
            }

            float *       attn_base = dst + (seq * n_out * H + h_idx) * S_v + col;
            const QKV_T * q_base    = q + iq3 * sq3 + iq1 * sq1;
            const QKV_T * k_base    = k + iq3 * sk3 + iq1 * sk1;
            const QKV_T * v_base    = v + seq * sv3 + h_idx * sv1 + col;
            const float * g_base    = g + seq * sg3 + h_idx * sg1;
            const float * b_base    = beta + seq * sb3 + h_idx * sb1;

            bool is_tree = false;
            int8_t save_slot[16];
            int8_t load_slot[16];
            int8_t root_slot = -1;
            const int64_t fork_slot_stride = n_seqs * H * S_state;
            float * fork_col = (rep.fork_buf != nullptr)
                ? (rep.fork_buf + head * S_state + col * S_k)
                : nullptr;
            if (replay && rep.has_ext && fork_col != nullptr && n_out >= 2 && n_out <= 16) {
                const int32_t * tp_src = rep.n_rep + seq * 65 + 33;
                int8_t tp[16];
                for (int tk = 0; tk < (int) n_out; ++tk) {
                    const int p = tp_src[tk];
                    tp[tk] = (int8_t) p;
                    if (p != tk - 1) {
                        is_tree = true;
                    }
                }
                if (is_tree) {
                    int8_t last_reload[16];
                    for (int i = 0; i < (int) n_out; ++i) {
                        save_slot[i]   = -1;
                        load_slot[i]   = -1;
                        last_reload[i] = -1;
                    }
                    int8_t root_last = -1;
                    for (int tk = 1; tk < (int) n_out; ++tk) {
                        const int p = (int) tp[tk];
                        if (p == -1) {
                            root_last = (int8_t) tk;
                        } else if (p != tk - 1) {
                            last_reload[p] = (int8_t) tk;
                        }
                    }
                    uint32_t used_mask = 0;
                    if (root_last >= 0) {
                        used_mask |= 1u;
                        root_slot = 0;
                    }
                    for (int tk = 0; tk < (int) n_out; ++tk) {
                        const int p = (int) tp[tk];
                        if (tk > 0 && p != tk - 1) {
                            const int8_t sl = (p == -1) ? root_slot : save_slot[p];
                            load_slot[tk] = sl;
                            if (p == -1) {
                                if (tk == root_last) used_mask &= ~(1u << sl);
                            } else {
                                if (tk == last_reload[p]) used_mask &= ~(1u << sl);
                            }
                        }
                        if (last_reload[tk] >= 0) {
                            int8_t sl = 0;
                            for (int s = 0; s < 8; ++s) {
                                if ((used_mask & (1u << s)) == 0) {
                                    used_mask |= (1u << s);
                                    sl = (int8_t) s;
                                    break;
                                }
                            }
                            save_slot[tk] = sl;
                        }
                    }
                    if (root_slot >= 0) {
                        float * fp = fork_col + (int64_t) root_slot * fork_slot_stride;
                        for (int64_t i = 0; i < S_k; ++i) fp[i] = s_loc[i];
                    }
                }
            }

            for (int64_t tok = 0; tok < n_out; ++tok) {
                if (is_tree && load_slot[tok] >= 0) {
                    const float * fp = fork_col + (int64_t) load_slot[tok] * fork_slot_stride;
                    for (int64_t i = 0; i < S_k; ++i) s_loc[i] = fp[i];
                }
                const float g_raw = g_base[tok * sg2];
                const float g_val = sycl::exp(g_raw);
                for (int64_t u = 0; u < r_upd; ++u) {
                    const int64_t st  = tok * r_upd + u;
                    const QKV_T * ku  = k_base + st * sk2;
                    const float   vu  = gdn_read_f32(v_base[st * sv2]);
                    const float   bu  = b_base[st * sb2];
                    const float   gu  = (u == 0) ? g_val : 1.0f;
                    float dot = 0.0f;
                    for (int64_t i = 0; i < S_k; ++i) dot += s_loc[i] * gdn_read_f32(ku[i]);
                    const float d = (vu - gu * dot) * bu;
                    for (int64_t i = 0; i < S_k; ++i) s_loc[i] = gu * s_loc[i] + gdn_read_f32(ku[i]) * d;
                }
                const QKV_T * qt = q_base + tok * sq2;
                float qdot = 0.0f;
                for (int64_t i = 0; i < S_k; ++i) qdot += s_loc[i] * gdn_read_f32(qt[i]);
                attn_base[tok * S_v * H] = qdot * scale;

                if (is_tree && save_slot[tok] >= 0) {
                    float * fp = fork_col + (int64_t) save_slot[tok] * fork_slot_stride;
                    for (int64_t i = 0; i < S_k; ++i) fp[i] = s_loc[i];
                }
                if (!replay) {
                    const int64_t slot = n_out - 1 - tok;
                    if (slot < K) {
                        float * dst_s = s_out + slot * state_slot_stride;
                        for (int64_t i = 0; i < S_k; ++i) dst_s[i] = s_loc[i];
                    }
                }
            }
            if (replay && !rep.keep) {
                for (int64_t i = 0; i < S_k; ++i) s_out[i] = s_loc[i];
            }
        });
}

template <int S_v, int C, bool KDA, bool keep_rs_t, bool replay, typename QKV_T = float>
void gated_delta_net_sycl(const QKV_T *     q,
                          const QKV_T *     k,
                          const QKV_T *     v,
                          const float *     g,
                          const float *     beta,
                          const float *     curr_state,
                          float *           dst,
                          float *           state,
                          int64_t           H,
                          int64_t           n_tokens,
                          int64_t           sq1,
                          int64_t           sq2,
                          int64_t           sq3,
                          int64_t           sk1,
                          int64_t           sk2,
                          int64_t           sk3,
                          int64_t           sv1,
                          int64_t           sv2,
                          int64_t           sv3,
                          int64_t           sb1,
                          int64_t           sb2,
                          int64_t           sb3,
                          const sycl::uint3 neqk1_magic,
                          const sycl::uint3 rq3_magic,
                          float             scale,
                          int64_t           state_slot_stride,
                          int               K,
                          const gdn_replay_args rep) {
    auto           item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const uint32_t h_idx    = item_ct1.get_group(2);
    const uint32_t sequence = item_ct1.get_group(1);
    // each warp owns C columns, using warp-level primitives to reduce across rows
    const int      lane     = item_ct1.get_local_id(2);
    const int      warp     = item_ct1.get_group(0) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    const int      col0     = warp * C;

    const uint32_t iq1 = fastmodulo(h_idx, neqk1_magic);
    const uint32_t iq3 = fastdiv(sequence, rq3_magic);

    float *       attn_data        = dst;

    // input state holds s0 only [S_v, S_v, H, n_seqs] — seq stride is D = H * S_v * S_v.
    // output state layout (per-slot D * n_seqs) — same per-(seq,head) offset as before.
    const int64_t state_in_offset      = sequence * H * S_v * S_v + h_idx * S_v * S_v;
    const int64_t state_out_offset     = (sequence * H + h_idx) * S_v * S_v;
    state += state_out_offset;
    curr_state += state_in_offset;
    attn_data += (sequence * n_tokens * H + h_idx) * S_v;

    constexpr int warp_size = ggml_sycl_get_physical_warp_size() < S_v ? ggml_sycl_get_physical_warp_size() : S_v;
    static_assert(S_v % warp_size == 0, "S_v must be a multiple of warp_size");
    static_assert(S_v % (C * gdn_warps) == 0, "S_v must be a multiple of the columns per work-group");
    static_assert(C <= warp_size, "the attn store puts column c in lane c");
    constexpr int rows_per_lane = (S_v + warp_size - 1) / warp_size;
    float         s_shard[C][rows_per_lane];
#pragma unroll
    for (int c = 0; c < C; c++) {
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            const int i   = r * warp_size + lane;
            s_shard[c][r] = curr_state[(col0 + c) * S_v + i];
        }
    }

    if constexpr (replay) {
        // the same state update as the main loop below, without the attention output
        const int32_t * nr_row = rep.n_rep + (rep.has_ext ? (int64_t) sequence * 65 : (int64_t) sequence);
        const int       n_r    = nr_row[0];
        const float * pk  = rep.pk  + sequence * rep.sk3 + iq1   * rep.sk1 + lane;
        const float * pv  = rep.pv  + sequence * rep.sv3 + h_idx * rep.sv1 + col0;
        const float * pgb = rep.pgb + sequence * rep.sg3 + h_idx * rep.sg1;

        for (int t = 0; t < n_r; t++) {
            const int     rslot    = (rep.has_ext && t < 32) ? nr_row[1 + t] : t;
            const float * g_t      = pgb + rslot * rep.sg2;
            const float   beta_val = pgb[(rep.n_pend + rslot) * rep.sg2];

            float k_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                k_reg[r] = pk[rslot * rep.sk2 + r * warp_size];
            }

            if constexpr (!KDA) {
                const float g_val = sycl::native::exp(*g_t);
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[rslot * rep.sv2 + c] - g_val * kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            } else {
                float g_reg[rows_per_lane];
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
                }
#pragma unroll
                for (int c = 0; c < C; c++) {
                    float kv_shard = 0.0f;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        kv_shard += g_reg[r] * s_shard[c][r] * k_reg[r];
                    }
                    const float kv_col    = warp_reduce_sum<warp_size>(kv_shard);
                    const float delta_col = (pv[rslot * rep.sv2 + c] - kv_col) * beta_val;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                    }
                }
            }
        }

        if (rep.keep) {
            float * out_col = state + col0 * S_v + lane;
#pragma unroll
            for (int c = 0; c < C; c++) {
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    out_col[c * S_v + r * warp_size] = s_shard[c][r];
                }
            }
        }
    }

    // snapshot slot mapping: slot 0 = most recent state, slot s = s tokens back.
    // When n_tokens < K only slots 0..n_tokens-1 are written; older slots are caller-owned.

    const QKV_T * qp = q + iq3 * sq3 + iq1 * sq1 + lane;
    const QKV_T * kp = k + iq3 * sk3 + iq1 * sk1 + lane;
    const QKV_T * vp = v + sequence * sv3 + h_idx * sv1 + col0;
    const float * bp = beta + sequence * sb3 + h_idx * sb1;
    const float * gp = g + (sequence * sb3 + h_idx * sb1) * (KDA ? S_v : 1);

    // q/k of the next token are loaded one iteration ahead to hide the load latency.
    float q_next[rows_per_lane];
    float k_next[rows_per_lane];
#pragma unroll
    for (int r = 0; r < rows_per_lane; r++) {
        q_next[r] = gdn_read_f32(qp[r * warp_size]);
        k_next[r] = gdn_read_f32(kp[r * warp_size]);
    }

    for (int t = 0; t < n_tokens; t++) {
        const float   beta_val = *bp;
        const float * g_t      = gp;
        bp += sb2;
        gp += sb2 * (KDA ? S_v : 1);

        float q_reg[rows_per_lane];
        float k_reg[rows_per_lane];
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_reg[r] = q_next[r];
            k_reg[r] = k_next[r];
        }
        if (t + 1 < n_tokens) {
            qp += sq2;
            kp += sk2;
        }
        // Load outside the branch: the last token reads its own row again.
        // A guarded load is 20% slower at 32 heads on Arc Pro B70.
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            q_next[r] = gdn_read_f32(qp[r * warp_size]);
            k_next[r] = gdn_read_f32(kp[r * warp_size]);
        }

        float v_reg[C];
#pragma unroll
        for (int c = 0; c < C; c++) {
            v_reg[c] = gdn_read_f32(vp[c]);
        }
        vp += sv2;

        if constexpr (replay && !KDA) {
            if (rep.st[0] != nullptr) {
                // keep the inputs of this token pending: one work-group per k head writes k, each warp its v columns
                const bool first_wg = item_ct1.get_group(0) == 0 && item_ct1.get_local_id(1) == 0;
                if (first_wg && h_idx < neqk1_magic.z()) {
                    float * dk = rep.st[0] + sequence * rep.st3[0] + t * rep.st2[0] + h_idx * S_v + lane;
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        dk[r * warp_size] = k_reg[r];
                    }
                }
                if (lane == 0) {
                    float * dv = rep.st[1] + sequence * rep.st3[1] + t * rep.st2[1] + h_idx * S_v + col0;
#pragma unroll
                    for (int c = 0; c < C; c++) {
                        dv[c] = v_reg[c];
                    }
                    if (first_wg) {
                        rep.st[2][sequence * rep.st3[2] + t * rep.st2[2] + h_idx] = *g_t;
                        rep.st[3][sequence * rep.st3[3] + t * rep.st2[3] + h_idx] = beta_val;
                    }
                }
            }
        }

        // attn[col] = g * (S^T q)[col] + delta[col] * (k . q), so no reduction waits for delta
        float kq_shard = 0.0f;
#pragma unroll
        for (int r = 0; r < rows_per_lane; r++) {
            kq_shard += k_reg[r] * q_reg[r];
        }
        const float kq = warp_reduce_sum<warp_size>(kq_shard);

        float out_lane = 0.0f;
        if constexpr (!KDA) {
            const float g_val = sycl::native::exp(*g_t);

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = (S^T k)[col], y: (S^T q)[col]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    acc.x() += s_shard[c][r] * k_reg[r];
                    acc.y() += s_shard[c][r] * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - g * kv[col]) * beta
                const float delta_col = (v_reg[c] - g_val * acc.x()) * beta_val;

                // S[i][col] = g * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_val * s_shard[c][r] + k_reg[r] * delta_col;
                }

                // the reductions broadcast, so lane c already holds column c's result
                out_lane = (lane == c) ? (g_val * acc.y() + delta_col * kq) * scale : out_lane;
            }
        } else {
            float g_reg[rows_per_lane];
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                g_reg[r] = sycl::native::exp(g_t[r * warp_size + lane]);
            }

#pragma unroll
            for (int c = 0; c < C; c++) {
                // x: kv[col] = sum_i g[i] * S[i][col] * k[i], y: sum_i g[i] * S[i][col] * q[i]
                sycl::float2 acc(0.0f, 0.0f);
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    const float gs = g_reg[r] * s_shard[c][r];
                    acc.x() += gs * k_reg[r];
                    acc.y() += gs * q_reg[r];
                }
                acc = warp_reduce_sum<warp_size>(acc);

                // delta[col] = (v[col] - kv[col]) * beta
                const float delta_col = (v_reg[c] - acc.x()) * beta_val;

                // S[i][col] = g[i] * S[i][col] + k[i] * delta[col]
#pragma unroll
                for (int r = 0; r < rows_per_lane; r++) {
                    s_shard[c][r] = g_reg[r] * s_shard[c][r] + k_reg[r] * delta_col;
                }

                out_lane = (lane == c) ? (acc.y() + delta_col * kq) * scale : out_lane;
            }
        }

        if (lane < C) {
            attn_data[col0 + lane] = out_lane;
        }

        attn_data += S_v * H;


    // Write state back to global memory
        if constexpr (keep_rs_t) {
            const int target_slot = (int) n_tokens - 1 - t;
            if (target_slot >= 0 && target_slot < K) {
                float * slot_col = state + target_slot * state_slot_stride + col0 * S_v + lane;
#pragma unroll
                for (int c = 0; c < C; c++) {
#pragma unroll
                    for (int r = 0; r < rows_per_lane; r++) {
                        slot_col[c * S_v + r * warp_size] = s_shard[c][r];
                    }
                }
            }
        }
    }

    if constexpr (!keep_rs_t) {
        if (replay && rep.keep) {
            return;
        }
        float * out_col = state + col0 * S_v + lane;
#pragma unroll
        for (int c = 0; c < C; c++) {
#pragma unroll
            for (int r = 0; r < rows_per_lane; r++) {
                out_col[c * S_v + r * warp_size] = s_shard[c][r];
            }
        }
    }
}

template <bool KDA, bool keep_rs_t, bool replay, typename QKV_T = float>
static void launch_gated_delta_net(const QKV_T *   q_d,
                                   const QKV_T *   k_d,
                                   const QKV_T *   v_d,
                                   const float *   g_d,
                                   const float *   b_d,
                                   const float *   s_d,
                                   float *         dst_d,
                                   float *         state_d,
                                   int64_t         S_v,
                                   int64_t         H,
                                   int64_t         n_tokens,
                                   int64_t         n_seqs,
                                   int64_t         sq1,
                                   int64_t         sq2,
                                   int64_t         sq3,
                                   int64_t         sk1,
                                   int64_t         sk2,
                                   int64_t         sk3,
                                   int64_t         sv1,
                                   int64_t         sv2,
                                   int64_t         sv3,
                                   int64_t         sb1,
                                   int64_t         sb2,
                                   int64_t         sb3,
                                   int64_t         neqk1,
                                   int64_t         rq3,
                                   float           scale,
                                   int64_t         state_slot_stride,
                                   int             K,
                                   const gdn_replay_args & rep,
                                   dpct::queue_ptr stream) {
    //TODO: Add chunked kernel for even faster pre-fill
    const int warp_size = ggml_sycl_info().devices[ggml_sycl_get_device()].warp_size;

    const sycl::uint3 neqk1_magic = init_fastdiv_values(neqk1);
    const sycl::uint3 rq3_magic   = init_fastdiv_values(rq3);

    auto launch = [&](auto sv_c, auto c_c) {
        constexpr int sv = decltype(sv_c)::value;
        constexpr int C  = decltype(c_c)::value;
        dpct::dim3 grid_dims(H, n_seqs, sv / (C * gdn_warps));
        dpct::dim3 block_dims(warp_size <= sv ? warp_size : sv, gdn_warps, 1);
        stream->parallel_for(sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                             [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 gated_delta_net_sycl<sv, C, KDA, keep_rs_t, replay, QKV_T>(
                                     q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2,
                                     sv3, sb1, sb2, sb3, neqk1_magic, rq3_magic, scale, state_slot_stride, K, rep);
                             });
    };
    // gdn_cols_wide columns per warp cut the q/k loads but launch fewer warps, so with few heads 1 column is faster.
    // 768 warps covers H=24 (Qwen3.8-27B TP=2) as well as H>=32 on Arc Pro B70.
    auto launch_sv = [&](auto sv_c) {
        if (H * n_seqs * S_v / gdn_cols_wide >= 768) {
            launch(sv_c, std::integral_constant<int, gdn_cols_wide>{});
        } else {
            launch(sv_c, std::integral_constant<int, 1>{});
        }
    };

    switch (S_v) {
        case 16:  launch_sv(std::integral_constant<int, 16>{});  break;
        case 32:  launch_sv(std::integral_constant<int, 32>{});  break;
        case 64:  launch_sv(std::integral_constant<int, 64>{});  break;
        case 128: launch_sv(std::integral_constant<int, 128>{}); break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

int ggml_sycl_gdn_xmx_combo(const sycl::device & device) {
#ifndef GGML_SYCL_SUPPORT_XMX
    GGML_UNUSED(device);
    return -1;
#else
    if (!g_ggml_sycl_gdn_chunked || g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F16) {
        return -1;
    }
    // F16 8x16x16 (combination 0, Xe2 and newer) or 8x8x16 (combination 4, Xe-HPG)
    const int combos = xmx_device_combos(device);
    return combos & (1 << 0) ? 0 : combos & (1 << 4) ? 4 : -1;
#endif
}

#ifdef GGML_SYCL_SUPPORT_XMX
namespace {

namespace mx = ggml_sycl_xmx::matrix;

// The recurrence S_t = g_t S_{t-1} + k_t d_t^T, d_t = b_t (v_t - g_t S_{t-1}^T k_t), o_t = scale S_t^T q_t
// over a chunk of C tokens, with G_r the gate's log summed over the chunk up to row r and S0 the
// state before it, is (the WY form of the delta rule)
//   (I + A) D = diag(b) V - diag(b e^G) K S0,  A[r][s] = b_r e^(G_r - G_s) k_r.k_s  (s < r)
//   D = U - W S0,  U = (I + A)^-1 diag(b) V,  W = (I + A)^-1 diag(b e^G) K
//   O = scale (diag(e^G) Q S0 + P D),         P[r][s] = e^(G_r - G_s) q_r.k_s      (s <= r)
//   S_C = e^(G_C) S0 + sum_s e^(G_C - G_s) k_s d_s^T
// Build U, W and P for all chunks in parallel. Only the second kernel needs the incoming state.
// Keep the solve and the state in F32. Round the operands of the matrix products to F16. The state update adds
// Kd D in compensated F16 (hi Kd hi D + hi Kd lo D + lo Kd hi D), because its rounding error accumulates in the
// state over all chunks. T diag(b) V, with T = (I + A)^-1, reaches the state through D, so it is compensated the same
// way (hi T hi bV + lo T hi bV + hi T lo bV). W only gets the lo T product.

// Clamp b v, the state and D to the F16 range before they become F16 operands, so an overflow saturates and does
// not put inf or NaN into the recurrent state. The other operands are bounded by 1 (L2-normed q and k, beta <= 1,
// log gate <= 0). NaN stays NaN.
static inline sycl::half gdn_f16(float x) {
    x = x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
    return (sycl::half) x;
}

// The F16 rounding error of gdn_f16(x), so gdn_f16(x) + gdn_f16_lo(x) carries about 22 bits of x.
static inline sycl::half gdn_f16_lo(float x) {
    x = x > 65504.0f ? 65504.0f : x < -65504.0f ? -65504.0f : x;
    return (sycl::half) (x - (float) (sycl::half) x);
}

template <int D> constexpr int gdn_chunk = D / 2;
constexpr int GDN_BLOCK  = 16; // diagonal block size for the triangular solve
constexpr int GDN_XMX_TM = 8;
constexpr int GDN_XMX_TK = 16;
constexpr int GDN_LD     = 4; // rows loaded together
constexpr int GDN_PARTS  = 4; // work-items per state column

struct gdn_chunk_args {
    const float * q;
    const float * k;
    const float * v;
    const float * g;
    const float * beta;
    int64_t       sq1, sq2, sq3;
    int64_t       sk1, sk2, sk3;
    int64_t       sv1, sv2, sv3;
    int64_t       sb1, sb2, sb3;  // g (scalar) and beta
    int64_t       neqk1;
    int64_t       rq3;
    int64_t       H;
    int64_t       n_tokens;
    int64_t       h0 = 0;  // first value head of this launch
    int64_t       HS = 0;  // value heads of this launch; scratch holds [n_seqs][HS]
    int64_t       TP = 0;  // n_tokens padded to whole chunks
    int64_t       NC = 0;
    float *       decay = nullptr;
    float *       U     = nullptr;
    sycl::half *  Wh    = nullptr;  // -W, [bh][TP][S_v]
    sycl::half *  QK    = nullptr;  // Qe and transposed decayed K, [bh][NC][2 * C * S_v]
    sycl::half *  Ph    = nullptr;  // P,  [bh][NC][C][C]
    sycl::half *  Kl    = nullptr;  // low part of the transposed decayed K, [bh][NC][S_v][C]

    const float * qrow(int64_t seq, int64_t h, int64_t t) const {
        return q + (seq / rq3) * sq3 + t * sq2 + (h % neqk1) * sq1;
    }
    const float * krow(int64_t seq, int64_t h, int64_t t) const {
        return k + (seq / rq3) * sk3 + t * sk2 + (h % neqk1) * sk1;
    }
    const float * vrow(int64_t seq, int64_t h, int64_t t) const { return v + seq * sv3 + t * sv2 + h * sv1; }
    int64_t       gb(int64_t seq, int64_t h, int64_t t) const { return seq * sb3 + t * sb2 + h * sb1; }
};

template <typename T> static auto gdn_lp(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}

template <typename T> static auto gdn_gp(T * p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

template <size_t TN> using gdn_acc = mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, GDN_XMX_TM, TN>;

template <int K, int stride, size_t TN, typename Group, typename A, typename B>
static inline void gdn_mad(Group sg, gdn_acc<TN> & acc, A a, B b) {
    constexpr int TM = GDN_XMX_TM;
    constexpr int TK = GDN_XMX_TK;
#pragma unroll
    for (int k = 0; k < K; k += TK) {
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::a, TM, TK, mx::layout::row_major> ma;
        mx::joint_matrix<sycl::sub_group, sycl::half, mx::use::b, TK, TN, mx::layout::ext_intel_packed> mb;
        mx::joint_matrix_load(sg, ma, a + k, stride);
        mx::joint_matrix_load(sg, mb, b + k * TN, TN * 2);
        mx::joint_matrix_mad(sg, acc, ma, mb, acc);
    }
}

// Each group prepares a single chunk of one value head.
template <int S_v, int parts, int SG>
static void gdn_chunk_wy(const gdn_chunk_args a, const sycl::nd_item<3> & it, float * A, float * X, float * sc) {
    constexpr int C    = gdn_chunk<S_v>;
    const int64_t seq  = it.get_group(0);
    const int64_t hl   = it.get_group(1);
    const int64_t h    = a.h0 + hl;
    const int64_t c    = it.get_group(2);
    const int     lid  = it.get_local_id(2);
    constexpr int NI   = parts * S_v;
    const int     col  = lid % S_v;
    const int     r_lo = (lid / S_v) * (C / parts);
    const int     r_hi = r_lo + C / parts;
    const int64_t bh   = seq * a.HS + hl;
    const int64_t base = bh * a.TP + c * C;
    float *       G    = sc;          // [C]
    float *       BE   = sc + C;      // [C]

    // Pad the tail with beta = 0 and log gate = 0 to leave the state unchanged.
    if (lid < C) {
        const int64_t t = c * C + lid;
        const int64_t i = a.gb(seq, h, t);
        BE[lid] = t < a.n_tokens ? a.beta[i] : 0.0f;
        G[lid]  = t < a.n_tokens ? a.g[i] : 0.0f;
    }
    sycl::group_barrier(it.get_group());
    if (lid == 0) {
        float sum = 0.0f;
        for (int r = 0; r < C; ++r) {
            sum += G[r];
            G[r] = sum;
        }
        a.decay[bh * a.NC + c] = sycl::exp(sum);
    }

    // Q K^T fits in U. The F32 W tile fits in the two F16 tiles for Qe and Kd.
    float *      Pc = a.U + base * S_v;
    sycl::half * qk = a.QK + 2 * base * S_v;
    float *      W  = (float *) qk;
    {
        constexpr int TM = GDN_XMX_TM;
        constexpr int TN = SG;
        constexpr int TK = GDN_XMX_TK;
        constexpr int NT = (C / TM) * (C / TN);
        static_assert(S_v % TK == 0 && S_v % SG == 0 && C % TN == 0, "whole tiles");
        const auto sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
        const int  sg_id = sg.get_group_id()[0];
        const int  n_sg  = NI / SG;
        // X holds K or Q by row, then K transposed and packed for joint_matrix.
        sycl::half * Rh = (sycl::half *) X;
        sycl::half * Kb = Rh + C * S_v;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float kv[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t = c * C + r0 + j;
                kv[j]           = t < a.n_tokens ? a.krow(seq, h, t)[col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int r = r0 + j;
                Rh[r * S_v + col] = (sycl::half) kv[j];
                Kb[(r / TN) * S_v * TN + ((col >> 1) * TN + r % TN) * 2 + (col & 1)] = (sycl::half) kv[j];
            }
        }
        sycl::group_barrier(it.get_group());
        // Reuse the packed K for both K K^T and Q K^T.
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                sycl::group_barrier(it.get_group());
                for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
                    float qv[GDN_LD];
#pragma unroll
                    for (int j = 0; j < GDN_LD; ++j) {
                        const int64_t t = c * C + r0 + j;
                        qv[j]           = t < a.n_tokens ? a.qrow(seq, h, t)[col] : 0.0f;
                    }
#pragma unroll
                    for (int j = 0; j < GDN_LD; ++j) {
                        Rh[(r0 + j) * S_v + col] = (sycl::half) qv[j];
                    }
                }
                sycl::group_barrier(it.get_group());
            }
            for (int tile = sg_id; tile < NT; tile += n_sg) {
                const int mt = tile / (C / TN);
                const int nt = tile % (C / TN);
                gdn_acc<TN> acc;
                mx::joint_matrix_fill(sg, acc, 0.0f);
                gdn_mad<S_v, S_v>(sg, acc, gdn_lp(Rh + mt * TM * S_v), gdn_lp(Kb + nt * S_v * TN));
                if (pass == 0) {
                    mx::joint_matrix_store(sg, acc, gdn_lp(A + mt * TM * C + nt * TN), C, mx::layout::row_major);
                } else {
                    mx::joint_matrix_store(sg, acc, gdn_gp(Pc + mt * TM * C + nt * TN), C, mx::layout::row_major);
                }
            }
        }
        sycl::group_barrier(it.get_group());
        for (int idx = lid; idx < C * C; idx += NI) {
            const int     r  = idx / C;
            const int     s  = idx - r * C;
            const int64_t tr = c * C + r;
            float         av = 0.0f, pv = 0.0f;
            if (s <= r && tr < a.n_tokens) {
                const float dec = sycl::exp(G[r] - G[s]);
                if (s < r) {
                    av = BE[r] * dec * A[idx];
                }
                pv = dec * Pc[idx];
            }
            A[idx] = av;
            a.Ph[(bh * a.NC + c) * C * C + idx] = (sycl::half) pv;
        }
        sycl::group_barrier(it.get_group());
    }

    {
        // Invert I + A in 16 x 16 blocks to limit serial forward substitution to 15 steps.
        constexpr int TM = GDN_XMX_TM;
        constexpr int TN = SG;
        constexpr int TK = GDN_XMX_TK;
        constexpr int B  = GDN_BLOCK;
        constexpr int NB = C / B;
        constexpr int NR = 2 * S_v / TN;  // column tiles of [U | W]
        static_assert(C % B == 0 && C % TK == 0, "whole blocks");
        const auto sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
        const int  sg_id = sg.get_group_id()[0];
        const int  n_sg  = NI / SG;

        float * T = X;          // [C][C]
        float * M = X + C * C;  // [NB - 1][B][B], A_ik T_kj summed over k
        for (int idx = lid; idx < C * C; idx += NI) {
            T[idx] = 0.0f;
        }
        sycl::group_barrier(it.get_group());
        // One work-item per column, independent of the matrix sub-group size.
        if (lid < C) {
            const int o = (lid / B) * B;
            const int j = lid % B;
            for (int r = j; r < B; ++r) {
                float v = r == j ? 1.0f : 0.0f;
                for (int q = j; q < r; ++q) {
                    v -= A[(o + r) * C + o + q] * T[(o + q) * C + o + j];
                }
                T[(o + r) * C + o + j] = v;
            }
        }
        sycl::group_barrier(it.get_group());
        // T_ij = -T_ii sum_{k = j}^{i - 1} A_ik T_kj. Process blocks in order of increasing i - j.
        for (int d = 1; d < NB; ++d) {
            const int n_el = (NB - d) * B * B;
            for (int idx = lid; idx < n_el; idx += NI) {
                const int bj = idx / (B * B);
                const int bi = bj + d;
                const int r  = (idx % (B * B)) / B;
                const int cc = idx % B;
                float     m  = 0.0f;
                for (int q = bj * B; q < bi * B; ++q) {
                    m += A[(bi * B + r) * C + q] * T[q * C + bj * B + cc];
                }
                M[idx] = m;
            }
            sycl::group_barrier(it.get_group());
            for (int idx = lid; idx < n_el; idx += NI) {
                const int bj = idx / (B * B);
                const int bi = bj + d;
                const int r  = (idx % (B * B)) / B;
                const int cc = idx % B;
                float     v  = 0.0f;
                for (int q = 0; q <= r; ++q) {
                    v -= T[(bi * B + r) * C + bi * B + q] * M[bj * B * B + q * B + cc];
                }
                T[(bi * B + r) * C + bj * B + cc] = v;
            }
            sycl::group_barrier(it.get_group());
        }
        // Reuse A for the F16 inverse and its rounding error.
        sycl::half * Th = (sycl::half *) A;
        sycl::half * Tl = Th + C * C;
        for (int idx = lid; idx < C * C; idx += NI) {
            Th[idx] = (sycl::half) T[idx];
            Tl[idx] = (sycl::half) (T[idx] - (float) Th[idx]);
        }
        sycl::group_barrier(it.get_group());
        // [b v | b e^G k] as the packed B operand, [NR][C / 2][TN][2]
        sycl::half * Rb = (sycl::half *) X;
        // The F16 rounding error of b v, packed the same way. It uses the space of Kl, which is written last.
        sycl::half * Vl = a.Kl + base * S_v;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float bv[GDN_LD], bk[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t = c * C + r0 + j;
                const bool    in = t < a.n_tokens;
                bv[j] = in ? a.vrow(seq, h, t)[col] : 0.0f;
                bk[j] = in ? a.krow(seq, h, t)[col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int   r  = r0 + j;
                const int   n1 = S_v + col;
                const int   iv = (col / TN) * C * TN + ((r >> 1) * TN + col % TN) * 2 + (r & 1);
                const float x  = BE[r] * bv[j];
                Rb[iv] = gdn_f16(x);
                Vl[iv] = gdn_f16_lo(x);
                Rb[(n1 / TN) * C * TN + ((r >> 1) * TN + n1 % TN) * 2 + (r & 1)] =
                    (sycl::half) (BE[r] * sycl::exp(G[r]) * bk[j]);
            }
        }
        sycl::group_barrier(it.get_group());
        for (int tile = sg_id; tile < (C / TM) * NR; tile += n_sg) {
            const int mt = tile / NR;
            const int nt = tile % NR;
            gdn_acc<TN> acc;
            mx::joint_matrix_fill(sg, acc, 0.0f);
            gdn_mad<C, C>(sg, acc, gdn_lp(Th + mt * TM * C), gdn_lp(Rb + nt * C * TN));
            gdn_mad<C, C>(sg, acc, gdn_lp(Tl + mt * TM * C), gdn_lp(Rb + nt * C * TN));
            if (nt < S_v / TN) {
                gdn_mad<C, C>(sg, acc, gdn_lp(Th + mt * TM * C), gdn_gp(Vl + nt * C * TN));
            }
            float * out = (nt < S_v / TN ? a.U + base * S_v + nt * TN : W + (nt - S_v / TN) * TN) + mt * TM * S_v;
            mx::joint_matrix_store(sg, acc, gdn_gp(out), S_v, mx::layout::row_major);
        }
        sycl::group_barrier(it.get_group());
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float w[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                w[j] = W[(r0 + j) * S_v + col];
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                a.Wh[(base + r0 + j) * S_v + col] = (sycl::half) -w[j];
            }
        }
        sycl::group_barrier(it.get_group());
    }

    {
        // All reads of W are complete. Store Qe and the transposed decayed keys.
        sycl::half * kd = qk + C * S_v + col * C;
        sycl::half * kl = a.Kl + base * S_v + col * C;
        for (int r0 = r_lo; r0 < r_hi; r0 += GDN_LD) {
            float qv[GDN_LD], kv[GDN_LD];
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int64_t t  = c * C + r0 + j;
                const bool    in = t < a.n_tokens;
                qv[j] = in ? a.qrow(seq, h, t)[col] : 0.0f;
                kv[j] = in ? a.krow(seq, h, t)[col] : 0.0f;
            }
#pragma unroll
            for (int j = 0; j < GDN_LD; ++j) {
                const int r = r0 + j;
                const float      kdv = sycl::exp(G[C - 1] - G[r]) * kv[j];
                const sycl::half kdh = kdv;
                qk[r * S_v + col]    = (sycl::half) (sycl::exp(G[r]) * qv[j]);
                kd[r]                = kdh;
                kl[r]                = (sycl::half) (kdv - (float) kdh);
            }
        }
    }
}

// Each ESIMD work-item owns MR rows of a 16-column state tile. The two packed
// right operands live in SLM so all four products can use the fused GEMM K loop.
template <int MR> struct gdn_plain {
    using elem = sycl::half;
    static constexpr int qk = GROUPED_GEMM_QK;
    static constexpr bool plain = true;
    struct raw { grouped_gemm_esimd::simd<uint32_t, MR * 16> q; };
    struct sb_t {};
    template <typename Sl> static ESIMD_INLINE void load_sb(sb_t &, const Sl &, int) {}
    template <typename Sl> static ESIMD_INLINE void load(raw & r, sb_t &, const Sl & sl, int kb, int) {
        r.q = sl.template rows<16>({0, 64, 0}, kb, 0);
    }
};

template <int MR> using gdn_core = grouped_gemm_core<gdn_plain<MR>, sycl::half, grouped_gemm_arch<ggml_sycl_xmx::xe2, MR>, 1, 1, false>;

template <int K, int MR>
static ESIMD_INLINE void gdn_product(gdn_core<MR> & core, const sycl::half * a, uint32_t b) {
    constexpr int steps = K / GROUPED_GEMM_QK;
    grouped_gemm_esimd::slice<MR, ggml_sycl_xmx::xe2> sl = { (const uint8_t *) a, MR, steps, MR * steps, 0, false, 64 };
#pragma unroll
    for (int kb = 0; kb < steps; ++kb) {
        core.step(sl, grouped_gemm_slm_b{ b }, 16, K, 0, kb);
    }
}

static ESIMD_INLINE void gdn_pack(uint32_t offset, grouped_gemm_esimd::simd<float, 8 * 16> values) {
    using namespace sycl::ext::intel::esimd;
    // saturate like gdn_f16
    values.merge(simd<float, 8 * 16>(65504.0f), values > 65504.0f);
    values.merge(simd<float, 8 * 16>(-65504.0f), values < -65504.0f);
    simd<sycl::half, 128> packed;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        packed.select<16, 2>((r / 2) * 32 + r % 2) = values.select<16, 1>(r * 16);
    }
    slm_block_store<uint32_t, 64>(offset, packed.bit_cast_view<uint32_t>());
}

// The F16 rounding error of the values gdn_pack stores, packed the same way.
static ESIMD_INLINE void gdn_pack_lo(uint32_t offset, grouped_gemm_esimd::simd<float, 8 * 16> values) {
    using namespace sycl::ext::intel::esimd;
    values.merge(simd<float, 8 * 16>(65504.0f), values > 65504.0f);
    values.merge(simd<float, 8 * 16>(-65504.0f), values < -65504.0f);
    simd<float, 8 * 16> hi = simd<sycl::half, 8 * 16>(values);
    gdn_pack(offset, values - hi);
}

template <int D, int MR>
static void gdn_advance_core(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs, const float * curr_state,
                             float * dst, float * state, float scale) {
    constexpr int C = gdn_chunk<D>;
    constexpr int N = 16;
    constexpr int threads = D / MR;
    static_assert(D % MR == 0 && C % MR == 0 && D >= C && MR % 8 == 0, "whole state and residual tiles");
    stream->parallel_for(sycl::nd_range<1>(n_seqs * a.HS * (D / N) * threads, threads),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            if constexpr (!grouped_gemm_built<grouped_gemm_xe2>()) {
                return;
            }
            constexpr uint32_t delta    = D * N * sizeof(sycl::half);
            constexpr uint32_t delta_lo = (D + C) * N * sizeof(sycl::half);
            slm_init<(D + 2 * C) * N * sizeof(sycl::half)>();
            const int row = it.get_local_id(0) * MR;
            const int col = (it.get_group(0) % (D / N)) * N;
            const int64_t bh = it.get_group(0) / (D / N);
            const int64_t seq = bh / a.HS;
            const int64_t h = a.h0 + bh % a.HS;
            const int64_t start = ((seq * a.H + h) * D + col) * D + row;

            // Keep the recurrent state in registers, transposed from the cache.
            gdn_core<MR> s;
            s.init(C / GROUPED_GEMM_QK);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                simd<float, MR> column = block_load<float, MR>(curr_state + start + j * D, element_aligned_tag{});
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    s.acc[g][0].template select<8, N>(j) = column.template select<8, 1>(g * 8);
                }
            }
            for (int64_t c = 0; c < a.NC; ++c) {
                const int64_t base = bh * a.TP + c * C;
                const sycl::half * qk = a.QK + 2 * base * D;
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    gdn_pack((row + g * 8) * N * sizeof(sycl::half), s.acc[g][0]);
                }
                barrier();
                if (row < C) {
                    // D = U - W S
                    gdn_core<MR> d;
                    d.init(D / GROUPED_GEMM_QK);
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        d.acc[r / 8][0].template select<N, 1>((r % 8) * N) =
                            block_load<float, N>(a.U + (base + row + r) * D + col);
                    }
                    gdn_product<D, MR>(d, a.Wh + (base + row) * D, 0);
#pragma unroll
                    for (int g = 0; g < MR / 8; ++g) {
                        gdn_pack(delta + (row + g * 8) * N * sizeof(sycl::half), d.acc[g][0]);
                        gdn_pack_lo(delta_lo + (row + g * 8) * N * sizeof(sycl::half), d.acc[g][0]);
                    }
                }
                barrier();
                if (row < C) {
                    // O = Qe S + P D
                    gdn_core<MR> o;
                    o.init((D + C) / GROUPED_GEMM_QK);
                    gdn_product<D, MR>(o, qk + row * D, 0);
                    gdn_product<C, MR>(o, a.Ph + ((bh * a.NC + c) * C + row) * C, delta);
#pragma unroll
                    for (int r = 0; r < MR; ++r) {
                        const int64_t t = c * C + row + r;
                        if (t < a.n_tokens) {
                            simd<float, N> y = o.acc[r / 8][0].template select<N, 1>((r % 8) * N);
                            block_store<float, N>(dst + ((seq * a.n_tokens + t) * a.H + h) * D + col, y * scale);
                        }
                    }
                }
                // S = exp(G) S + Kd D, compensated
                const float decay = a.decay[bh * a.NC + c];
#pragma unroll
                for (int g = 0; g < MR / 8; ++g) {
                    s.acc[g][0] *= decay;
                }
                gdn_product<C, MR>(s, qk + C * D + row * C, delta);
                gdn_product<C, MR>(s, qk + C * D + row * C, delta_lo);
                gdn_product<C, MR>(s, a.Kl + base * D + row * C, delta);
                barrier();
            }
#pragma unroll
            for (int j = 0; j < N; ++j) {
                block_store<float, MR>(state + start + j * D, s.column(j), element_aligned_tag{});
            }
        });
}

// Each group advances one column tile of a head through all chunks.
template <int S_v, int SG>
static void gdn_advance(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs, const float * curr_state,
                        float * dst, float * state, float scale) {
    constexpr int C    = gdn_chunk<S_v>;
    constexpr int TN   = SG;
    constexpr int TM   = GDN_XMX_TM;
    constexpr int TK   = GDN_XMX_TK;
    constexpr int n_sg = 16;
    constexpr int NI   = n_sg * SG;
    static_assert(S_v % TK == 0 && C % TK == 0 && C % TM == 0 && S_v % TM == 0, "whole tiles");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1>      Sf(S_v * TN, cgh);  // the state columns, f32, [S_v][TN]
        sycl::local_accessor<sycl::half, 1> Sh(S_v * TN, cgh);  // the same, f16 packed B operand
        sycl::local_accessor<float, 1>      Df(C * TN, cgh);    // d of the chunk, [C][TN]
        sycl::local_accessor<sycl::half, 1> Dh(C * TN, cgh);    // the same, f16 packed B operand
        sycl::local_accessor<sycl::half, 1> Dl(C * TN, cgh);    // its f16 rounding error, packed the same way
        sycl::local_accessor<float, 1>      Of(C * TN, cgh);    // outputs of the chunk, [C][TN]
        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(n_seqs, a.HS, (size_t) (S_v / TN) * NI), sycl::range<3>(1, 1, NI)),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(SG))]] {
                if constexpr (!xmx_built<SG>()) {
                    return;
                }
                const auto    sg    = ggml_sycl_xmx::sub_group_of<SG>(it);
                const int     sg_id = sg.get_group_id()[0];
                const int     lid   = it.get_local_linear_id();
                const int64_t seq   = it.get_group(0);
                const int64_t h     = a.h0 + it.get_group(1);
                const int     j0    = it.get_group(2) * TN;
                const int64_t bh    = seq * a.HS + it.get_group(1);
                const int64_t gbh   = seq * a.H + h;
                const auto    wg    = it.get_group();

                const auto sf_p = Sf.get_multi_ptr<sycl::access::decorated::no>();
                const auto sh_p = Sh.get_multi_ptr<sycl::access::decorated::no>();
                const auto df_p = Df.get_multi_ptr<sycl::access::decorated::no>();
                const auto dh_p = Dh.get_multi_ptr<sycl::access::decorated::no>();
                const auto dl_p = Dl.get_multi_ptr<sycl::access::decorated::no>();
                const auto of_p = Of.get_multi_ptr<sycl::access::decorated::no>();

                // state column j of s0 is S0[:, j]: element i at col * S_v + i
                const int64_t in_base = gbh * S_v * S_v;
                for (int idx = lid; idx < S_v * TN; idx += NI) {
                    const int i = idx / TN;
                    const int n = idx % TN;
                    Sf[idx]     = curr_state[in_base + (int64_t) (j0 + n) * S_v + i];
                }
                sycl::group_barrier(wg);

                for (int64_t c = 0; c < a.NC; ++c) {
                    const int64_t base = bh * a.TP + c * C;

                    // Pack adjacent rows in pairs for the B operand.
                    for (int idx = lid; idx < S_v * TN; idx += NI) {
                        const int i = idx / TN;
                        const int n = idx % TN;
                        Sh[((i >> 1) * TN + n) * 2 + (i & 1)] = gdn_f16(Sf[idx]);
                    }
                    sycl::group_barrier(wg);

                    // D = U + (-W) S0
                    for (int mt = sg_id; mt < C / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_load(sg, acc, gdn_gp(a.U + (base + mt * TM) * S_v + j0), S_v, mx::layout::row_major);
                        gdn_mad<S_v, S_v>(sg, acc, gdn_gp(a.Wh + (base + mt * TM) * S_v), sh_p);
                        mx::joint_matrix_store(sg, acc, df_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);

                    for (int idx = lid; idx < C * TN; idx += NI) {
                        const int r = idx / TN;
                        const int n = idx % TN;
                        Dh[((r >> 1) * TN + n) * 2 + (r & 1)] = gdn_f16(Df[idx]);
                        Dl[((r >> 1) * TN + n) * 2 + (r & 1)] = gdn_f16_lo(Df[idx]);
                    }
                    sycl::group_barrier(wg);

                    // O = Qe S0 + P D
                    for (int mt = sg_id; mt < C / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_fill(sg, acc, 0.0f);
                        gdn_mad<S_v, S_v>(sg, acc, gdn_gp(a.QK + (2 * base + mt * TM) * S_v), sh_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.Ph + (bh * a.NC + c) * C * C + mt * TM * C), dh_p);
                        mx::joint_matrix_store(sg, acc, of_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);

                    const float eg = a.decay[bh * a.NC + c];
                    for (int idx = lid; idx < C * TN; idx += NI) {
                        const int     r = idx / TN;
                        const int     n = idx % TN;
                        const int64_t t = c * C + r;
                        if (t < a.n_tokens) {
                            dst[((seq * a.n_tokens + t) * a.H + h) * S_v + j0 + n] = Of[idx] * scale;
                        }
                    }
                    for (int idx = lid; idx < S_v * TN; idx += NI) {
                        Sf[idx] *= eg;
                    }
                    sycl::group_barrier(wg);

                    // S_C = e^(G_C) S0 + Kd D, compensated
                    for (int mt = sg_id; mt < S_v / TM; mt += n_sg) {
                        gdn_acc<TN> acc;
                        mx::joint_matrix_load(sg, acc, sf_p + mt * TM * TN, TN, mx::layout::row_major);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.QK + (2 * base + C) * S_v + mt * TM * C), dh_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.QK + (2 * base + C) * S_v + mt * TM * C), dl_p);
                        gdn_mad<C, C>(sg, acc, gdn_gp(a.Kl + base * S_v + mt * TM * C), dh_p);
                        mx::joint_matrix_store(sg, acc, sf_p + mt * TM * TN, TN, mx::layout::row_major);
                    }
                    sycl::group_barrier(wg);
                }

                for (int idx = lid; idx < S_v * TN; idx += NI) {
                    const int i = idx / TN;
                    const int n = idx % TN;
                    state[gbh * S_v * S_v + (int64_t) (j0 + n) * S_v + i] = Sf[idx];
                }
            });
    });
}

template <int S_v, int parts, int SG>
static void gdn_prepare(dpct::queue_ptr stream, gdn_chunk_args a, int64_t n_seqs) {
    constexpr int C  = gdn_chunk<S_v>;
    constexpr int NI = S_v * parts;
    static_assert(C * C + (C - GDN_BLOCK) * GDN_BLOCK <= C * S_v, "inverse and block sums fit in X");
    static_assert(C % (parts * GDN_LD) == 0, "whole row groups");
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> A(C * C, cgh);
        sycl::local_accessor<float, 1> X(C * S_v, cgh);
        sycl::local_accessor<float, 1> sc(2 * C, cgh);
        const sycl::nd_range<3> range(sycl::range<3>(n_seqs, a.HS, a.NC * NI), sycl::range<3>(1, 1, NI));
        cgh.parallel_for(range, [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(SG))]] {
            if constexpr (xmx_built<SG>()) {
                gdn_chunk_wy<S_v, parts, SG>(a, it, A.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             X.get_multi_ptr<sycl::access::decorated::no>().get(),
                                             sc.get_multi_ptr<sycl::access::decorated::no>().get());
            }
        });
    });
}

template <int S_v>
static bool gdn_chunked(ggml_backend_sycl_context & ctx, gdn_chunk_args a, int64_t n_seqs, const float * s_d,
                        float * dst_d, float * state_d, float scale) {
    constexpr int C   = gdn_chunk<S_v>;
    const int64_t bh  = n_seqs * a.H;

    // Both kernels distribute work over value heads and sequences. Short prompts favor the recurrent kernel.
    // On B60 the recurrent kernel stays competitive longest at 6-11 independent heads.
    const int min_tokens = bh <= 5 || bh >= 24 ? 320 : bh >= 12 ? 448 : 1024;
    if (a.n_tokens < min_tokens) {
        return false;
    }

    const auto stream = ctx.stream();
    const auto & info = ggml_sycl_info();
    if (info.devices[ctx.device].smpbo < (C * C + C * S_v + 2 * C) * sizeof(float) ||
        info.max_work_group_sizes[ctx.device] < S_v * GDN_PARTS) {
        return false;
    }

    const sycl_device_info & dev = info.devices[ctx.device];
    if (dev.gdn_xmx_combo < 0) {
        return false;
    }

    a.NC = (a.n_tokens + C - 1) / C;
    a.TP = a.NC * C;

    // Limit pool scratch to 176 MiB plus one float per chunk. Process the heads in equal slices that fit.
    constexpr int64_t token_bytes = S_v * sizeof(float) + (4 * S_v + C) * sizeof(sycl::half);
    const int64_t     max_heads   = (int64_t(176) << 20) / (token_bytes * n_seqs * a.TP);
    if (max_heads < 1) {
        return false;
    }
    const int64_t n_slices = (a.H + max_heads - 1) / max_heads;
    const int64_t HS       = (a.H + n_slices - 1) / n_slices;

    const int64_t rows = n_seqs * HS * a.TP;
    ggml_sycl_pool_alloc<float> u(ctx.pool(), rows * S_v + n_seqs * HS * a.NC);
    ggml_sycl_pool_alloc<sycl::half> hs(ctx.pool(), rows * (4 * S_v + C));
    a.U     = u.get();
    a.decay = a.U + rows * S_v;
    a.Wh    = hs.get();
    a.QK    = a.Wh + rows * S_v;
    a.Ph    = a.QK + 2 * rows * S_v;
    a.Kl    = a.Ph + rows * C;

    for (a.h0 = 0; a.h0 < a.H; a.h0 += HS) {
        a.HS = std::min(HS, a.H - a.h0);
        const int64_t sbh = n_seqs * a.HS;
        xmx_visit_combo(dev.gdn_xmx_combo, [&](auto tile) {
            constexpr int SG = decltype(tile)::SG;
            gdn_prepare<S_v, GDN_PARTS, SG>(stream, a, n_seqs);
            if constexpr (SG == 16 && grouped_gemm_built<grouped_gemm_xe2>()) {
                if (dev.gdn_fused_core) {
                    // More independent heads allow a thread to process more rows per load of B.
                    const int mr = S_v == 128 ? (sbh >= 32 ? 32 : sbh >= 16 ? 16 : 8) : (sbh >= 48 ? 16 : 8);
                    if (S_v == 128 && mr == 32) {
                        gdn_advance_core<S_v, 32>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    } else if (mr == 16) {
                        gdn_advance_core<S_v, 16>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    } else {
                        gdn_advance_core<S_v, 8>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
                    }
                    return;
                }
            }
            gdn_advance<S_v, SG>(stream, a, n_seqs, s_d, dst_d, state_d, scale);
        });
    }
    return true;
}
} // namespace
#endif


bool ggml_sycl_gated_delta_net_esimd_prologue_supported(int device, const ggml_tensor * dst,
                                                        bool need_qk_norm, bool need_direct_pend) {
    GGML_UNUSED(device);
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (!g_ggml_sycl_enable_esimd || !dst || dst->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }
    const ggml_tensor * src_q = dst->src[0];
    const ggml_tensor * src_k = dst->src[1];
    const ggml_tensor * src_v = dst->src[2];
    const ggml_tensor * src_g = dst->src[3];
    const ggml_tensor * src_pk = dst->src[6];
    if (!src_q || !src_k || !src_v || !src_g || src_g->ne[0] != 1) {
        return false;
    }
    const bool is_gdp_rect = (src_k->ne[0] == 128 && src_v->ne[0] == 64 && src_v->ne[2] == 3 * src_q->ne[2]);
    if (is_gdp_rect) {
        if (need_qk_norm && src_q->type != GGML_TYPE_F32) {
            return false;
        }
        if (need_direct_pend) {
            return src_pk != nullptr && src_v->ne[3] == 1 && src_q->ne[1] == src_v->ne[1];
        }
        return true;
    }
    if (src_v->ne[0] != 128 || src_k->ne[0] != 128 || src_v->ne[2] != src_q->ne[2]) {
        return false;
    }
    if (need_qk_norm && src_q->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t H      = src_v->ne[1];
    const int64_t n_seqs = src_v->ne[3];
    const int64_t neqk1  = src_q->ne[1];
#ifdef GGML_SYCL_SUPPORT_XMX
    if (src_pk == nullptr && g_ggml_sycl_gdn_chunked != 0 && src_q->type == GGML_TYPE_F32 &&
        src_k->type == GGML_TYPE_F32 && src_v->type == GGML_TYPE_F32 && ggml_get_op_params_i32(dst, 0) == 1) {
        const int64_t bh = n_seqs * H;
        const int min_tokens = bh <= 5 || bh >= 24 ? 320 : bh >= 12 ? 448 : 1024;
        if (src_v->ne[2] >= min_tokens && device >= 0 && ggml_sycl_info().devices[device].gdn_xmx_combo >= 0) {
            return false;
        }
    }
#endif
    if (src_pk != nullptr) {
        static const int gdn_esimd_rep = ggml_sycl_get_env("GGML_SYCL_GDN_ESIMD_REPLAY", 1);
        if (!gdn_esimd_rep) {
            return false;
        }
        if (need_direct_pend) {
            if (n_seqs != 1 || neqk1 <= 0 || (H % neqk1) != 0 || (H / neqk1) > 2) {
                return false;
            }
        }
        return true;
    }
    if (need_direct_pend) {
        return false;
    }
    if (need_qk_norm) {
#if defined(GGML_SYCL_GDN_HAS_F16_XMX)
        static const int gdn_chunk_xmx   = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNK_XMX", 1);
        static const int gdn_chunk_min_t = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNK_MIN_T", 32);
        const int K = ggml_get_op_params_i32(dst, 0);
        const int64_t total_h = H * n_seqs;
        if (gdn_chunk_xmx && g_ggml_sycl_enable_xmx_esimd && ggml_sycl_xmx_enabled(device) &&
            K == 1 && src_v->ne[2] >= gdn_chunk_min_t &&
            ((gdn_chunk_xmx >= 2 && total_h <= 32) || (total_h >= 8 && total_h <= 32))) {
            return true;
        }
#endif
        static const int gdn_esimd_c4 = ggml_sycl_get_env("GGML_SYCL_GDN_ESIMD_C4", 1);
        return gdn_esimd_c4 && H * n_seqs > 16;
    }
    return false;
#else
    GGML_UNUSED(dst); GGML_UNUSED(need_qk_norm); GGML_UNUSED(need_direct_pend);
    return false;
#endif
}

template <typename ESIMD_QKV_T, typename SYCL_QKV_T>
static void ggml_sycl_op_gated_delta_net_impl_t(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                                const ggml_sycl_gated_delta_net_fused_cache * cache,
                                                const ggml_sycl_gated_delta_net_prologue * pro = nullptr) {
    constexpr bool is_f32 = std::is_same_v<ESIMD_QKV_T, float>;
    ggml_tensor * src_q     = dst->src[0];
    ggml_tensor * src_k     = dst->src[1];
    ggml_tensor * src_v     = dst->src[2];
    ggml_tensor * src_g     = dst->src[3];
    ggml_tensor * src_beta  = dst->src[4];
    ggml_tensor * src_state = dst->src[5];

    GGML_TENSOR_LOCALS(int64_t, neq, src_q, ne);
    GGML_TENSOR_LOCALS(size_t , nbq, src_q, nb);
    GGML_TENSOR_LOCALS(int64_t, nek, src_k, ne);
    GGML_TENSOR_LOCALS(size_t , nbk, src_k, nb);
    GGML_TENSOR_LOCALS(int64_t, nev, src_v, ne);
    GGML_TENSOR_LOCALS(size_t,  nbv, src_v, nb);
    GGML_TENSOR_LOCALS(size_t,  nbb, src_beta, nb);

    const int64_t S_k      = nek0;
    const int64_t S_v      = nev0;
    const int64_t H        = nev1;
    const int64_t n_tokens = nev2;
    const int64_t n_out    = neq2;
    const int64_t r_upd    = n_tokens / n_out;
    const int64_t n_seqs   = nev3;

    const bool kda = (src_g->ne[0] == S_v && S_k == S_v);

    GGML_ASSERT(neq1 == nek1);
    const int64_t neqk1 = neq1;

    const int64_t rq3 = nev3 / neq3;

    const bool use_pro_qk   = is_f32 && (pro != nullptr && pro->use_qk_norm);
    const bool use_raw_v    = is_f32 && (pro != nullptr && pro->use_raw_v);
    const bool use_dir_pend = (pro != nullptr && pro->use_direct_pend);
    const ESIMD_QKV_T * q_d = use_pro_qk ? (const ESIMD_QKV_T *) pro->raw_q : (const ESIMD_QKV_T *) src_q->data;
    const ESIMD_QKV_T * k_d = use_pro_qk ? (const ESIMD_QKV_T *) pro->raw_k : (const ESIMD_QKV_T *) src_k->data;
    const ESIMD_QKV_T * v_d = use_raw_v  ? (const ESIMD_QKV_T *) pro->raw_v : (const ESIMD_QKV_T *) src_v->data;
    const SYCL_QKV_T *  q_s = (const SYCL_QKV_T *) q_d;
    const SYCL_QKV_T *  k_s = (const SYCL_QKV_T *) k_d;
    const SYCL_QKV_T *  v_s = (const SYCL_QKV_T *) v_d;
    const float * g_d = (const float *) src_g->data;
    const float * b_d = (const float *) src_beta->data;

    const float * s_d   = (const float *) src_state->data;
    float *       dst_d = (float *) dst->data;

    GGML_ASSERT(ggml_is_contiguous_rows(src_q));
    GGML_ASSERT(ggml_is_contiguous_rows(src_k));
    GGML_ASSERT(ggml_is_contiguous_rows(src_v));
    GGML_ASSERT(src_g->ne[0] == 1 || kda);
    GGML_ASSERT(ggml_is_contiguous(src_g));
    GGML_ASSERT(ggml_is_contiguous(src_beta));
    GGML_ASSERT(ggml_is_contiguous(src_state));

    // strides in q/k/v elements (beta strides in floats, used for both g and beta)
    constexpr size_t qkv_ts = sizeof(ESIMD_QKV_T);
    const int64_t sq1 = use_pro_qk ? pro->sq1 : nbq1 / qkv_ts;
    const int64_t sq2 = use_pro_qk ? pro->sq2 : nbq2 / qkv_ts;
    const int64_t sq3 = use_pro_qk ? pro->sq3 : nbq3 / qkv_ts;
    // k can have its own layout (a permuted or padded view), only its rows must be contiguous
    const int64_t sk1    = use_pro_qk ? pro->sk1 : nbk1 / qkv_ts;
    const int64_t sk2    = use_pro_qk ? pro->sk2 : nbk2 / qkv_ts;
    const int64_t sk_tok = (use_pro_qk && pro->sk_tok > 0) ? pro->sk_tok : (r_upd * sk2);
    const int64_t sk3    = use_pro_qk ? pro->sk3 : nbk3 / qkv_ts;
    const int64_t sv1    = use_raw_v ? pro->sv1 : nbv1 / qkv_ts;
    const int64_t sv2    = use_raw_v ? pro->sv2 : nbv2 / qkv_ts;
    const int64_t sv_tok = (use_raw_v && pro->sv_tok > 0) ? pro->sv_tok : (r_upd * sv2);
    const int64_t sv3    = use_raw_v ? pro->sv3 : nbv3 / qkv_ts;
    const int64_t sg1 = src_g->nb[1] / sizeof(float);
    const int64_t sg2 = src_g->nb[2] / sizeof(float);
    const int64_t sg3 = src_g->nb[3] / sizeof(float);
    const int64_t sb1 = nbb1 / sizeof(float);
    const int64_t sb2 = nbb2 / sizeof(float);
    const int64_t sb3 = nbb3 / sizeof(float);

    const float scale = 1.0f / sqrtf((float) S_k);

    dpct::queue_ptr stream = ctx.stream();

    // K (snapshot slot count) is an op param; state holds s0 only [S_k, S_v, H, n_seqs].
    const int K = ggml_get_op_params_i32(dst, 0);
    const bool keep_rs = K > 1;

    // recurrent state -> dst tail (after attention scores), or the cache when fusing
    float * state_d           = dst_d + S_v * H * n_out * n_seqs;
    int64_t state_slot_stride = S_k * S_v * H * n_seqs;
    if (cache != nullptr) {
        state_d           = cache->data;
        state_slot_stride = cache->slot_stride;
    }

    const ggml_tensor * src_pk = dst->src[6];
    gdn_replay_args     rep    = {};
    if (src_pk != nullptr) {
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        const ggml_tensor * src_nr  = dst->src[9];

        GGML_ASSERT(K == 1);
        GGML_ASSERT(src_pv != nullptr && src_pgb != nullptr && src_nr != nullptr);
        GGML_ASSERT(src_pk->type == GGML_TYPE_F32 && src_pv->type == GGML_TYPE_F32 && src_pgb->type == GGML_TYPE_F32);
        const bool has_ext = (src_nr->ne[0] == 65 && src_nr->ne[1] == n_seqs);
        GGML_ASSERT(src_nr->type == GGML_TYPE_I32 && ggml_is_contiguous(src_nr) &&
                    (ggml_nelements(src_nr) == n_seqs || has_ext));
        GGML_ASSERT(src_pk->nb[0] == sizeof(float) && src_pv->nb[0] == sizeof(float) && src_pgb->nb[0] == sizeof(float));

        rep.pk        = use_dir_pend ? pro->pend_k : (const float *) src_pk->data;
        rep.pv        = use_dir_pend ? pro->pend_v : (const float *) src_pv->data;
        rep.pgb       = use_dir_pend ? pro->pend_gb : (const float *) src_pgb->data;
        rep.n_rep     = (const int32_t *) src_nr->data;
        rep.has_ext   = has_ext;
        rep.fork_buf  = (has_ext && n_out >= 2 && n_out <= 16)
            ? gdn_get_fork_buf(stream, (size_t) 8 * (size_t) n_seqs * (size_t) H * (size_t) S_k * (size_t) S_v)
            : nullptr;
        rep.sk1       = src_pk->nb[1] / sizeof(float);
        rep.sk2       = src_pk->nb[2] / sizeof(float);
        rep.sk3       = use_dir_pend ? pro->psk3 : (src_pk->nb[3] / sizeof(float));
        rep.sv1       = src_pv->nb[1] / sizeof(float);
        rep.sv2       = src_pv->nb[2] / sizeof(float);
        rep.sv3       = use_dir_pend ? pro->psv3 : (src_pv->nb[3] / sizeof(float));
        rep.sg1       = src_pgb->nb[1] / sizeof(float);
        rep.sg2       = src_pgb->nb[2] / sizeof(float);
        rep.sg3       = use_dir_pend ? pro->psg3 : (src_pgb->nb[3] / sizeof(float));
        rep.n_pend    = ggml_get_op_params_i32(dst, 1);
        rep.keep      = ggml_get_op_params_i32(dst, 2) != 0;
        rep.eps       = use_pro_qk ? pro->eps : 0.0f;
        rep.qk_scale  = use_pro_qk ? pro->qk_scale : 1.0f;
        rep.pend_rows = use_dir_pend ? pro->pend_rows : nullptr;
        for (int i = 0; i < 4; ++i) {
            rep.st[i]  = cache != nullptr ? cache->in_dst[i] : nullptr;
            rep.st2[i] = cache != nullptr ? cache->in_nb2[i] : 0;
            rep.st3[i] = cache != nullptr ? cache->in_nb3[i] : 0;
        }
    }

    if (S_k != S_v || r_upd > 1) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
        if constexpr (is_f32) {
            if (!kda && S_k == 128 && S_v == 64 && r_upd == 3 && g_ggml_sycl_enable_esimd &&
                ((uintptr_t) q_d % 4 == 0) && ((uintptr_t) k_d % 4 == 0) && ((uintptr_t) v_d % 4 == 0) &&
                ((uintptr_t) s_d % 16 == 0) && ((uintptr_t) state_d % 16 == 0)) {
                const float peps   = use_pro_qk ? pro->eps : 0.0f;
                const float pscale = use_pro_qk ? pro->qk_scale : 1.0f;
                if (src_pk != nullptr) {
                    if (use_pro_qk) {
                        if (use_dir_pend) {
                            launch_gated_delta_net_gdp_esimd<true, true, true>(
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                                sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                                neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                        } else {
                            launch_gated_delta_net_gdp_esimd<true, true, false>(
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                                sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                                neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                        }
                    } else {
                        if (use_dir_pend) {
                            launch_gated_delta_net_gdp_esimd<false, true, true>(
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                                sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                                neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                        } else {
                            launch_gated_delta_net_gdp_esimd<false, true, false>(
                                q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                                sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                                neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                        }
                    }
                } else {
                    if (use_pro_qk) {
                        launch_gated_delta_net_gdp_esimd<true, false, false>(
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                            sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                            neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                    } else {
                        launch_gated_delta_net_gdp_esimd<false, false, false>(
                            q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_out, n_seqs,
                            sq1, sq2, sq3, sk1, sk2, sk_tok, sk3, sv1, sv2, sv_tok, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
                            neqk1, rq3, scale, state_slot_stride, K, peps, pscale, rep, stream);
                    }
                }
                return;
            }
        }
#endif
        launch_gated_delta_net_gdp_generic<SYCL_QKV_T>(
            q_s, k_s, v_s, g_d, b_d, s_d, dst_d, state_d, S_k, S_v, H, n_out, r_upd, n_seqs,
            sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sg1, sg2, sg3, sb1, sb2, sb3,
            neqk1, rq3, scale, state_slot_stride, K, src_pk != nullptr, rep, stream);
        return;
    }

#ifdef GGML_SYCL_SUPPORT_XMX
    if constexpr (is_f32) {
        if (pro == nullptr && src_pk == nullptr && !keep_rs && !kda && (S_v == 128 || S_v == 64) && n_tokens > 1) {
            gdn_chunk_args a = { q_d, k_d, v_d, g_d, b_d, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3,
                                 sb1, sb2, sb3, neqk1, rq3, H, n_tokens };
            if (S_v == 128 ? gdn_chunked<128>(ctx, a, n_seqs, s_d, dst_d, state_d, scale) :
                             gdn_chunked<64>(ctx, a, n_seqs, s_d, dst_d, state_d, scale)) {
                return;
            }
        }
    }
#endif

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
#if defined(GGML_SYCL_GDN_HAS_F16_XMX)
    if (!kda && S_v == 128 && g_ggml_sycl_enable_esimd) {
        static const int gdn_chunk_xmx   = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNK_XMX", 1);
        static const int gdn_chunk_min_t = ggml_sycl_get_env("GGML_SYCL_GDN_CHUNK_MIN_T", 32);
        const bool chunk_rep_ok = (src_pk == nullptr) ||
            (!rep.keep && rep.st[0] == nullptr &&
             ((uintptr_t) rep.pk % 16 == 0) && ((uintptr_t) rep.pv % 16 == 0) &&
             (rep.sk1 % 4 == 0) && (rep.sk2 % 4 == 0) && (rep.sk3 % 4 == 0) &&
             (rep.sv1 % 4 == 0) && (rep.sv2 % 4 == 0) && (rep.sv3 % 4 == 0));
        constexpr int64_t align16_elems = 16 / sizeof(ESIMD_QKV_T);
        const bool chunk_aligned_ok =
            ((uintptr_t) q_d % 16 == 0) && ((uintptr_t) k_d % 16 == 0) && ((uintptr_t) v_d % 16 == 0) &&
            ((uintptr_t) s_d % 16 == 0) && ((uintptr_t) state_d % 16 == 0) && ((uintptr_t) dst_d % 16 == 0) &&
            (sq1 % align16_elems == 0) && (sq2 % align16_elems == 0) && (sq3 % align16_elems == 0) &&
            (sk1 % align16_elems == 0) && (sk2 % align16_elems == 0) && (sk3 % align16_elems == 0) &&
            (sv1 % align16_elems == 0) && (sv2 % align16_elems == 0) && (sv3 % align16_elems == 0);
        const int64_t total_h = H * n_seqs;
        const bool chunk_h_ok = (gdn_chunk_xmx >= 2 && total_h <= 32) || (total_h >= 8 && total_h <= 32);
        if (gdn_chunk_xmx && !keep_rs && K == 1 && n_tokens >= gdn_chunk_min_t && chunk_h_ok && chunk_rep_ok &&
            g_ggml_sycl_enable_xmx_esimd && ggml_sycl_xmx_enabled(ctx.device) && chunk_aligned_ok) {
            const bool use_v32 = (gdn_chunk_xmx == 3) || (gdn_chunk_xmx != 2 && total_h > 16);
            const float peps   = use_pro_qk ? pro->eps : 0.0f;
            const float pscale = use_pro_qk ? pro->qk_scale : 1.0f;
            if (use_v32) {
                if constexpr (is_f32) {
                    if (use_pro_qk) {
                        launch_gated_delta_net_chunk_xmx_v32<true, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                neqk1, rq3, scale, peps, pscale, rep, stream);
                        return;
                    }
                }
                launch_gated_delta_net_chunk_xmx_v32<false, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                         sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                         neqk1, rq3, scale, peps, pscale, rep, stream);
            } else {
                if constexpr (is_f32) {
                    if (use_pro_qk) {
                        launch_gated_delta_net_chunk_xmx_v16<true, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                neqk1, rq3, scale, peps, pscale, rep, stream);
                        return;
                    }
                }
                launch_gated_delta_net_chunk_xmx_v16<false, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                         sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                         neqk1, rq3, scale, peps, pscale, rep, stream);
            }
            return;
        }
    }
#endif
    constexpr int64_t align16_elems = 16 / sizeof(ESIMD_QKV_T);
    constexpr int64_t align4_elems  =  4 / sizeof(ESIMD_QKV_T);
    if (src_pk != nullptr && !kda && S_v == 128 && g_ggml_sycl_enable_esimd) {
        static const int gdn_esimd_rep = ggml_sycl_get_env("GGML_SYCL_GDN_ESIMD_REPLAY", 1);
        const bool aligned_ok =
            ((uintptr_t) q_d % 16 == 0) && ((uintptr_t) k_d % 16 == 0) && ((uintptr_t) v_d % 16 == 0) &&
            ((uintptr_t) s_d % 16 == 0) && ((uintptr_t) state_d % 16 == 0) && ((uintptr_t) dst_d % 16 == 0) &&
            ((uintptr_t) rep.pk % 16 == 0) && ((uintptr_t) rep.pv % 16 == 0) &&
            (sq1 % align16_elems == 0) && (sq2 % align16_elems == 0) && (sq3 % align16_elems == 0) &&
            (sk1 % align16_elems == 0) && (sk2 % align16_elems == 0) && (sk3 % align16_elems == 0) &&
            (sv1 % align16_elems == 0) && (sv2 % align16_elems == 0) && (sv3 % align16_elems == 0) &&
            (rep.sk1 % 4 == 0) && (rep.sk2 % 4 == 0) && (rep.sk3 % 4 == 0) &&
            (rep.sv1 % 4 == 0) && (rep.sv2 % 4 == 0) && (rep.sv3 % 4 == 0) &&
            (rep.st[0] == nullptr ||
             (((uintptr_t) rep.st[0] % 16 == 0) && ((uintptr_t) rep.st[1] % 16 == 0) &&
              (rep.st2[0] % 4 == 0) && (rep.st3[0] % 4 == 0) &&
              (rep.st2[1] % 4 == 0) && (rep.st3[1] % 4 == 0)));
        if (gdn_esimd_rep && aligned_ok) {
            if constexpr (is_f32) {
                if (use_pro_qk && use_dir_pend) {
                    launch_gated_delta_net_esimd_c4_replay<true, true, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                    sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                    neqk1, rq3, scale, rep, stream);
                    return;
                }
                if (use_pro_qk) {
                    launch_gated_delta_net_esimd_c4_replay<true, false, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                     sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                     neqk1, rq3, scale, rep, stream);
                    return;
                }
            }
            if (use_dir_pend) {
                launch_gated_delta_net_esimd_c4_replay<false, true, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                 sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                 neqk1, rq3, scale, rep, stream);
            } else {
                launch_gated_delta_net_esimd_c4_replay<false, false, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                                  sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                                  neqk1, rq3, scale, rep, stream);
            }
            return;
        }
    }
    const bool esimd_qkv_aligned =
        ((uintptr_t) q_d % 4 == 0) && ((uintptr_t) k_d % 4 == 0) && ((uintptr_t) v_d % 4 == 0) &&
        (sq1 % align4_elems == 0) && (sq2 % align4_elems == 0) && (sq3 % align4_elems == 0) &&
        (sk1 % align4_elems == 0) && (sk2 % align4_elems == 0) && (sk3 % align4_elems == 0) &&
        (sv1 % align4_elems == 0) && (sv2 % align4_elems == 0) && (sv3 % align4_elems == 0);
    if (src_pk == nullptr && !kda && S_v == 128 && g_ggml_sycl_enable_esimd && esimd_qkv_aligned) {
        static const int gdn_esimd_c4 = ggml_sycl_get_env("GGML_SYCL_GDN_ESIMD_C4", 1);
        if (gdn_esimd_c4 && H * n_seqs > 16) {
            if constexpr (is_f32) {
                if (use_pro_qk) {
                    launch_gated_delta_net_esimd_c4<true, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                       sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                       neqk1, rq3, scale, state_slot_stride, K, pro->eps, pro->qk_scale, stream);
                    return;
                }
            }
            launch_gated_delta_net_esimd_c4<false, ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs,
                                                                sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3,
                                                                neqk1, rq3, scale, state_slot_stride, K, 0.0f, 1.0f, stream);
            return;
        }
        if (H * n_seqs <= 16 && state_slot_stride % 4 == 0 && (uintptr_t) state_d % 16 == 0) {
            launch_gated_delta_net_esimd<ESIMD_QKV_T>(q_d, k_d, v_d, g_d, b_d, s_d, dst_d, state_d, H, n_tokens, n_seqs, sq1, sq2, sq3,
                                                      sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3, scale, state_slot_stride, K, stream);
            return;
        }
    }
#endif

#define GDN_LAUNCH(KDA, KEEP, REPLAY)                                                                  \
    launch_gated_delta_net<KDA, KEEP, REPLAY, SYCL_QKV_T>(q_s, k_s, v_s, g_d, b_d, s_d, dst_d, state_d, S_v, H, n_tokens, \
                                              n_seqs, sq1, sq2, sq3, sk1, sk2, sk3, sv1, sv2, sv3, sb1, sb2, sb3, neqk1, rq3,  \
                                              scale, state_slot_stride, K, rep, stream)

    if (kda) {
        if (keep_rs) {
            GDN_LAUNCH(true, true, false);
        } else if (src_pk != nullptr) {
            GDN_LAUNCH(true, false, true);
        } else {
            GDN_LAUNCH(true, false, false);
        }
    } else {
        if (keep_rs) {
            GDN_LAUNCH(false, true, false);
        } else if (src_pk != nullptr) {
            GDN_LAUNCH(false, false, true);
        } else {
            GDN_LAUNCH(false, false, false);
        }
    }

#undef GDN_LAUNCH
}

static void ggml_sycl_op_gated_delta_net_impl(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              const ggml_sycl_gated_delta_net_fused_cache * cache,
                                              const ggml_sycl_gated_delta_net_prologue * pro = nullptr) {
    switch (dst->src[0]->type) {
        case GGML_TYPE_F32:
            ggml_sycl_op_gated_delta_net_impl_t<float, float>(ctx, dst, cache, pro);
            break;
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            ggml_sycl_op_gated_delta_net_impl_t<uint16_t, sycl::ext::oneapi::bfloat16>(ctx, dst, cache, pro);
            break;
#endif
        default:
            GGML_ABORT("unsupported q/k/v type in ggml_sycl_op_gated_delta_net_impl");
    }
}

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, nullptr);
}

void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/dst->src[6] != nullptr ? 10 : 6);
    ggml_sycl_op_gated_delta_net(ctx, dst);
}

void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/dst->src[6] != nullptr ? 10 : 6);
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, &cache);
}

void ggml_sycl_op_gated_delta_net_prologue(
        ggml_backend_sycl_context & ctx, ggml_tensor * dst,
        const ggml_sycl_gated_delta_net_fused_cache * cache,
        const ggml_sycl_gated_delta_net_prologue & pro) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/dst->src[6] != nullptr ? 10 : 6);
    GGML_ASSERT(!pro.use_qk_norm && !pro.use_direct_pend ? true :
                ggml_sycl_gated_delta_net_esimd_prologue_supported(ctx.device, dst, pro.use_qk_norm, pro.use_direct_pend));
    ggml_sycl_op_gated_delta_net_impl(ctx, dst, cache, &pro);
}
