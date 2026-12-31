#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-dpas.hpp"

// GGML_SYCL_SUPPORT_XMX=OFF builds skip the DPAS below, as do spir64_gen builds for sub-group 8
// targets (Xe-HPG) or mixed target lists, which cannot compile it
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_DPAS_BUILD 0
#else
#define GGML_SYCL_FA_DPAS_BUILD 1
#endif

#if GGML_SYCL_FA_DPAS_BUILD
static constexpr int   FA_DPAS_WG    = 256;      // work-group size
static constexpr int   FA_DPAS_NSG   = 16;       // sub-groups of 16 lanes
static constexpr int   FA_DPAS_MAX_Q = 31;       // larger batches go to the prefill kernels
static constexpr int   FA_DPAS_MAX_G = 32;       // query heads per KV head
static constexpr float FA_DPAS_MINF  = -1.0e30f; // finite start value of the running max

static bool fattn_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

// head sizes with a compiled kernel (multiples of the 32-dim q4_0 / q8_0 block)
static bool fattn_dpas_head_ok(int64_t d) {
    return d == 64 || d == 96 || d == 128 || d == 256 || d == 512;
}

static bool fattn_dpas_f16_decode_ok(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * kv_rows) {
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (K->ne[0] != 128 || Q->ne[1] != 1 || n_kv % 16 != 0 || V->ne[1] != K->ne[1]) {
        return false;
    }
    const int64_t G      = Q->ne[2] / K->ne[2];
    const int64_t heads  = Q->ne[2] * Q->ne[3];
    const int64_t min_kv = G % 4 != 0 || heads >= 128 ? 1024 : G % 16 == 0 ? 262144 / heads : 16384;
    return G >= 4 && n_kv >= min_kv && K->ne[2] * Q->ne[3] * ((G + 15) / 16) >= 2;
}
#endif // GGML_SYCL_FA_DPAS_BUILD

bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_BUILD
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    const bool has_bias     = ggml_flash_attn_ext_has_bias(dst);
    const bool bias_indexed = ggml_flash_attn_ext_bias_is_indexed(dst);
    if (!g_ggml_sycl_fa_dpas || (has_bias && !bias_indexed) || !fattn_dpas_support_arch(ggml_sycl_info().devices[device].hw_info.arch)) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    if (kv_rows && bias_indexed) {
        return false;
    }
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    static const int fa_dpas_f16 = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16", 1);
    const bool is_f16_kv = (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16);
    if (is_f16_kv) {
        if (!fa_dpas_f16) {
            return false;
        }
        if (K->nb[0] != sizeof(sycl::half) || V->nb[0] != sizeof(sycl::half) ||
            (uintptr_t) K->data % 4 != 0 || (uintptr_t) V->data % 4 != 0 ||
            K->nb[1] % 4 != 0 || K->nb[2] % 4 != 0 || K->nb[3] % 4 != 0 ||
            V->nb[1] % 4 != 0 || V->nb[2] % 4 != 0 || V->nb[3] % 4 != 0) {
            return false;
        }
        if (bias_indexed) {
            const ggml_tensor * bias      = dst->src[6];
            const ggml_tensor * bias_idxs = dst->src[7];
            if (!bias || !bias_idxs || Q->ne[3] != 1 ||
                bias->type != GGML_TYPE_F32 || bias_idxs->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(bias) || !ggml_is_contiguous(bias_idxs)) {
                return false;
            }
        }
    } else {
        if (bias_indexed) {
            return false;
        }
        const bool kv_q_ok = (K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q8_0) &&
                             (V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q8_0) &&
                             (V->type == K->type || (K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q4_0));
        if (!kv_q_ok) {
            return false;
        }
    }

    if (Q->type != GGML_TYPE_F32 || (sinks && sinks->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!fattn_dpas_head_ok(K->ne[0]) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return false;
    }
    static const int fa_dpas_f16_bias_pp = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16_BIAS_PP", 1);
    static const int fa_dpas_q_pp        = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_Q_PP", 1);
    const bool allow_large_q = (is_f16_kv && bias_indexed && fa_dpas_f16_bias_pp != 0) ||
                               (!is_f16_kv && fa_dpas_q_pp != 0);
    if (Q->ne[1] < 1 || (!allow_large_q && Q->ne[1] > FA_DPAS_MAX_Q) || K->ne[1] < 1 || n_kv < 1) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > FA_DPAS_MAX_G) {
        return false;
    }
    if (is_f16_kv && !bias_indexed) {
        // Below 6 query rows (ne01 * G < 6), the 8-row XMX DPAS tile is under-filled and fattn-vec/tile is faster.
        const int64_t gqa = Q->ne[2] / K->ne[2];
        if (Q->ne[1] * gqa < 6) {
            return false;
        }
    }
    if (kv_rows) {
        if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[1] != Q->ne[3] || K->ne[3] != 1 || V->ne[3] != 1) {
            return false;
        }
    } else if (Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3]) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(sycl::half) ||
                 mask->ne[0] < n_kv || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    if (sinks && (sinks->nb[0] != sizeof(float) || sinks->ne[0] < Q->ne[2])) {
        return false;
    }
    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    // q4_0 / q8_0 rows are read as dwords from the dword at or before the row start: rows must start on 2-byte bounds
    // (head sizes with an odd block count, e.g. 96, put every other head 2 bytes into a dword)
    // so a row's first/last dword may hold 2 bytes outside it; aligned dwords never cross the 128-byte buffer alignment
    for (const ggml_tensor * t : { K, V }) {
        const uintptr_t addr = t->data ? (uintptr_t) t->data : (uintptr_t) t->view_offs;
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % 2 != 0 || t->nb[2] % 2 != 0 || t->nb[3] % 2 != 0 ||
            addr % 2 != 0) {
            return false;
        }
    }
    return true;
#endif
}

#if GGML_SYCL_FA_DPAS_BUILD

typedef short fa_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   fa_dpas_int4   __attribute__((ext_vector_type(4)));
typedef int   fa_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float fa_dpas_float8 __attribute__((ext_vector_type(8)));

// Xe2 DPAS (SIMD16, systolic depth 8, repeat count 8) as inline vISA: joint_matrix has no s4 type.
// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s4, 16 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s4(const fa_dpas_short8 & a, const fa_dpas_int4 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=64 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s4.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s8, 32 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s8(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s8.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// acc += a x b. a: 8 rows x 16 f16, one per lane per row. b: 16 x 16 f16 as pairs, 8 dwords per lane, one column per lane.
static inline void fa_dpas_f16(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_float8 & acc) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 DB.0 DA(0,0)\n"
            "}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(acc);
#endif
}

// Block b of a row = f16 scale + NQ dwords of quants (q4_0: 18 bytes, NQ 4; q8_0: 34 bytes, NQ 8), at byte (2 + 4 NQ) b.
// w = the NQ + 1 dwords from that byte / 4. An odd block starts 2 bytes into w[0].
template <int NQ> static inline void fa_dpas_split_block(const uint32_t * w, bool odd, uint32_t & sc, uint32_t * q) {
    if (!odd) {
        sc = w[0] & 0xFFFFu;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = (w[i] >> 16) | (w[i + 1] << 16);
        }
    } else {
        sc = w[0] >> 16;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = w[i + 1];
        }
    }
}

struct fa_dpas_params {
    const char *   Q;
    const char *   K;
    const char *   V;
    const char *   mask;
    float *        dst;
    float *        parts;  // per-split partial results, nsplit > 1 only
    sycl::float2 * meta;   // per-split (max, sum), nsplit > 1 only
    float           scale;
    const float *   sinks;         // per query head softmax sink logit, or null
    const int32_t * kv_rows;       // per-slice or per-q-chunk K/V row list, or null
    const int32_t * kv_cnt;        // optional per-q-chunk active row count, or null
    const uint8_t * kv_qmask;      // optional per-q-chunk query bitmask (bit q = row active for query q in chunk)
    int             kv_stride;     // stride in int32 elements between row lists
    bool            kv_per_chunk;  // true: index kv_rows/kv_cnt by seq * nqc + chunk_idx
    bool            mask_indirect; // true: mask is in original K->ne[1] coords, read mrow[..., jr]
    int             G;             // query heads per KV head
    int            nq;     // query tokens per work-group
    int            nqc;    // token chunks
    int            ne01;
    int            ne02;
    int            ne11;
    int            ne33;
    int            nsplit;
    int            chunk;  // keys per split
    int64_t        nb01, nb02, nb03;
    int64_t        nb11, nb12, nb13;
    int64_t        nb21, nb22, nb23;
    int64_t        nb31, nb33;
    fattn_bias_indexed bias;
    bool               mask_skip;
};

// One work-group = one KV head x nq query tokens x one slice of the keys: S = Q K^T by s8 x s4 / s8 x s8 DPAS on the
// raw K blocks, online softmax, O^T += V^T P^T by f16 DPAS. ST: stage K/V tiles in SLM (1: 16-byte, 2: dword loads).
// LG: 256-register file (no spills at 32 rows, same occupancy). KQ8/VQ8: K/V are q8_0, else q4_0.
template <int D, int NR16, int KG, int TC, int ST, bool LG, bool KQ8, bool PIPE = false, bool VQ8 = KQ8>
static void fattn_dpas_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX  = 16 * NR16;
    constexpr int RTMAX = RMAX / 8;                         // 8-row tiles in Q.K
    constexpr int TK    = 16 * KG;                          // keys per tile
    static_assert(QK4_0 == QK8_0, "q4_0 and q8_0 blocks hold the same number of dims");
    constexpr int BB_K   = KQ8 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0); // bytes per K block
    constexpr int BB_V   = VQ8 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0); // bytes per V block
    constexpr int NQ_K   = (BB_K - 2) / 4;                  // quant dwords per K block
    constexpr int NQ_V   = (BB_V - 2) / 4;                  // quant dwords per V block
    constexpr int NB     = D / QK4_0;                       // blocks per row
    constexpr int DPS    = D <= 128 ? 8 : D <= 256 ? 16 : 32; // head dims per sub-group in P.V, inside one 32-dim block
    constexpr int NPV    = D / DPS;                         // sub-groups doing P.V, the rest only reach its barrier
    constexpr bool ALLPV = NPV == FA_DPAS_NSG;              // every sub-group does P.V: no runtime check in the loops
    constexpr int XT     = DPS / 8;                         // 8-dim tiles per sub-group in P.V
    constexpr int PS     = TK + 16;                         // f16 row stride of P
    constexpr int RW_K   = NB * BB_K / 4;                   // dwords per K row
    constexpr int RW_V   = NB * BB_V / 4;                   // dwords per V row
    constexpr bool ODD_K = (NB * BB_K) % 4 != 0;            // odd K block count
    constexpr bool ODD_V = (NB * BB_V) % 4 != 0;            // odd V block count
    constexpr int RW_MAX = RW_K > RW_V ? RW_K : RW_V;
    constexpr int SW     = RW_MAX + 1;                      // odd SLM row stride: no bank conflicts for lane = key
    static_assert(D % QK4_0 == 0 && D % DPS == 0 && NPV <= FA_DPAS_NSG && QK4_0 % DPS == 0, "unsupported head size");
    static_assert(ST != 1 || (RW_K % 4 == 0 && RW_V % 4 == 0), "16-byte staging needs rows of 16-byte multiples");
    static_assert(ST != 3 || (RW_K % 2 == 0 && RW_V % 2 == 0), "8-byte staging needs rows of 8-byte multiples");
    static_assert(!PIPE || (ST == 3 && KQ8 == VQ8), "PIPE register prefetch is specialized for ST == 3 with matching K/V quant");
    constexpr int PIPE_RV  = (ST == 3) ? (RW_K / 2) : 1;
    constexpr int PIPE_NV  = TK * PIPE_RV;
    constexpr int PPER     = PIPE ? ((PIPE_NV + FA_DPAS_WG - 1) / FA_DPAS_WG) : 1;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ8(sycl::range<1>(RTMAX * NB * 16), cgh); // Q s8 [tile][block][lane]
        sycl::local_accessor<fa_dpas_float8, 1> sDQ(sycl::range<1>(RTMAX * NB), cgh);      // Q scales [tile][block]
        sycl::local_accessor<float, 1>          sS(sycl::range<1>(RMAX * TK), cgh);        // S [row][key]
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);   // P f16 [row][key]
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(ST ? TK * SW : 1), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid   = it.get_local_id(2);
                const int split = it.get_group(2);
                const int kvh   = it.get_group(1);
                const int seq   = it.get_group(0) / p.nqc;
                const int c0    = (it.get_group(0) % p.nqc) * p.nq;
                const int G     = p.G;
                const int R     = p.nq * G;
                const int RT    = (R + 7) / 8;
                auto      sg    = it.get_sub_group();
                const int w     = tid / 16;
                const int lane  = tid % 16;
                short *   sQs   = (short *) &sQ8[0];
                short *   sPs   = (short *) &sP[0];

                // Q -> s8, one scale per row and block. Lane l holds the 2 dims of K column elements 2 l, 2 l + 1:
                // q4_0 packs dims l and l + 16 into byte l, q8_0 stores dims in order
                for (int e = tid; e < RT * 8 * NB; e += FA_DPAS_WG) {
                    const int  r    = e / NB;
                    const int  b    = e % NB;
                    const int  c    = c0 + r / G;
                    const bool real = r < R && c < p.ne01;
                    const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                        (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * QK4_0;
                    float x[QK4_0];
                    float amax = 0.0f;
#pragma unroll
                    for (int i = 0; i < QK4_0; ++i) {
                        x[i] = real ? qr[i] * p.scale : 0.0f;
                        amax = sycl::fmax(amax, sycl::fabs(x[i]));
                    }
                    const float dq = amax / 127.0f;
                    const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
                    const int   t  = r / 8;
                    const int   m  = r % 8;
                    ((float *) &sDQ[0])[(t * NB + b) * 8 + m] = dq;
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const int lo = (int) sycl::rint(x[KQ8 ? 2 * l : l] * iq);
                        const int hi = (int) sycl::rint(x[KQ8 ? 2 * l + 1 : l + 16] * iq);
                        sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) ((lo & 0xFF) | ((hi & 0xFF) << 8));
                    }
                }
                // rows without a query keep P = 0
                for (int e = tid; e < RMAX * PS; e += FA_DPAS_WG) {
                    sPs[e] = 0;
                }
                if (tid < RMAX) {
                    // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
                    const bool sink = p.sinks && split == 0 && tid < R;
                    sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                    sL[tid] = sink ? 1.0f : 0.0f;
                    sA[tid] = 1.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);

                const int chunk_idx     = it.get_group(0) % p.nqc;
                const int list_idx      = p.kv_per_chunk ? (seq * p.nqc + chunk_idx) : seq;
                const int32_t * rows    = p.kv_rows ? p.kv_rows + (int64_t) list_idx * p.kv_stride : nullptr;
                const uint8_t * qmask   = p.kv_qmask ? p.kv_qmask + (int64_t) list_idx * p.kv_stride : nullptr;
                const int actual_n_kv   = p.kv_cnt ? sycl::min(p.kv_cnt[list_idx], p.ne11) : p.ne11;
                const int ntiles_dyn    = (actual_n_kv + TK - 1) / TK;
                const int chunk_dyn     = p.kv_cnt ? (ntiles_dyn > 0 ? ((ntiles_dyn + p.nsplit - 1) / p.nsplit) * TK : TK) : p.chunk;
                const int    k_begin    = split * chunk_dyn;
                const int    k_end      = sycl::min(k_begin + chunk_dyn, actual_n_kv);
                const char * Kh         = p.K + seq * p.nb13 + kvh * p.nb12;
                const char * Vh         = p.V + seq * p.nb23 + kvh * p.nb22;
                const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

                // O^T: lane = query row, element m = head dim
                fa_dpas_float8 o[NR16][XT];
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        o[t][x] = 0.0f;
                    }
                }
                // the dims of this sub-group lie in one V block
                const int vb  = (DPS * w) / QK4_0;
                const int vd0 = (DPS * w) % QK4_0;

                auto kv_row = [&](int j) -> int {
                    if (j >= k_end) {
                        return rows ? 0 : k_begin;
                    }
                    if (!rows) {
                        return j;
                    }
                    const int r = rows[j];
                    return r >= 0 ? r : 0;
                };

                // keys past k_end repeat key k_begin (or row 0 for kv_rows), their scores are -inf
                auto stage = [&](auto is_v_tag, const char * base, int64_t nb, int t0) {
                    constexpr int RW_T = decltype(is_v_tag)::value ? RW_V : RW_K;
                    if constexpr (ST == 2) {
                        for (int e = tid; e < TK * RW_T; e += FA_DPAS_WG) {
                            const int key = e / RW_T;
                            const int q   = e - key * RW_T;
                            const int j   = kv_row(t0 + key);
                            sKV[key * SW + q] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                        return;
                    }
                    if constexpr (ST == 3) {
                        constexpr int RV  = ST == 3 ? RW_T / 2 : 1;
                        constexpr int NV  = TK * RV;
                        constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                        sycl::uint2 v[PER];
#pragma unroll
                        for (int i = 0; i < PER; ++i) {
                            const int e = tid + i * FA_DPAS_WG;
                            if (e < NV) {
                                const int key = e / RV;
                                const int q   = e - key * RV;
                                const int j   = kv_row(t0 + key);
                                v[i] = ((const sycl::uint2 *) (base + (int64_t) j * nb))[q];
                            }
                        }
#pragma unroll
                        for (int i = 0; i < PER; ++i) {
                            const int e = tid + i * FA_DPAS_WG;
                            if (e < NV) {
                                const int key = e / RV;
                                const int q   = e - key * RV;
                                const int o   = key * SW + 2 * q;
                                sKV[o + 0] = v[i][0];
                                sKV[o + 1] = v[i][1];
                            }
                        }
                        return;
                    }
                    constexpr int RV  = ST == 1 ? RW_T / 4 : 1;
                    constexpr int NV  = TK * RV;
                    constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v[PER];
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int j   = kv_row(t0 + key);
                            v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                        }
                    }
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int o   = key * SW + 4 * q;
                            sKV[o + 0] = v[i][0];
                            sKV[o + 1] = v[i][1];
                            sKV[o + 2] = v[i][2];
                            sKV[o + 3] = v[i][3];
                        }
                    }
                };

                // the NQ + 1 dwords of block b: of tile key kk in SLM, or of a row that starts 2 ph bytes into dword row[0]
                auto load_block = [&](auto is_v_tag, const uint32_t * row, int ph, int kk, int b, uint32_t * wv) {
                    constexpr int BB_T = decltype(is_v_tag)::value ? BB_V : BB_K;
                    constexpr int NQ_T = decltype(is_v_tag)::value ? NQ_V : NQ_K;
                    const int wd = (2 * ph + BB_T * b) / 4;
                    if constexpr (ST) {
                        GGML_UNUSED(row);
#pragma unroll
                        for (int i = 0; i < NQ_T + 1; ++i) {
                            wv[i] = sKV[kk * SW + wd + i];
                        }
                    } else {
                        GGML_UNUSED(kk);
#pragma unroll
                        for (int i = 0; i < NQ_T + 1; ++i) {
                            wv[i] = row[wd + i];
                        }
                    }
                };

                // start loading the rows of keys t0 .. t0 + TK - 1 into L1 while the current phase computes
                auto prefetch_rows = [&](auto is_v_tag, const char * base, int64_t nb, int t0) {
                    constexpr int RW_T = decltype(is_v_tag)::value ? RW_V : RW_K;
                    constexpr int NL = RW_T * 4 / 64 + 1; // cache lines per row
                    for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                        const int j = t0 + e / NL;
                        if (j < k_end) {
                            const int jr = rows ? rows[j] : j;
                            if (jr >= 0) {
                                char * pa = const_cast<char *>(base) + (int64_t) jr * nb + (e % NL) * 64;
                                sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                            }
                        }
                    }
                };

                sycl::uint2 pr[PPER];
                auto stage_load = [&](const char * base, int64_t nb, int t0) {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PIPE_NV) {
                            const int key = e / PIPE_RV;
                            const int q   = e - key * PIPE_RV;
                            const int j   = kv_row(t0 + key);
                            pr[i] = ((const sycl::uint2 *) (base + (int64_t) j * nb))[q];
                        }
                    }
                };
                auto stage_commit = [&]() {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PIPE_NV) {
                            const int key = e / PIPE_RV;
                            const int q   = e - key * PIPE_RV;
                            const int o   = key * SW + 2 * q;
                            sKV[o + 0] = pr[i][0];
                            sKV[o + 1] = pr[i][1];
                        }
                    }
                };

                int staged_t0 = -1;
                for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                    // Fast kv_rows empty-tile skip (e.g. #33007 padded QSA row lists) before scanning nc x nk mask.
                    if (rows && p.mask_skip && !p.kv_cnt) {
                        const int nk = sycl::min(t0 + TK, k_end) - t0;
                        const bool has_row = (tid < nk) && (rows[t0 + tid] >= 0);
                        if (!sycl::any_of_group(it.get_group(), has_row)) {
                            continue;
                        }
                    }
                    // Exact mask-driven tile skip (causal upper-triangle, SWA out-of-window, and padded KV slots).
                    if (mrow && p.mask_skip && !p.kv_cnt && !p.mask_indirect) {
                        const int c_end = sycl::min(c0 + p.nq, p.ne01);
                        const int nc    = c_end - c0;
                        const int nk    = sycl::min(t0 + TK, k_end) - t0;
                        bool active = false;
                        for (int e = tid; e < nc * nk; e += FA_DPAS_WG) {
                            const int c = c0 + e / nk;
                            const int j = t0 + e % nk;
                            if (sycl::isfinite(static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]))) {
                                active = true;
                                break;
                            }
                        }
                        if (!sycl::any_of_group(it.get_group(), active)) {
                            continue;
                        }
                    }
                    if constexpr (PIPE) {
                        if (staged_t0 != t0) {
                            stage(std::false_type{}, Kh, p.nb11, t0);
                            it.barrier(sycl::access::fence_space::local_space);
                        }
                        stage_load(Vh, p.nb21, t0);
                    } else if constexpr (ST) {
                        stage(std::false_type{}, Kh, p.nb11, t0);
                        it.barrier(sycl::access::fence_space::local_space);
                        prefetch_rows(std::true_type{}, Vh, p.nb21, t0);
                    } else {
                        prefetch_rows(std::true_type{}, Vh, p.nb21, t0);
                    }

                    // S = Q K^T, job = (key group, TC row tiles)
                    const int nch = (RT + TC - 1) / TC;
                    for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                        const int  kg = job % KG;
                        const int  ch = job / KG;
                        const int  j  = t0 + kg * 16 + lane;
                        const int     jr = rows ? (j < k_end ? rows[j] : -1) : (j < k_end ? j : -1);
                        const bool    jv = jr >= 0;
                        const uint32_t qm = (qmask && jv) ? (uint32_t) qmask[j] : 0xFFFFFFFFu;
                        const char *     kb = Kh + (int64_t) (jv ? jr : (rows ? 0 : k_begin)) * p.nb11;
                        const int        kp = (ST || !ODD_K) ? 0 : (int) (((uintptr_t) kb >> 1) & 1); // row starts 2 bytes into a dword
                        const uint32_t * kr = (const uint32_t *) (kb - 2 * kp);
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            uint32_t wv[NQ_K + 1];
                            uint32_t sc;
                            uint32_t q[NQ_K];
                            load_block(std::false_type{}, kr, kp, kg * 16 + lane, b, wv);
                            fa_dpas_split_block<NQ_K>(wv, (b + kp) % 2 != 0, sc, q);
                            const float dk = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_int8 ia;
                                    if constexpr (KQ8) {
                                        const fa_dpas_int8 bv = { (int) q[0], (int) q[1], (int) q[2], (int) q[3],
                                                                  (int) q[4], (int) q[5], (int) q[6], (int) q[7] };
                                        fa_dpas_s8_s8(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    } else {
                                        // u4 (n + 8) -> s4 n
                                        const fa_dpas_int4 bv = { (int) (q[0] ^ 0x88888888u), (int) (q[1] ^ 0x88888888u),
                                                                  (int) (q[2] ^ 0x88888888u), (int) (q[3] ^ 0x88888888u) };
                                        fa_dpas_s8_s4(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    }
                                    const fa_dpas_float8 ds = sDQ[t * NB + b] * dk;
                                    s[tt] += __builtin_convertvector(ia, fa_dpas_float8) * ds;
                                }
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + r / G;
                                    if (r < R) {
                                        const bool  ok = jv && c < p.ne01 && (!qmask || (((qm >> (r / G)) & 1u) != 0u));
                                        const int   mj = p.mask_indirect ? jr : j;
                                        const float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + mj]) : 0.0f;
                                        sS[r * TK + kg * 16 + lane] = ok ? s[tt][m] + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if constexpr (PIPE) {
                        stage_commit(); // commits prefetched V tile; softmax does not use sKV
                    } else if constexpr (ST) {
                        stage(std::true_type{}, Vh, p.nb21, t0); // the softmax does not use sKV
                    }

                    // online softmax per row -> P
                    for (int r = w; r < R; r += FA_DPAS_NSG) {
                        float sv[KG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            sv[i] = sS[r * TK + i * 16 + lane];
                            mt    = sycl::fmax(mt, sv[i]);
                        }
                        mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = sM[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        const bool  valid = sycl::isfinite(m_new);
                        float       lt    = 0.0f;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            const float pv = valid ? sycl::native::exp(sv[i] - m_new) : 0.0f;
                            sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                            lt += pv;
                        }
                        lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                        if (lane == 0) {
                            const float a = (!valid || !sycl::isfinite(m_old)) ? 0.0f : (mt <= m_old ? 1.0f : sycl::native::exp(m_old - m_new));
                            sA[r] = a;
                            sL[r] = (a == 1.0f ? sL[r] : sL[r] * a) + lt;
                            sM[r] = m_new;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    if constexpr (PIPE) {
                        if (t0 + TK < k_end) {
                            stage_load(Kh, p.nb11, t0 + TK);
                        }
                    } else {
                        prefetch_rows(std::false_type{}, Kh, p.nb11, t0 + TK);
                    }

                    // O^T = diag(alpha) O^T + V^T P^T. Skip rescale when all rows in tile kept m_old (a == 1.0f, exact 0-ULP).
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const float a = sA[t * 16 + lane];
                        if (sycl::any_of_group(sg, a != 1.0f)) {
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                o[t][x] *= a;
                            }
                        }
                    }
#pragma unroll 1
                    for (int kg = 0; kg < ((ALLPV || w < NPV) ? KG : 0); ++kg) {
                        const int  j  = t0 + kg * 16 + lane;
                        const int  jr = rows ? (j < k_end ? rows[j] : -1) : (j < k_end ? j : -1);
                        const bool jv = jr >= 0;
                        const char *     vbp = Vh + (int64_t) (jv ? jr : (rows ? 0 : k_begin)) * p.nb21;
                        const int        vp  = (ST || !ODD_V) ? 0 : (int) (((uintptr_t) vbp >> 1) & 1);
                        const uint32_t * vr  = (const uint32_t *) (vbp - 2 * vp);
                        uint32_t wv[NQ_V + 1];
                        uint32_t sc;
                        uint32_t q[NQ_V];
                        load_block(std::true_type{}, vr, vp, kg * 16 + lane, vb, wv);
                        fa_dpas_split_block<NQ_V>(wv, (vb + vp) % 2 != 0, sc, q);
                        const float dv = jv ? static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc)) : 0.0f;
                        fa_dpas_short8 va[XT];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = vd0 + x * 8 + m;
                                int       v;
                                if constexpr (VQ8) {
                                    v = (int8_t) ((q[d / 4] >> (8 * (d % 4))) & 0xFF);
                                } else {
                                    const int byte = d % 16;
                                    v = (int) ((q[byte / 4] >> (8 * (byte % 4) + 4 * (d / 16))) & 0xF) - 8;
                                }
                                va[x][m] = (short) sycl::bit_cast<uint16_t>(sycl::half((float) v * dv));
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                fa_dpas_f16(va[x], pb, o[t][x]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if constexpr (PIPE) {
                        if (t0 + TK < k_end) {
                            stage_commit();
                            it.barrier(sycl::access::fence_space::local_space);
                            staged_t0 = t0 + TK;
                        }
                    }
                }

#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const int r = t * 16 + lane;
                    const int c = c0 + r / G;
                    if ((ALLPV || w < NPV) && r < R && c < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                        const float   l   = sL[r];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = w * DPS + x * 8 + m;
                                if (p.nsplit == 1) {
                                    p.dst[jdu * D + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                } else {
                                    p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                                }
                            }
                        }
                    }
                }
                if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                    p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
                }
            };
        if constexpr (LG) {
            cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern);
        } else {
            cgh.parallel_for(ndr, kern);
        }
    });
}

template <int D, int NR16, int KG, int TC, int ST, bool KQ8, bool PIPE = false, bool VQ8 = KQ8>
static void fattn_dpas_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                            const ggml_sycl_fa_dpas_sparse_args * sp = nullptr) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = (sp && sp->ignore_mask) ? nullptr : ((sp && sp->mask_override) ? sp->mask_override : dst->src[3]);
    const ggml_tensor * kv_rows = sp ? nullptr : dst->src[5];

    const int ne01 = Q->ne[1];
    const int ne11 = sp ? sp->ne11_cap : (kv_rows ? kv_rows->ne[0] : K->ne[1]);
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q             = (const char *) Q->data;
    p.K             = (const char *) K->data;
    p.V             = (const char *) V->data;
    p.mask          = mask ? (const char *) mask->data : nullptr;
    p.sinks         = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows       = sp ? sp->kv_rows : (kv_rows ? (const int32_t *) kv_rows->data : nullptr);
    p.kv_cnt        = sp ? sp->kv_cnt : nullptr;
    p.kv_qmask      = sp ? sp->kv_qmask : nullptr;
    p.kv_stride     = sp ? sp->kv_stride : (kv_rows ? (int) kv_rows->ne[0] : 0);
    p.kv_per_chunk  = sp ? sp->kv_per_chunk : false;
    p.mask_indirect = sp ? sp->mask_indirect : false;
    p.dst           = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G    = Q->ne[2] / K->ne[2];
    p.nq   = (sp && sp->force_nq > 0) ? sp->force_nq : ((sp && sp->force_nq1) ? 1 : std::max(1, std::min(ne01, 16 * NR16 / p.G)));
    p.nqc  = (ne01 + p.nq - 1) / p.nq;
    p.ne01 = ne01;
    p.ne02 = Q->ne[2];
    p.ne11 = ne11;
    p.ne33 = mask ? mask->ne[3] : 1;
    p.nb01 = Q->nb[1];
    p.nb02 = Q->nb[2];
    p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1];
    p.nb12 = K->nb[2];
    p.nb13 = (K->ne[3] > 1) ? K->nb[3] : 0;
    p.nb21 = V->nb[1];
    p.nb22 = V->nb[2];
    p.nb23 = (V->ne[3] > 1) ? V->nb[3] : 0;
    p.nb31 = mask ? mask->nb[1] : 0;
    p.nb33 = mask ? mask->nb[3] : 0;
    static const int fa_mask_skip = ggml_sycl_get_env("GGML_SYCL_FA_MASK_SKIP", 1);
    p.mask_skip = (fa_mask_skip != 0);

    // split the keys so that all work-groups run in one wave, bounded by actual SLM occupancy per Xe2 core
    constexpr int RMAX       = 16 * NR16;
    constexpr int NB         = D / QK4_0;
    constexpr int BB         = (KQ8 || VQ8) ? sizeof(block_q8_0) : sizeof(block_q4_0);
    constexpr int RW         = (NB * BB + 3) / 4;
    constexpr int SW         = RW + 1;
    constexpr int PS         = TK + 16;
    constexpr int slm_bytes  = RMAX * D + RMAX * NB * 4 + RMAX * TK * 4 + RMAX * PS * 2 + (ST ? TK * SW * 4 : 4) + RMAX * 12;
    constexpr int max_wg_slm = (128 * 1024) / slm_bytes;
    constexpr int base_wg    = NR16 == 1 ? 4 : 2;
    constexpr int wg_per_xe  = max_wg_slm < 1 ? 1 : (max_wg_slm < base_wg ? max_wg_slm : base_wg);

    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    const int wave     = xe_cores * wg_per_xe;
    const int ntiles   = (ne11 + TK - 1) / TK;
    const int base     = std::max(1, nkvh * ne03 * p.nqc);
    int nsplit         = ntiles <= 2 ? 1 : std::max(1, std::min({ wave / base, ntiles, 256 }));
    p.chunk            = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit             = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit           = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nelements(dst));
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<int32_t> kv_len(ctx.pool());
    if (kv_rows && ne01 > 1 && !p.kv_cnt) {
        kv_len.alloc(ne03);
        const int32_t * rows = p.kv_rows;
        int32_t *       len  = kv_len.get();
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ne03 * 256), sycl::range<1>(256)),
                             [=](sycl::nd_item<1> it) {
                                 const int64_t   s = it.get_group(0);
                                 const int32_t * r = rows + s * ne11;
                                 int             n = 0;
                                 for (int e = it.get_local_id(0); e < ne11; e += 256) {
                                     n = r[e] >= 0 ? e + 1 : n;
                                 }
                                 n = sycl::reduce_over_group(it.get_group(), n, sycl::maximum<int>());
                                 if (it.get_local_id(0) == 0) {
                                     len[s] = n;
                                 }
                             });
        p.kv_cnt = kv_len.get();
    }
    // the large register file pays off for 32-row launches from about 4K keys, and for PIPE register prefetching
    if (PIPE || (NR16 == 2 && (ne11 >= 4096 || ne01 >= 32))) {
        fattn_dpas_kernel<D, NR16, KG, TC, ST, true, KQ8, PIPE, VQ8>(p, nkvh, ne03, stream);
    } else {
        fattn_dpas_kernel<D, NR16, KG, TC, ST, false, KQ8, false, VQ8>(p, nkvh, ne03, stream);
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

template <bool KQ8, bool VQ8 = KQ8> static void fattn_dpas_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                                   const ggml_sycl_fa_dpas_sparse_args * sp = nullptr) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int D    = K->ne[0];
    const int G    = Q->ne[2] / K->ne[2];
    const int ne01 = Q->ne[1];

    bool aligned16 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned16 = aligned16 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0 &&
                    (uintptr_t) t->data % 16 == 0;
    }

    const int  nrows  = ne01 * G;
    const int  sp_nq  = (sp && sp->force_nq > 0) ? sp->force_nq : ((sp && sp->force_nq1) ? 1 : 0);
    const bool rows16 = (sp_nq > 0) ? (sp_nq * G <= 16) : (nrows <= 16);

    // Single query-chunk launches (nrows <= 32) at D=256 stream K/V once from DRAM:
    // 16-byte coalesced SLM staging (ST=1) keeps all 16 sub-groups busy (KG=8 for NR16=1, KG=4 TC=1 for NR16=2).
    // Single/small query-chunk launches (decode & speculative verify, nrows <= 128) at D=256 use 16-byte coalesced SLM staging (ST=1).
    if (D == 256 && aligned16 && (nrows <= 128 || sp_nq > 0)) {
        if (rows16) {
            fattn_dpas_case<256, 1, 8, 1, 1, KQ8, false, VQ8>(ctx, dst, sp);
        } else {
            fattn_dpas_case<256, 2, 4, 1, 1, KQ8, false, VQ8>(ctx, dst, sp);
        }
        return;
    }
    // 256-key tiles for one row tile; 128 at head size 512 so S and the Q copy stay in SLM for the planned waves
#define FATTN_DPAS_D(D_, KG16_)                                                                        \
    case D_:                                                                                           \
        if (rows16) {                                                                                  \
            fattn_dpas_case<D_, 1, KG16_, 1, 0, KQ8, false, VQ8>(ctx, dst, sp);                        \
        } else {                                                                                       \
            fattn_dpas_case<D_, 2, 8, 2, 0, KQ8, false, VQ8>(ctx, dst, sp);                            \
        }                                                                                              \
        break;
    // q8_0 at head size 128: its 136-byte rows gather poorly per lane, stage them in SLM by coalesced loads
    bool aligned8 = true;
    bool aligned4 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned8 = aligned8 && t->nb[1] % 8 == 0 && t->nb[2] % 8 == 0 && t->nb[3] % 8 == 0 && (uintptr_t) t->data % 8 == 0;
        aligned4 = aligned4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0 && (uintptr_t) t->data % 4 == 0;
    }
    static const int fa_pipe = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_PIPE", 1);
    if constexpr (KQ8) {
        if (D == 128 && aligned8) {
            if constexpr (VQ8) {
                if (fa_pipe) {
                    if (rows16) {
                        fattn_dpas_case<128, 1, 8, 1, 3, KQ8, true, VQ8>(ctx, dst, sp);
                    } else {
                        fattn_dpas_case<128, 2, 4, 1, 3, KQ8, true, VQ8>(ctx, dst, sp);
                    }
                    return;
                }
            }
            if (rows16) {
                fattn_dpas_case<128, 1, 8, 1, 3, KQ8, false, VQ8>(ctx, dst, sp);
            } else {
                fattn_dpas_case<128, 2, 4, 1, 3, KQ8, false, VQ8>(ctx, dst, sp);
            }
            return;
        }
        if (D == 128 && aligned4) {
            if (rows16) {
                fattn_dpas_case<128, 1, 16, 1, 2, KQ8, false, VQ8>(ctx, dst, sp);
            } else {
                fattn_dpas_case<128, 2, 8, 2, 2, KQ8, false, VQ8>(ctx, dst, sp);
            }
            return;
        }
    }
    switch (D) {
        FATTN_DPAS_D( 64, 16)
        FATTN_DPAS_D( 96, 16)
        FATTN_DPAS_D(128, 16)
        FATTN_DPAS_D(256, 16)
        FATTN_DPAS_D(512, 8)
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
#undef FATTN_DPAS_D
}

// Native F16 KV cache Xe2 DPAS FlashAttention kernel (optional indexed_bias).
// Uses fa_dpas_f16 (dpas.hf.hf.8.8) for both S = Q K^T and O^T += V^T P^T with zero dequantization.
template <int D, int NR16, int KG, int TC, int ST, bool LG, bool BIAS>
static void fattn_dpas_f16_kernel(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX  = 16 * NR16;
    constexpr int RTMAX = RMAX / 8;
    constexpr int TK    = 16 * KG;
    constexpr int NB16  = D / 16;                           // 16-dim DPAS k-blocks per row
    constexpr int DPS   = D <= 128 ? 8 : D <= 256 ? 16 : 32;
    constexpr int NPV   = D / DPS;
    constexpr bool ALLPV = NPV == FA_DPAS_NSG;
    constexpr int XT    = DPS / 8;                          // 8-dim tiles per sub-group in P.V
    constexpr int PS    = TK + 16;
    constexpr int RW    = D / 2;                            // uint32_t dwords per F16 row
    constexpr int SW    = RW + 1;                           // odd SLM stride: bank-conflict-free for lane = key
    static_assert(D % 16 == 0 && D % DPS == 0 && NPV <= FA_DPAS_NSG, "unsupported F16 head size");
    static_assert(ST != 1 || RW % 4 == 0, "16-byte staging needs rows of 16-byte multiples");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ16(sycl::range<1>(RTMAX * NB16 * 16), cgh); // Q f16 [tile][b16][lane]
        sycl::local_accessor<float, 1>          sS(sycl::range<1>(RMAX * TK), cgh);
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(ST ? TK * SW : 1), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        auto kern = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid   = it.get_local_id(2);
                const int split = it.get_group(2);
                const int kvh   = it.get_group(1);
                const int seq   = it.get_group(0) / p.nqc;
                const int c0    = (it.get_group(0) % p.nqc) * p.nq;
                const int G     = p.G;
                const int R     = p.nq * G;
                const int RT    = (R + 7) / 8;
                auto      sg    = it.get_sub_group();
                const int w     = tid / 16;
                const int lane  = tid % 16;
                short *   sQs   = (short *) &sQ16[0];
                short *   sPs   = (short *) &sP[0];

                // Stage Q * scale directly as f16 into sQ16: lane l holds dim b*16+l for 8 rows m=0..7.
                for (int e = tid; e < RT * 8 * NB16; e += FA_DPAS_WG) {
                    const int  r    = e / NB16;
                    const int  b    = e % NB16;
                    const int  c    = c0 + r / G;
                    const bool real = r < R && c < p.ne01;
                    const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                        (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * 16;
                    const int t = r / 8;
                    const int m = r % 8;
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const float qv = real ? qr[l] * p.scale : 0.0f;
                        sQs[((t * NB16 + b) * 16 + l) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(qv));
                    }
                }
                if (tid < RMAX) {
                    const bool has_sink = p.sinks && split == 0 && tid < R && c0 + tid / G < p.ne01;
                    sM[tid] = has_sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                    sL[tid] = has_sink ? 1.0f : 0.0f;
                    sA[tid] = 0.0f;
                }
                it.barrier(sycl::access::fence_space::local_space);

                const int chunk_idx     = it.get_group(0) % p.nqc;
                const int list_idx      = p.kv_per_chunk ? (seq * p.nqc + chunk_idx) : seq;
                const int32_t * rows    = p.kv_rows ? p.kv_rows + (int64_t) list_idx * p.kv_stride : nullptr;
                const uint8_t * qmask   = p.kv_qmask ? p.kv_qmask + (int64_t) list_idx * p.kv_stride : nullptr;
                const int actual_n_kv   = p.kv_cnt ? sycl::min(p.kv_cnt[list_idx], p.ne11) : p.ne11;
                const int ntiles_dyn    = (actual_n_kv + TK - 1) / TK;
                const int chunk_dyn     = p.kv_cnt ? (ntiles_dyn > 0 ? ((ntiles_dyn + p.nsplit - 1) / p.nsplit) * TK : TK) : p.chunk;
                const int k_begin       = split * chunk_dyn;
                const int k_end         = sycl::min(k_begin + chunk_dyn, actual_n_kv);
                if (k_begin >= k_end && !(p.sinks && split == 0)) {
                    if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                        p.meta[jdu * p.nsplit + split] = sycl::float2(-INFINITY, 0.0f);
                    } else if (p.nsplit == 1) {
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const int r = t * 16 + lane;
                            const int c = c0 + r / G;
                            if ((ALLPV || w < NPV) && r < R && c < p.ne01) {
                                const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
#pragma unroll
                                for (int x = 0; x < XT; ++x) {
#pragma unroll
                                    for (int m = 0; m < 8; ++m) {
                                        p.dst[jdu * D + w * DPS + x * 8 + m] = 0.0f;
                                    }
                                }
                            }
                        }
                    }
                    return;
                }

                const char * Kh         = p.K + seq * p.nb13 + kvh * p.nb12;
                const char * Vh         = p.V + seq * p.nb23 + kvh * p.nb22;
                const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;

                fa_dpas_float8 o[NR16][XT];
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
#pragma unroll
                    for (int x = 0; x < XT; ++x) {
                        o[t][x] = 0.0f;
                    }
                }

                auto kv_row = [&](int j) -> int {
                    if (j >= k_end) {
                        return rows ? 0 : k_begin;
                    }
                    if (!rows) {
                        return j;
                    }
                    const int r = rows[j];
                    return r >= 0 ? r : 0;
                };

                auto stage = [&](const char * base, int64_t nb, int t0) {
                    if constexpr (ST == 2) {
                        for (int e = tid; e < TK * RW; e += FA_DPAS_WG) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            const int j   = kv_row(t0 + key);
                            sKV[key * SW + q] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                        return;
                    }
                    constexpr int RV  = ST == 1 ? RW / 4 : 1;
                    constexpr int NV  = TK * RV;
                    constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v[PER];
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int j   = kv_row(t0 + key);
                            v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                        }
                    }
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int o_idx = key * SW + 4 * q;
                            sKV[o_idx + 0] = v[i][0];
                            sKV[o_idx + 1] = v[i][1];
                            sKV[o_idx + 2] = v[i][2];
                            sKV[o_idx + 3] = v[i][3];
                        }
                    }
                };

                auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                    constexpr int NL = RW * 4 / 64;
                    for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                        const int j = t0 + e / NL;
                        if (j < k_end) {
                            const int jr = rows ? rows[j] : j;
                            if (jr >= 0) {
                                char * pa = const_cast<char *>(base) + (int64_t) jr * nb + (e % NL) * 64;
                                sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                            }
                        }
                    }
                };

                for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                    // Exact mask-driven tile skip (causal upper-triangle, SWA out-of-window, and padded KV slots).
                    if (mrow && (p.mask_skip || p.ne01 >= 16) && !p.kv_cnt && !p.mask_indirect) {
                        const int c_end = sycl::min(c0 + p.nq, p.ne01);
                        const int nc    = c_end - c0;
                        const int nk    = sycl::min(t0 + TK, k_end) - t0;
                        bool active = false;
                        for (int e = tid; e < nc * nk; e += FA_DPAS_WG) {
                            const int c = c0 + e / nk;
                            const int j = t0 + e % nk;
                            if (sycl::isfinite(static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]))) {
                                active = true;
                                break;
                            }
                        }
                        if (!sycl::any_of_group(it.get_group(), active)) {
                            continue;
                        }
                    }
                    if constexpr (ST) {
                        stage(Kh, p.nb11, t0);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    prefetch_rows(Vh, p.nb21, t0);

                    // S = Q K^T via native fa_dpas_f16
                    const int nch = (RT + TC - 1) / TC;
                    for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                        const int  kg = job % KG;
                        const int  ch = job / KG;
                        const int     j  = t0 + kg * 16 + lane;
                        const int     jr = rows ? (j < k_end ? rows[j] : -1) : (j < k_end ? j : -1);
                        const bool    jv = jr >= 0;
                        const uint8_t qm = (qmask && jv) ? qmask[j] : 0xffu;
                        const uint32_t * kr = (const uint32_t *) (Kh + (int64_t) (jv ? jr : (rows ? 0 : k_begin)) * p.nb11);
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
#pragma unroll
                        for (int b = 0; b < NB16; ++b) {
                            fa_dpas_int8 bv;
                            if constexpr (ST) {
                                const int base = (kg * 16 + lane) * SW + b * 8;
                                bv = { (int) sKV[base + 0], (int) sKV[base + 1], (int) sKV[base + 2], (int) sKV[base + 3],
                                       (int) sKV[base + 4], (int) sKV[base + 5], (int) sKV[base + 6], (int) sKV[base + 7] };
                            } else {
                                const int base = b * 8;
                                bv = { (int) kr[base + 0], (int) kr[base + 1], (int) kr[base + 2], (int) kr[base + 3],
                                       (int) kr[base + 4], (int) kr[base + 5], (int) kr[base + 6], (int) kr[base + 7] };
                            }
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_f16(sQ16[(t * NB16 + b) * 16 + lane], bv, s[tt]);
                                }
                            }
                        }
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + r / G;
                                    if (r < R) {
                                        const bool ok = jv && c < p.ne01 && (!qmask || (((qm >> (r / G)) & 1u) != 0u));
                                        const int  mj = p.mask_indirect ? jr : j;
                                        float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + mj]) : 0.0f;
                                        if constexpr (BIAS) {
                                            if (ok && sycl::isfinite(mv)) {
                                                const int h   = kvh * G + r % G;
                                                const int bin = p.bias.bias_idxs[(int64_t) c * p.bias.n_keys + j];
                                                if (bin >= 0 && bin < p.bias.n_bins) {
                                                    mv += p.bias.bias[(int64_t) c * p.bias.query_stride + (int64_t) h * p.bias.n_bins + bin];
                                                }
                                            }
                                        }
                                        sS[r * TK + kg * 16 + lane] = ok ? s[tt][m] + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if constexpr (ST) {
                        stage(Vh, p.nb21, t0);
                    }

                    // online softmax per row -> P
                    for (int r = w; r < R; r += FA_DPAS_NSG) {
                        float sv[KG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            sv[i] = sS[r * TK + i * 16 + lane];
                            mt    = sycl::fmax(mt, sv[i]);
                        }
                        mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = sM[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        const bool  valid = sycl::isfinite(m_new);
                        float       lt    = 0.0f;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            const float pv = valid ? sycl::native::exp(sv[i] - m_new) : 0.0f;
                            sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                            lt += pv;
                        }
                        lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                        if (lane == 0) {
                            const float a = (valid && sycl::isfinite(m_old)) ? sycl::native::exp(m_old - m_new) : 0.0f;
                            sA[r] = a;
                            sL[r] = sL[r] * a + lt;
                            sM[r] = m_new;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);

                    prefetch_rows(Kh, p.nb11, t0 + TK);

                    // O^T = diag(alpha) O^T + V^T P^T
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const float a = sA[t * 16 + lane];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
                            o[t][x] *= a;
                        }
                    }
#pragma unroll 1
                    for (int kg = 0; kg < ((ALLPV || w < NPV) ? KG : 0); ++kg) {
                        const int  j  = t0 + kg * 16 + lane;
                        const int  jr = rows ? (j < k_end ? rows[j] : -1) : (j < k_end ? j : -1);
                        const bool jv = jr >= 0;
                        const uint32_t * vr = (const uint32_t *) (Vh + (int64_t) (jv ? jr : (rows ? 0 : k_begin)) * p.nb21);
                        fa_dpas_short8 va[XT];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
                            if (jv) {
                                const int dw = (w * DPS + x * 8) / 2;
                                uint32_t w0, w1, w2, w3;
                                if constexpr (ST) {
                                    const int base = (kg * 16 + lane) * SW + dw;
                                    w0 = sKV[base + 0]; w1 = sKV[base + 1];
                                    w2 = sKV[base + 2]; w3 = sKV[base + 3];
                                } else {
                                    w0 = vr[dw + 0]; w1 = vr[dw + 1];
                                    w2 = vr[dw + 2]; w3 = vr[dw + 3];
                                }
                                va[x] = { (short) (w0 & 0xFFFFu), (short) (w0 >> 16),
                                          (short) (w1 & 0xFFFFu), (short) (w1 >> 16),
                                          (short) (w2 & 0xFFFFu), (short) (w2 >> 16),
                                          (short) (w3 & 0xFFFFu), (short) (w3 >> 16) };
                            } else {
                                va[x] = 0;
                            }
                        }
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                fa_dpas_f16(va[x], pb, o[t][x]);
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }

#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const int r = t * 16 + lane;
                    const int c = c0 + r / G;
                    if ((ALLPV || w < NPV) && r < R && c < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                        const float   l   = sL[r];
#pragma unroll
                        for (int x = 0; x < XT; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = w * DPS + x * 8 + m;
                                if (p.nsplit == 1) {
                                    p.dst[jdu * D + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                } else {
                                    p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                                }
                            }
                        }
                    }
                }
                if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                    p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
                }
            };
        if constexpr (LG) {
            cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern);
        } else {
            cgh.parallel_for(ndr, kern);
        }
    });
}

template <int D, int NR16, int KG, int TC, int ST, bool BIAS>
static void fattn_dpas_f16_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                const ggml_sycl_fa_dpas_sparse_args * sp = nullptr) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = (sp && sp->ignore_mask) ? nullptr : ((sp && sp->mask_override) ? sp->mask_override : dst->src[3]);
    const ggml_tensor * kv_rows = sp ? nullptr : dst->src[5];

    const int ne01 = Q->ne[1];
    const int ne11 = sp ? sp->ne11_cap : (kv_rows ? kv_rows->ne[0] : K->ne[1]);
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q             = (const char *) Q->data;
    p.K             = (const char *) K->data;
    p.V             = (const char *) V->data;
    p.mask          = mask ? (const char *) mask->data : nullptr;
    p.sinks         = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows       = sp ? sp->kv_rows : (kv_rows ? (const int32_t *) kv_rows->data : nullptr);
    p.kv_cnt        = sp ? sp->kv_cnt : nullptr;
    p.kv_qmask      = sp ? sp->kv_qmask : nullptr;
    p.kv_stride     = sp ? sp->kv_stride : (kv_rows ? (int) kv_rows->ne[0] : 0);
    p.kv_per_chunk  = sp ? sp->kv_per_chunk : false;
    p.mask_indirect = sp ? sp->mask_indirect : false;
    p.dst           = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G     = Q->ne[2] / K->ne[2];
    p.nq    = (sp && sp->force_nq > 0) ? sp->force_nq : ((sp && sp->force_nq1) ? 1 : std::max(1, std::min(ne01, 16 * NR16 / p.G)));
    p.nqc   = (ne01 + p.nq - 1) / p.nq;
    p.ne01  = ne01;
    p.ne02  = Q->ne[2];
    p.ne11  = ne11;
    p.ne33  = mask ? mask->ne[3] : 1;
    p.nb01  = Q->nb[1];
    p.nb02  = Q->nb[2];
    p.nb03  = Q->nb[3];
    p.nb11  = K->nb[1];
    p.nb12  = K->nb[2];
    p.nb13  = (K->ne[3] > 1) ? K->nb[3] : 0;
    p.nb21  = V->nb[1];
    p.nb22  = V->nb[2];
    p.nb23  = (V->ne[3] > 1) ? V->nb[3] : 0;
    p.nb31  = mask ? mask->nb[1] : 0;
    p.nb33  = mask ? mask->nb[3] : 0;
    static const int fa_mask_skip = ggml_sycl_get_env("GGML_SYCL_FA_MASK_SKIP", 1);
    p.mask_skip = (fa_mask_skip != 0);
    if constexpr (BIAS) {
        const ggml_tensor * bias      = dst->src[6];
        const ggml_tensor * bias_idxs = dst->src[7];
        p.bias = { (const float *) bias->data, (const int32_t *) bias_idxs->data,
                   bias->ne[0], bias_idxs->ne[0], bias->ne[0] * bias->ne[1] };
    } else {
        p.bias = { nullptr, nullptr, 0, 0, 0 };
    }

    constexpr int RMAX       = 16 * NR16;
    constexpr int PS         = TK + 16;
    constexpr int SW         = D / 2 + 1;
    constexpr int slm_bytes  = RMAX * D * 2 + RMAX * TK * 4 + RMAX * PS * 2 + (ST ? TK * SW * 4 : 4) + RMAX * 12;
    constexpr int max_wg_slm = (128 * 1024) / slm_bytes;
    constexpr int base_wg    = NR16 == 1 ? 4 : 2;
    constexpr int wg_per_xe  = max_wg_slm < 1 ? 1 : (max_wg_slm < base_wg ? max_wg_slm : base_wg);

    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    const int target   = xe_cores * wg_per_xe;
    const int base     = std::max(1, nkvh * ne03 * p.nqc);
    const int tiles    = (ne11 + TK - 1) / TK;
    int nsplit         = tiles <= 2 ? 1 : std::max(1, std::min({ target / base, tiles, 256 }));
    p.chunk            = ((tiles + nsplit - 1) / nsplit) * TK;
    nsplit             = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit           = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        const size_t nq_total = (size_t) ne03 * ne01 * p.ne02;
        parts.alloc(nq_total * nsplit * D);
        meta.alloc(nq_total * nsplit);
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<int32_t> kv_len(ctx.pool());
    if (kv_rows && ne01 > 1 && !p.kv_cnt) {
        kv_len.alloc(ne03);
        const int32_t * rows = p.kv_rows;
        int32_t *       len  = kv_len.get();
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ne03 * 256), sycl::range<1>(256)),
                             [=](sycl::nd_item<1> it) {
                                 const int64_t   s = it.get_group(0);
                                 const int32_t * r = rows + s * ne11;
                                 int             n = 0;
                                 for (int e = it.get_local_id(0); e < ne11; e += 256) {
                                     n = r[e] >= 0 ? e + 1 : n;
                                 }
                                 n = sycl::reduce_over_group(it.get_group(), n, sycl::maximum<int>());
                                 if (it.get_local_id(0) == 0) {
                                     len[s] = n;
                                 }
                             });
        p.kv_cnt = kv_len.get();
    }
    if constexpr (NR16 == 2) {
        if (ne11 >= 4096 || ne01 >= 32) {
            fattn_dpas_f16_kernel<D, NR16, KG, TC, ST, true, BIAS>(p, nkvh, ne03, stream);
        } else {
            fattn_dpas_f16_kernel<D, NR16, KG, TC, ST, false, BIAS>(p, nkvh, ne03, stream);
        }
    } else {
        fattn_dpas_f16_kernel<D, NR16, KG, TC, ST, false, BIAS>(p, nkvh, ne03, stream);
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

template <bool KR>
static void fattn_dpas_f16_decode(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int D    = 128;
    const int     ngrp = (p.G + 15) / 16;

    stream->submit([&](sycl::handler & cgh) {
        const sycl::nd_range<3> ndr({ (size_t) ne03, (size_t) nkvh * ngrp, (size_t) p.nsplit * 16 }, { 1, 1, 16 });
        auto kern_raw = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
            const int  seq   = it.get_group(0);
            const int  bg    = it.get_group(1);
            const int  kvh   = bg / ngrp;
            const int  grp   = bg % ngrp;
            const int  lane  = it.get_local_id(2);
            const int  hq    = grp * 16 + lane;
            const bool live  = hq < p.G;
            const int  head  = kvh * p.G + (live ? hq : 0);
            const int  split = it.get_group(2);
            const int  begin = split * p.chunk;
            const int  end   = sycl::min(begin + p.chunk, p.ne11);
            const int  kr    = p.nb11 / 2;
            const int  vr    = p.nb21 / 2;

            const float *      q    = (const float *) (p.Q + seq * p.nb03 + head * p.nb02);
            const short *      kb   = (const short *) (p.K + seq * p.nb13 + kvh * p.nb12) + (int64_t) begin * kr;
            const short *      vb   = (const short *) (p.V + seq * p.nb23 + kvh * p.nb22) + (int64_t) begin * vr;
            const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;
            [[maybe_unused]] const short *   kh   = (const short *) (p.K + kvh * p.nb12);
            [[maybe_unused]] const short *   vh   = (const short *) (p.V + kvh * p.nb22);
            [[maybe_unused]] const int32_t * rows = KR ? p.kv_rows + (int64_t) seq * p.ne11 : nullptr;

            fa_dpas_int8 query[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sycl::half16 f;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    f[d] = live ? sycl::half(q[(j / 2) * 32 + 2 * d + j % 2]) : sycl::half(0.0f);
                }
                __builtin_memcpy(&query[j], &f, sizeof(f));
            }

            const bool     sink = p.sinks && split == 0;
            float          mx   = sink ? p.sinks[head] : FA_DPAS_MINF;
            float          sum  = sink ? 1.0f : 0.0f;
            fa_dpas_float8 acc[D / 8] = {};

            for (int i = begin; i < end; i += 16, kb += 16 * kr, vb += 16 * vr) {
                const short * kp[16];
                const short * vp;
                [[maybe_unused]] bool jv[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if constexpr (KR) {
                        const int row = rows[i + r];
                        jv[r] = row >= 0;
                        kp[r] = kh + (int64_t) sycl::max(row, 0) * kr;
                    } else {
                        kp[r] = kb + r * kr;
                    }
                }
                if constexpr (KR) {
                    vp = vh + (int64_t) sycl::max(rows[i + lane], 0) * vr;
                } else {
                    vp = vb + lane * vr;
                }

                fa_dpas_float8 s[2] = {};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        fa_dpas_short8 even, odd;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            uint32_t pair;
                            __builtin_memcpy(&pair, kp[t * 8 + r] + j * 16 + 2 * lane, sizeof(pair));
                            even[r] = (short) pair;
                            odd[r]  = (short) (pair >> 16);
                        }
                        fa_dpas_f16(even, query[j], s[t]);
                        fa_dpas_f16(odd, query[j + 1], s[t]);
                    }
                }

                float next = mx;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float x = s[r / 8][r % 8] * p.scale + (mrow ? (float) mrow[i + r] : 0.0f);
                    if constexpr (KR) {
                        x = jv[r] ? x : -INFINITY;
                    }
                    s[r / 8][r % 8] = x;
                    next = sycl::fmax(next, x);
                }
                const float alpha = sycl::native::exp(mx - next);
                mx = next;
                sum *= alpha;
                sycl::half16 probs;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float w = sycl::native::exp(s[r / 8][r % 8] - mx);
                    sum += w;
                    probs[r] = sycl::half(w);
                }

                fa_dpas_int8 b;
                __builtin_memcpy(&b, &probs, sizeof(b));
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    fa_dpas_short8 a;
                    __builtin_memcpy(&a, vp + d * 8, sizeof(a));
                    acc[d] *= alpha;
                    fa_dpas_f16(a, b, acc[d]);
                }
            }

            if (!live) {
                return;
            }
            const int64_t jdu = (int64_t) seq * p.ne02 + head;
            if (p.nsplit == 1) {
                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        p.dst[jdu * D + d * 8 + m] = acc[d][m] * inv;
                    }
                }
            } else {
                p.meta[jdu * p.nsplit + split] = sycl::float2(mx, sum);
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    __builtin_memcpy(p.parts + (jdu * p.nsplit + split) * D + d * 8, &acc[d], sizeof(acc[d]));
                }
            }
        };

        cgh.parallel_for(ndr, sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<256> }, kern_raw);
    });
}

static void fattn_dpas_f16_decode_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    constexpr int D = 128;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const int ne11 = kv_rows ? (int) kv_rows->ne[0] : (int) K->ne[1];
    const int nkvh = (int) K->ne[2];
    const int ne03 = (int) Q->ne[3];

    fa_dpas_params p{};
    p.Q       = (const char *) Q->data;
    p.K       = (const char *) K->data;
    p.V       = (const char *) V->data;
    p.mask    = mask ? (const char *) mask->data : nullptr;
    p.sinks   = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    p.dst     = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G     = (int) (Q->ne[2] / K->ne[2]);
    p.nq    = 1;
    p.nqc   = 1;
    p.ne01  = 1;
    p.ne02  = (int) Q->ne[2];
    p.ne11  = ne11;
    p.ne33  = mask ? (int) mask->ne[3] : 1;
    p.nb01  = Q->nb[1];
    p.nb02  = Q->nb[2];
    p.nb03  = Q->nb[3];
    p.nb11  = K->nb[1];
    p.nb12  = K->nb[2];
    p.nb13  = (K->ne[3] > 1) ? K->nb[3] : 0;
    p.nb21  = V->nb[1];
    p.nb22  = V->nb[2];
    p.nb23  = (V->ne[3] > 1) ? V->nb[3] : 0;
    p.nb31  = mask ? mask->nb[1] : 0;
    p.nb33  = mask ? mask->nb[3] : 0;

    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    const int ngrp     = (p.G + 15) / 16;
    const int base     = std::max(1, nkvh * ngrp * ne03);
    const int target   = xe_cores * 4 * 8;
    const int tiles    = ne11 / 16;
    int nsplit         = tiles <= 2 ? 1 : std::max(1, std::min({ target / base, tiles, 256 }));
    p.chunk            = ((tiles + nsplit - 1) / nsplit) * 16;
    nsplit             = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit           = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        const size_t nq_total = (size_t) ne03 * p.ne02;
        parts.alloc(nq_total * nsplit * D);
        meta.alloc(nq_total * nsplit);
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();
    if (kv_rows) {
        fattn_dpas_f16_decode<true>(p, nkvh, ne03, stream);
    } else {
        fattn_dpas_f16_decode<false>(p, nkvh, ne03, stream);
    }
    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

template <bool BIAS> static void fattn_dpas_f16_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                                            const ggml_sycl_fa_dpas_sparse_args * sp = nullptr) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if constexpr (!BIAS) {
        static const int fa_f16_dec = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16_DEC", 1);
        if (fa_f16_dec && !sp && fattn_dpas_f16_decode_ok(Q, K, V, dst->src[5])) {
            fattn_dpas_f16_decode_case(ctx, dst);
            return;
        }
    }

    const int  D      = K->ne[0];
    const int  G      = Q->ne[2] / K->ne[2];
    const int  ne01   = Q->ne[1];
    const int  nrows  = ne01 * G;
    const int  sp_nq  = (sp && sp->force_nq > 0) ? sp->force_nq : ((sp && sp->force_nq1) ? 1 : 0);
    const bool rows16 = (sp_nq > 0) ? (sp_nq * G <= 16) : (nrows <= 16);

    bool aligned16 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned16 = aligned16 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0 &&
                    (uintptr_t) t->data % 16 == 0;
    }

    // Single query-chunk launches (nrows <= 32) stream K/V once from DRAM: 16-byte coalesced SLM staging (ST=1)
    // reaches ~95-100% of GDDR6 bandwidth. Multi-chunk launches (nrows > 32) reuse K/V in L2 across chunks,
    // where direct global loads (ST=0) with wider KG=8 tiles halve barrier/softmax overhead.
    // Decode and speculative verify (nrows <= 128 for D <= 256; nrows <= 32 for D == 512 where TK=32) use 16-byte coalesced SLM staging (ST=1).
    static const int st1_max_rows_d256 = ggml_sycl_get_env("GGML_SYCL_FA_DPAS_F16_ST1_MAX_ROWS", 256);
    const int st1_max_rows = (D <= 256) ? st1_max_rows_d256 : 32;
    if (aligned16 && (nrows <= st1_max_rows || sp_nq > 0)) {
        switch (D) {
            case 64:
                if (rows16) {
                    fattn_dpas_f16_case<64, 1, 8, 1, 1, BIAS>(ctx, dst, sp);
                } else {
                    fattn_dpas_f16_case<64, 2, 8, 2, 1, BIAS>(ctx, dst, sp);
                }
                return;
            case 96:
                if (rows16) {
                    fattn_dpas_f16_case<96, 1, 8, 1, 1, BIAS>(ctx, dst, sp);
                } else {
                    fattn_dpas_f16_case<96, 2, 4, 1, 1, BIAS>(ctx, dst, sp);
                }
                return;
            case 128:
                if (rows16) {
                    fattn_dpas_f16_case<128, 1, 8, 1, 1, BIAS>(ctx, dst, sp);
                } else {
                    fattn_dpas_f16_case<128, 2, 4, 1, 1, BIAS>(ctx, dst, sp);
                }
                return;
            case 256:
                if (rows16) {
                    fattn_dpas_f16_case<256, 1, 4, 1, 1, BIAS>(ctx, dst, sp);
                } else {
                    fattn_dpas_f16_case<256, 2, 4, 1, 1, BIAS>(ctx, dst, sp);
                }
                return;
            case 512:
                if (rows16) {
                    fattn_dpas_f16_case<512, 1, 2, 1, 1, BIAS>(ctx, dst, sp);
                } else {
                    fattn_dpas_f16_case<512, 2, 2, 1, 1, BIAS>(ctx, dst, sp);
                }
                return;
            default:
                break;
        }
    }

#define FATTN_DPAS_F16_D(D_, KG16_, KG32_)                                                             \
    case D_:                                                                                           \
        if (rows16) {                                                                                  \
            fattn_dpas_f16_case<D_, 1, KG16_, 1, 0, BIAS>(ctx, dst, sp);                               \
        } else {                                                                                       \
            fattn_dpas_f16_case<D_, 2, KG32_, 2, 0, BIAS>(ctx, dst, sp);                               \
        }                                                                                              \
        break;
    switch (D) {
        FATTN_DPAS_F16_D( 64, 16, 8)
        FATTN_DPAS_F16_D( 96, 16, 8)
        FATTN_DPAS_F16_D(128, 16, 8)
        FATTN_DPAS_F16_D(256, 16, 8)
        FATTN_DPAS_F16_D(512,  8, 4)
        default:
            GGML_ABORT("fattn-dpas-f16: unsupported head size %d", D);
    }
#undef FATTN_DPAS_F16_D
}

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_type kt = dst->src[1]->type;
    const ggml_type vt = dst->src[2]->type;
    if (kt == GGML_TYPE_F16) {
        if (ggml_flash_attn_ext_bias_is_indexed(dst)) {
            fattn_dpas_f16_dispatch<true>(ctx, dst);
        } else {
            fattn_dpas_f16_dispatch<false>(ctx, dst);
        }
    } else if (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0) {
        fattn_dpas_dispatch<true, true>(ctx, dst);
    } else if (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q4_0) {
        fattn_dpas_dispatch<true, false>(ctx, dst);
    } else {
        fattn_dpas_dispatch<false, false>(ctx, dst);
    }
}

bool ggml_sycl_flash_attn_ext_dpas_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                          const ggml_sycl_fa_dpas_sparse_args & sp) {
    if (!ggml_sycl_flash_attn_ext_dpas_supported(ctx.device, dst)) {
        return false;
    }
    const ggml_type kt = dst->src[1]->type;
    const ggml_type vt = dst->src[2]->type;
    if (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q8_0) {
        fattn_dpas_dispatch<true, true>(ctx, dst, &sp);
        return true;
    }
    if (kt == GGML_TYPE_Q8_0 && vt == GGML_TYPE_Q4_0) {
        fattn_dpas_dispatch<true, false>(ctx, dst, &sp);
        return true;
    }
    if (kt == GGML_TYPE_Q4_0 && vt == GGML_TYPE_Q4_0) {
        fattn_dpas_dispatch<false, false>(ctx, dst, &sp);
        return true;
    }
    if (kt == GGML_TYPE_F16 && dst->src[2]->type == GGML_TYPE_F16 && !ggml_flash_attn_ext_has_bias(dst)) {
        fattn_dpas_f16_dispatch<false>(ctx, dst, &sp);
        return true;
    }
    return false;
}

#else

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-dpas: not built for this target");
}

bool ggml_sycl_flash_attn_ext_dpas_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                          const ggml_sycl_fa_dpas_sparse_args & sp) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_UNUSED(sp);
    return false;
}

#endif // GGML_SYCL_FA_DPAS_BUILD
