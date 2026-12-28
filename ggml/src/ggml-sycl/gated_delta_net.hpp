#pragma once

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "ggml.h"

// fused-kernel recurrent-state output; strides in elements (per-seq stride is always D, set in-kernel)
struct ggml_sycl_gated_delta_net_fused_cache {
    float * data;        // rollback slot 0
    int64_t slot_stride; // between rollback slots (0 when K==1)

    // replay: the cpys of the k, v, g, beta inputs into the pending rows, null when not fused
    float * in_dst[4] = {};
    int64_t in_nb2[4] = {}; // token stride in elements
    int64_t in_nb3[4] = {}; // seq stride in elements
};

// Optional fused prologue (in-register RMS_NORM + SCALE on raw q and k) and/or direct pending-cache
// replay (bypassing GET_ROWS(cache_spk/spv/spgb, pend_rows) for single-sequence replay).
struct ggml_sycl_gated_delta_net_prologue {
    bool          use_qk_norm = false;
    const float * raw_q       = nullptr;
    const float * raw_k       = nullptr;
    int64_t       sq1 = 0, sq2 = 0, sq3 = 0;
    int64_t       sk1 = 0, sk2 = 0, sk_tok = 0, sk3 = 0;
    float         eps         = 0.0f;
    float         qk_scale    = 1.0f;

    bool          use_raw_v   = false;
    const float * raw_v       = nullptr;
    int64_t       sv1 = 0, sv2 = 0, sv_tok = 0, sv3 = 0;

    bool            use_direct_pend = false;
    const float *   pend_k          = nullptr;
    const float *   pend_v          = nullptr;
    const float *   pend_gb         = nullptr;
    const int32_t * pend_rows       = nullptr;
    int64_t         psk3 = 0, psv3 = 0, psg3 = 0; // row stride between sequence slots in cache (floats)
};

void ggml_sycl_op_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// XMX combination of the chunked prompt kernel on this device (GGML_SYCL_GDN_CHUNKED and F16 operands), -1: fallback.
int ggml_sycl_gdn_xmx_combo(const sycl::device & device);
void ggml_sycl_gated_delta_net(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// same op, but writes the snapshot(s) into the cache instead of dst (see ggml_sycl_try_gdn_cache_fusion)
void ggml_sycl_op_gated_delta_net_fused_cache(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                              ggml_sycl_gated_delta_net_fused_cache cache);

// same op with optional cache fusion and/or q/k rms_norm+scale prologue and/or direct pending cache replay
bool ggml_sycl_gated_delta_net_esimd_prologue_supported(int device, const ggml_tensor * dst,
                                                        bool need_qk_norm, bool need_direct_pend);
void ggml_sycl_op_gated_delta_net_prologue(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                           const ggml_sycl_gated_delta_net_fused_cache * cache,
                                           const ggml_sycl_gated_delta_net_prologue & pro);
