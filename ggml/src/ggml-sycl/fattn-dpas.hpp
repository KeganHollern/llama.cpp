#ifndef GGML_SYCL_FATTN_DPAS_HPP
#define GGML_SYCL_FATTN_DPAS_HPP

#include "common.hpp"
#include <cstdint>

struct ggml_sycl_fa_dpas_sparse_args {
    const int32_t *     kv_rows       = nullptr;
    const int32_t *     kv_cnt        = nullptr;
    const uint8_t *     kv_qmask      = nullptr;
    const ggml_tensor * mask_override = nullptr;
    int                 kv_stride     = 0;
    int                 ne11_cap      = 0;
    int                 force_nq      = 0;
    bool                kv_per_chunk  = false;
    bool                mask_indirect = false;
    bool                force_nq1     = false;
    bool                ignore_mask   = false;
};

// q4_0 / q8_0 / f16 K/V flash attention for decode and small batches on Xe2 XMX (DPAS)
bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst);
void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
bool ggml_sycl_flash_attn_ext_dpas_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                          const ggml_sycl_fa_dpas_sparse_args & sp);

#endif // GGML_SYCL_FATTN_DPAS_HPP
