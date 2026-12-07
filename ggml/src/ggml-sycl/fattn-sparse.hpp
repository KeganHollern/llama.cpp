#ifndef GGML_SYCL_FATTN_SPARSE_HPP
#define GGML_SYCL_FATTN_SPARSE_HPP

#include "common.hpp"

// Zero-copy indirect DPAS or gather-copy sparse FlashAttention when n_kv_max is set.
// Returns false if the caller should use the dense path.
bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Direct QSA bypass for TOP_K_MASK(const 0.0f) -> [optional RESHAPE] -> FLASH_ATTN_EXT.
// Builds per-query disjoint KV row lists in one lightweight kernel and dispatches DPAS
// directly with ignore_mask=true, force_nq1=true, kv_per_chunk=true.
bool ggml_sycl_flash_attn_ext_qsa_direct_supported(int device, const ggml_tensor * fa, const ggml_tensor * tkm);
bool ggml_sycl_flash_attn_ext_qsa_direct(ggml_backend_sycl_context & ctx, ggml_tensor * fa, const ggml_tensor * tkm);

#endif // GGML_SYCL_FATTN_SPARSE_HPP
