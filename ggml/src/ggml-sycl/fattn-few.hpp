#ifndef GGML_SYCL_FATTN_FEW_HPP
#define GGML_SYCL_FATTN_FEW_HPP

#include "common.hpp"

// Flash attention of up to 8 tokens on the systolic array, its time depends on the live cells and not on the size of the mask (fattn-few-kernels.hpp)

bool ggml_sycl_flash_attn_ext_few_supported(int device, const ggml_tensor * dst);

void ggml_sycl_flash_attn_ext_few(ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

// The attention together with the Hadamard transform and the output gate behind it. Both return the number of nodes, 0 if they do not follow.
int ggml_sycl_match_flash_attn_ext_few(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_sycl_try_fuse_flash_attn_ext_few(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_FATTN_FEW_HPP
