#ifndef GGML_SYCL_LIGHTNING_INDEXER_HPP
#define GGML_SYCL_LIGHTNING_INDEXER_HPP

#include "common.hpp"

void ggml_sycl_op_lightning_indexer(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                    bool use_const_w = false, float const_w = 0.0f,
                                    const ggml_tensor * k_override = nullptr,
                                    const ggml_tensor * k_rows = nullptr);

#endif // GGML_SYCL_LIGHTNING_INDEXER_HPP
