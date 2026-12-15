#ifndef GGML_SYCL_SET_ROWS_HPP
#define GGML_SYCL_SET_ROWS_HPP

#include "common.hpp"

void ggml_sycl_op_set_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_op_set_rows_zero_pad(ggml_backend_sycl_context & ctx,
                                    const ggml_tensor * src_lo, const ggml_tensor * row_idxs,
                                    ggml_tensor * dst, int64_t pad_ne0, float pad_val);

#endif // GGML_SYCL_SET_ROWS_HPP
