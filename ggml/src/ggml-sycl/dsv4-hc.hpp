#ifndef GGML_SYCL_DSV4_HC_HPP
#define GGML_SYCL_DSV4_HC_HPP

#include "common.hpp"
#include "ggml-backend-impl.h"

void ggml_sycl_op_dsv4_hc_pre(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_comb(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_op_dsv4_hc_post(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Fused HC post-gate (+ optional RMS_NORM + MUL) and HC scale (+ optional VIEW) + SiLU.
// Returns the number of extra cgraph nodes consumed (> 0) on match, or 0 if declined.
int ggml_sycl_try_fuse_hc_post(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx,
                               bool allow_q8_emit = false, const void ** out_q8_keep_ptr = nullptr);
int ggml_sycl_try_fuse_hc_scale_silu(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx);
int ggml_sycl_try_fuse_hc_up_pre(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx);

// Register allocator dependencies so intermediate buffers do not alias fused inputs/outputs.
void ggml_sycl_hc_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

#endif // GGML_SYCL_DSV4_HC_HPP
