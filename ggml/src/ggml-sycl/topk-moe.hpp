#ifndef GGML_SYCL_TOPK_MOE_HPP
#define GGML_SYCL_TOPK_MOE_HPP

#include "common.hpp"

struct ggml_backend_graph_optimize_params;

// Detect a fusable op subgraph starting at cgraph node `i` and, if found, dispatch the fused
// kernel. Returns the number of *following* nodes consumed (0 = no fusion applies at i).
int ggml_sycl_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int ggml_sycl_fuse_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

void ggml_sycl_topk_moe_add_alloc_deps(ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

#endif  // GGML_SYCL_TOPK_MOE_HPP
