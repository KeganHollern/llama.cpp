#ifndef GGML_SYCL_HEADS_HPP
#define GGML_SYCL_HEADS_HPP

#include "common.hpp"

// The norms, ropes, Hadamard transforms and stores between the projections of an attention and its kernel, all heads of all of them in one launch (heads-kernels.hpp)

// Both return the number of nodes, 0 if such a run does not start at node i.
int ggml_sycl_match_heads(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_sycl_try_fuse_heads(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_HEADS_HPP
