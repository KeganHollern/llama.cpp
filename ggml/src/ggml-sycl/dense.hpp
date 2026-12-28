#ifndef GGML_SYCL_DENSE_HPP
#define GGML_SYCL_DENSE_HPP

#include "common.hpp"

// Dense weights times the inputs of up to 8 tokens in FP32 arithmetic (dense-kernels.hpp)

bool ggml_sycl_can_mul_mat_dense(const ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

// returns false for a Q8_0 weight that is not in the reordered layout
bool ggml_sycl_mul_mat_dense(ggml_backend_sycl_context & ctx, const ggml_tensor * dst);

// One launch computes several matrices that read the same inputs. graph_optimize moves them behind the first one, this returns the index of the last one, or -1.
int ggml_sycl_gather_mul_mats(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// returns the number of nodes, 0 if node i is not the first of several matrices
int ggml_sycl_try_fuse_mul_mats(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_DENSE_HPP
