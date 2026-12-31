#ifndef GGML_SYCL_DFLASH_HPP
#define GGML_SYCL_DFLASH_HPP

#include "common.hpp"

// The internal ops of the DFlash-2 drafters: the convolution over neighbour tokens, and the scores of all pairs of a candidate and the one before it
bool ggml_sycl_internal_dflash2_conv_supported(const ggml_tensor * op);
void ggml_sycl_op_dflash2_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_internal_dflash2_selector_supported(const ggml_tensor * op, int device);
void ggml_sycl_op_dflash2_selector(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// The layers of a DFlash-2 drafter in few launches (dflash-kernels.hpp). Each of these runs of nodes is one fusion:
//
//   attention in   norm, the weights of the two convolutions, first convolution, then q, k and v with the steps of their heads and the stores in the cache
//   attention out  the projection of the heads, second convolution, sum with the input of the layer
//   FFN            everything from the norm to the sum
//   features       the hidden state of the target as input: its projection and norm, then k and v of all layers with their stores
//
// The first three are for a block of up to 8 tokens. The weights move into tiles (moe-tiles.hpp).

// The number of nodes from node i on that are such a run, 0 if none
int ggml_sycl_match_dflash(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// The same, after the launches. With more tokens it only moves the weights into tiles, or a large first batch would give them the reordered layout.
int ggml_sycl_try_fuse_dflash(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// Moves the weights of the run that starts at node i into tiles, before a graph is recorded
void ggml_sycl_prepare_dflash(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_DFLASH_HPP
