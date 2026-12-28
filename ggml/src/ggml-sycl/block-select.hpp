#ifndef GGML_SYCL_BLOCK_SELECT_HPP
#define GGML_SYCL_BLOCK_SELECT_HPP

#include "common.hpp"

// The cells that the sparse attention of up to 8 tokens reads, in two launches (block-select-kernels.hpp): LIGHTNING_INDEXER with a range of visible blocks, TOP_K, and the two "ggml_internal_top_k_rows" that list the cells of the best blocks and their mask

// the number of nodes from node i on that the launches compute, 0 if they cannot
int ggml_sycl_match_block_select(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);
int ggml_sycl_try_fuse_block_select(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_BLOCK_SELECT_HPP
