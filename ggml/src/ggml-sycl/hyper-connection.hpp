#ifndef GGML_SYCL_HYPER_CONNECTION_HPP
#define GGML_SYCL_HYPER_CONNECTION_HPP

#include "common.hpp"

// Two launches for the hyper-connections between two blocks with up to 8 tokens (hyper-connection-kernels.hpp): from the output of a block to the update of the residual and the input of the next block. Their weights move into tiles (moe-tiles.hpp).

struct ggml_backend_graph_optimize_params;

// Moves the nodes of the connection that ends with node i into one run. Returns the index of the last one, -1 if the launches do not support them.
int ggml_sycl_gather_hyper_connection(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);

// The number of nodes from node i on that are such a connection, 0 if none
int ggml_sycl_match_hyper_connection(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// The same, after the launches. With more tokens it only moves the weights into tiles, or a large first batch would give them the reordered layout.
int ggml_sycl_try_fuse_hyper_connection(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// Moves the weights of the connection that starts at node i into tiles, before a graph is recorded
void ggml_sycl_prepare_hyper_connection(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_HYPER_CONNECTION_HPP
