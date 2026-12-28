#ifndef GGML_SYCL_DELTA_NET_HPP
#define GGML_SYCL_DELTA_NET_HPP

#include "common.hpp"

// One launch for the core of a linear attention layer (delta-net-kernels.hpp): from the projections of the inputs to the normalized and gated output, with the updates of its caches.

struct ggml_backend_graph_optimize_params;

// Moves the nodes of the core around the delta net at node i into one run. Returns the index of the last one, -1 if the launch does not support them.
int ggml_sycl_gather_delta_net(const ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);

// The number of nodes from node i on that are such a core, 0 if none
int ggml_sycl_match_delta_net(const ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// The same, after the launch
int ggml_sycl_try_fuse_delta_net(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

#endif  // GGML_SYCL_DELTA_NET_HPP
