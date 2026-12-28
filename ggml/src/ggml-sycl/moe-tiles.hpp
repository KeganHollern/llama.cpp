#ifndef GGML_SYCL_MOE_TILES_HPP
#define GGML_SYCL_MOE_TILES_HPP

#include "common.hpp"

// MoE blocks with their expert weights in tiles (tiles.hpp). The weights move into tiles, in place, when a graph holds a whole block {up, gate, swiglu, down} for the first time. From then on every MUL_MAT_ID or MUL_MAT with these weights runs here.
// With up to 8 tokens the weighted sum over the experts belongs to the block, too, and so do the router and a shared expert if there are such nodes.

struct ggml_backend_graph_optimize_params;

// If node i is the last one of a block with up to 8 tokens, moves its nodes together and returns the index of the last one. -1 otherwise.
int ggml_sycl_gather_moe_tiles(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i, ggml_backend_graph_optimize_params * params);

// the number of nodes of the block that starts at node i, 0 if there is none
int ggml_sycl_match_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// Moves the weights of the block that starts at node i into tiles, before a graph is recorded
void ggml_sycl_prepare_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// runs the block that starts at node i, returns the number of its nodes
int ggml_sycl_try_fuse_moe_tiles(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int i);

// a MUL_MAT_ID or MUL_MAT alone, its weight must be in tiles
void ggml_sycl_mul_mat_id_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_mul_mat_tiles(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// Moves a weight into tiles. From then on every MUL_MAT_ID or MUL_MAT must know the layout.
bool ggml_sycl_can_be_tiles(const ggml_backend_sycl_context & ctx, const ggml_tensor * weight);
// changes the order of the data only, the weight is not marked
void ggml_sycl_to_tiles(sycl::queue & q, const ggml_tensor * weight);
void ggml_sycl_make_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * weight);

inline bool ggml_sycl_is_in_tiles(const ggml_tensor * weight) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(weight->extra);
    return extra != nullptr && extra->optimized_feature.tiles;
}

#endif  // GGML_SYCL_MOE_TILES_HPP
