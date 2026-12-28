#ifndef GGML_SYCL_TILE_WEIGHTS_HPP
#define GGML_SYCL_TILE_WEIGHTS_HPP

// The tensors of a graph as inputs of the launches that read weights in tiles

#include "common.hpp"
#include "moe-tiles-kernels.hpp"

namespace ggml_sycl_tiles {

inline bool is_expert_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || (g_ggml_sycl_moe_tiles_q8 && type == GGML_TYPE_Q8_0);
}

inline bool has_tile_type(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || is_expert_type(type);
}

// f(tag) with the tile type of an expert weight
template <typename F> void with_expert_type(ggml_type type, const F & f) {
    switch (type) {
        case GGML_TYPE_Q4_K:
            return f(tile_of<block_q4_K>{});
        case GGML_TYPE_Q5_K:
            return f(tile_of<block_q5_K>{});
        case GGML_TYPE_Q6_K:
            return f(tile_of<block_q6_K>{});
        case GGML_TYPE_Q8_0:
            return f(tile_of<block_q8_0>{});
        default:
            GGML_ABORT("%s has no tiles", ggml_type_name(type));
    }
}

// the same for all weights
template <typename F> void with_tile_type(ggml_type type, const F & f) {
    type == GGML_TYPE_Q8_0 ? f(tile_of<block_q8_0>{}) : with_expert_type(type, f);
}

inline expert_tiles tiles_of(const ggml_tensor * w) {
    return { static_cast<const uint8_t *>(w->data), w->nb[2], ROWS * w->nb[1], (int) (w->ne[1] / ROWS), (int) (w->ne[0] / QK_K) };
}

}  // namespace ggml_sycl_tiles

#endif  // GGML_SYCL_TILE_WEIGHTS_HPP
