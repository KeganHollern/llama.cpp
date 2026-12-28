#ifndef GGML_SYCL_HEAD_NODES_HPP
#define GGML_SYCL_HEAD_NODES_HPP

// The nodes between a projection and the attention or the cache, for the fusions that run them (heads.cpp, dflash.cpp)

#include "common.hpp"
#include "heads-kernels.hpp"

#include <array>

namespace ggml_sycl_heads {

// in this order, each of them can be missing
enum head_step { STEP_NORM, STEP_GAMMA, STEP_ROPE, STEP_HADAMARD, STEP_STORE, N_STEPS };

int step_of(const ggml_tensor * node);

struct branch_nodes {
    std::array<const ggml_tensor *, N_STEPS> step = {};

    int first_step() const;
    int last_step() const;

    const ggml_tensor * input() const;
    const ggml_tensor * output() const { return step[last_step()]; }

    // Adds a node that reads the output of the branch. Returns false if there is no kernel for this order.
    bool add(const ggml_tensor * node);
};

// The shape of a branch and where its data are, without the rope. Returns false if there is no kernel for it.
// Without a step that looks at a whole head, the rows are cut into heads of max_dims.
bool describe(const branch_nodes & nodes, head_branch & b, int max_dims = 256);

void set_rope(ggml_backend_sycl_context & ctx, const ggml_tensor * rope, head_steps & s);

}  // namespace ggml_sycl_heads

#endif  // GGML_SYCL_HEAD_NODES_HPP
