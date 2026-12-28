#ifndef GGML_SYCL_FUSION_HPP
#define GGML_SYCL_FUSION_HPP

#include <initializer_list>
#include <vector>

#include "common.hpp"

// Backend-side fusability test. `ops` names a candidate op sequence starting at cgraph node
// `node_idx`, and `unary_ops` the GGML_UNARY_OP each GGML_OP_UNARY in `ops` must carry, in
// order; the result is true only if ggml considers that subgraph fusable *and* the SYCL
// kernel which would service it accepts the tensors involved (types, shapes, contiguity).
//
// Lives in its own translation unit because it grows a branch per supported op sequence.
bool ggml_sycl_can_fuse(const ggml_cgraph * cgraph, int node_idx, std::initializer_list<enum ggml_op> ops,
                        std::initializer_list<enum ggml_unary_op> unary_ops);

bool ggml_sycl_spans_disjoint(const ggml_tensor * a, const ggml_tensor * b);
bool ggml_sycl_same_or_disjoint(const ggml_tensor * a, const ggml_tensor * b);
bool ggml_sycl_has_scale(const ggml_tensor * mul_mat);

template <typename T> T * ggml_sycl_data_of(const ggml_tensor * t) {
    return static_cast<T *>(t->data);
}

const ggml_tensor * ggml_sycl_view_root(const ggml_tensor * t);
bool ggml_sycl_is_idle(const ggml_tensor * node);

struct ggml_backend_graph_optimize_params;

const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_op op);
const ggml_tensor * ggml_sycl_source(const ggml_tensor * node, int i, ggml_unary_op op);
bool ggml_sycl_is_whole(const ggml_tensor * t, const ggml_tensor * of);

int ggml_sycl_gather_run(ggml_cgraph * cgraph, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, ggml_backend_graph_optimize_params * params);
int ggml_sycl_match_run(const ggml_cgraph * cgraph, int i, const std::vector<const ggml_tensor *> & nodes, const std::vector<const ggml_tensor *> & outputs, const ggml_tensor * updated = nullptr, const std::vector<const ggml_tensor *> & scratch = {});

struct ggml_sycl_kpool_nodes {
    const ggml_tensor * raw;
    const ggml_tensor * members;
    const ggml_tensor * scale;
    const ggml_tensor * norm;
    const ggml_tensor * gamma;
    const ggml_tensor * rope;
    const ggml_tensor * store;
};

int ggml_sycl_match_kpool_rope_set_rows(const ggml_cgraph * cgraph, int i, ggml_sycl_kpool_nodes & nodes);
void ggml_sycl_opt_for_reorder_dmmv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                    const ggml_tensor * src1, ggml_tensor * dst);

#endif  // GGML_SYCL_FUSION_HPP
