#pragma once

#include "common.hpp"

void ggml_sycl_ssm_conv(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_ssm_conv_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * add, ggml_tensor * silu_dst);

#define GGML_SYCL_CONV_WINDOW_MAX_SLOTS 16

// Match the recurrent window, rollback cache copies (CPY or SET_ROWS), convolution and epilogue.
struct ggml_sycl_conv_window_match {
    const ggml_tensor * concat     = nullptr;
    ggml_tensor *       conv       = nullptr;
    ggml_tensor *       add        = nullptr;  // channel bias when apply_silu is true
    ggml_tensor *       out        = nullptr;  // final output node written by the fused kernel
    int                 conv_idx   = -1;
    int                 last_idx   = -1;  // the last node the kernel writes
    int                 n_slots    = 0;
    const ggml_tensor * cont[GGML_SYCL_CONV_WINDOW_MAX_SLOTS] = {};
    const ggml_tensor * cpy[GGML_SYCL_CONV_WINDOW_MAX_SLOTS]  = {};
    // build_conv_state_store() rollback path (cparams.n_rs_seq > 0)
    const ggml_tensor * arange     = nullptr;
    const ggml_tensor * scale_rev  = nullptr;
    const ggml_tensor * cast_rev   = nullptr;
    const ggml_tensor * set_rows   = nullptr;
    const ggml_tensor * dyn_taps    = nullptr; // Inkling dynamic 4-lag taps [4*n_heads, n_tokens]
    int                 dyn_n_heads = 0;
    const ggml_tensor * post_add    = nullptr; // optional trailing residual ADD(post_add, out)
    bool                apply_silu  = false;
    bool                residual_x  = false;
    const ggml_tensor * state_get_rows = nullptr; // optional build_rs GET_ROWS(cache, rs_s_copy)
    int64_t             state_chan_off = 0;       // float offset inside cache row
    bool                in_place       = false;
    float               out_scale      = 1.0f;
};

// Purely structural, so graph_optimize and the compute loop see the same answer.
bool ggml_sycl_match_conv_window(const ggml_cgraph * cgraph, int node_idx, ggml_sycl_conv_window_match & m);
void ggml_sycl_ssm_conv_window(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_window_match & m,
                               bool use_direct_cache_state = false);

// Match build_conv_state_replay() + SSM_CONV [+ ADD] [+ SILU]:
//   [optional build_rs GET_ROWS(cache, s_copy)] -> GET_ROWS(hist, win_cols) ->
//   CONCAT(win, x, dim=1) -> CPY(tail, hist_dst) & CONT(TRANSPOSE(cols)) -> SSM_CONV [+ ADD] [+ SILU]
struct ggml_sycl_conv_replay_match {
    const ggml_tensor * hist_get_rows = nullptr; // optional build_rs GET_ROWS(cache, s_copy) (elided when n_seqs==1)
    int64_t             hist_blk_off  = 0;       // float offset inside cache row
    const ggml_tensor * win_get_rows  = nullptr; // GET_ROWS(hist, win_cols)
    const ggml_tensor * concat        = nullptr; // CONCAT(win, x, dim=1)
    const ggml_tensor * cpy           = nullptr; // CPY(tail, hist_dst)
    const ggml_tensor * cont          = nullptr; // CONT(TRANSPOSE(cols))
    ggml_tensor *       conv          = nullptr; // SSM_CONV
    ggml_tensor *       add           = nullptr; // optional channel bias ADD
    ggml_tensor *       out           = nullptr; // final output (conv or silu)
    int                 hist_idx      = -1;
    int                 win_idx       = -1;
    int                 concat_idx    = -1;
    int                 conv_idx      = -1;
    int                 last_idx      = -1;
    int64_t             tail_col0     = 0;
    int64_t             n_dst         = 0;
    bool                apply_silu    = false;
};

bool ggml_sycl_match_conv_replay(const ggml_cgraph * cgraph, int concat_idx, ggml_sycl_conv_replay_match & m);
void ggml_sycl_ssm_conv_replay(ggml_backend_sycl_context & ctx, const ggml_sycl_conv_replay_match & m,
                               bool use_direct_cache_state = false);

