//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_DMMV_HPP
#define GGML_SYCL_DMMV_HPP

#include "common.hpp"


bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_reorder_esimd(
    const void * vx_base, const float * y_base, const int32_t * ids_dev,
    float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t ids_token_stride,
    size_t dst_row_stride, size_t dst_token_stride,
    size_t src1_row_stride, size_t src1_token_stride,
    dpct::queue_ptr stream, ggml_sycl_scale_args scale = {});

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd(
    const void * vx_base, const float * y_base, const int32_t * ids_dev,
    const float * weights_base, float * dst_base,
    int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t ids_token_stride,
    size_t weights_row_stride, size_t weights_token_stride,
    size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
    dpct::queue_ptr stream, ggml_sycl_scale_args scale = {});

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_hc_scale_silu_reorder_esimd(
    const void * vx, const float * y, float * scale_dst, float * silu_dst,
    int ncols, int nrows, int view_col_off, int view_ne0, float scale, bool write_scale,
    dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_relu_clamp_sqr_reorder_esimd(
    const void * vx, const float * y, float * dst,
    int ncols, int nrows, float act_s0, float act_s1,
    dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_sigmoid_reorder_esimd(
    const void * vx, const float * y, float * dst,
    int ncols, int nrows, dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_add_reorder_esimd(
    const void * vx, const float * y, const float * add_src, float * dst,
    int ncols, int nrows, dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_qkv_concat3_reorder_esimd(
    const void * vx0, const void * vx1, const void * vx2,
    const float * y, float * dst,
    int ncols, int r0, int r1, int r2, dpct::queue_ptr stream);

bool ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_reorder_esimd(
    const void * vx_base, const float * y_base, const int32_t * ids_dev,
    float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t ids_token_stride,
    size_t dst_row_stride, size_t dst_token_stride,
    size_t src1_row_stride, size_t src1_token_stride,
    dpct::queue_ptr stream, ggml_sycl_scale_args scale = {},
    float act_s0 = 0.0f, float act_s1 = 0.0f);

bool ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd(
    const void * vx_base, const float * y_base, const int32_t * ids_dev,
    const float * weights_base, float * dst_base,
    int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t ids_token_stride,
    size_t weights_row_stride, size_t weights_token_stride,
    size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
    dpct::queue_ptr stream, ggml_sycl_scale_args scale = {});

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_glu_reorder_esimd(
    enum ggml_glu_op glu_op, const void * vgate_base, const void * vup_base,
    const float * y_base, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows_weight, int n_ff, bool split_gate_up, bool swapped,
    int n_experts_used, int n_tokens, size_t expert_weight_stride, size_t ids_token_stride,
    size_t dst_row_stride, size_t dst_token_stride,
    size_t src1_row_stride, size_t src1_token_stride, dpct::queue_ptr stream);

void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream);

// Fused dense-FFN mat-vec: writes glu(gate . y, up . y) for same-type reordered
// weights (Q2_K..Q6_K, Q8_0) and a single F32 activation column, using the ESIMD DMMV kernels.
// vx is the up weight, vgate the gate weight. Only defined when GGML_SYCL_DMMV_HAS_ESIMD;
// returns false if the type is unhandled.
bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(
    enum ggml_type src0_type, enum ggml_glu_op glu_op,
    const void * vx, const void * vgate, const float * y,
    float * dst, int ncols, int nrows, dpct::queue_ptr stream);

bool ggml_sycl_mul_mat_bf16_esimd(
    const void *    vx,
    const float *   vy,
    float *         dst,
    int             ncols,
    int             nrows,
    int             ncols_dst,
    int             ldd,
    dpct::queue_ptr stream);

bool ggml_sycl_mul_mat_bf16_glu(
    enum ggml_glu_op glu_op,
    const void *     vgate,
    const void *     vup,
    const float *    vy,
    float *          dst,
    int              ncols,
    int              nrows,
    int              ncols_dst,
    int              ldd,
    int              device,
    dpct::queue_ptr  stream);

void ggml_sycl_op_gated_shexp_add_fused(
    const float *   w,
    const float *   cur,
    const float *   shexp,
    const float *   moe,
    float *         dst,
    int             K,
    int             D,
    int             n_tokens,
    int             device,
    dpct::queue_ptr stream);


void ggml_sycl_op_q8_0_mm_gdn_beta_alpha_fused(
    const void *    w_data,
    bool            reordered,
    const float *   x_data,
    const float *   dt_data,
    const float *   ssm_a_data,
    float *         gate_out,
    float *         beta_out,
    int             K,
    int             H,
    int             T,
    int             alpha_row_off,
    int             beta_row_off,
    int             device,
    dpct::queue_ptr stream);

bool ggml_sycl_mul_mat_f32_small(
    const float *   vx,
    const float *   vy,
    float *         dst,
    int             ncols,
    int             nrows,
    int             ncols_dst,
    int             ldd,
    dpct::queue_ptr stream);

// Routed-expert mat-vec of one token on reordered expert slices (Q3_K), on the ESIMD DMMV kernel: reads the
// f32 activation, so no q8_1 quantize. Only defined when GGML_SYCL_DMMV_HAS_ESIMD; false if the type is unhandled.
bool ggml_sycl_mul_mat_vec_q_id_reorder_esimd(
    enum ggml_type src0_type, const void * vx_base, const float * y, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows, int n_experts_used, size_t expert_weight_stride, size_t dst_row_stride,
    size_t src1_row_stride, dpct::queue_ptr stream);

// ESIMD 512-byte burst P2P AllReduce kernels for dual-GPU TP=2 decode & verify tensors.
bool ggml_sycl_p2p_allreduce_f32_unidir_esimd(
    float * out0, float * out1, size_t nelem, dpct::queue_ptr q0, sycl::event & e_done);

bool ggml_sycl_p2p_allreduce_f32_dualpush_esimd(
    float * out0, float * out1, float * scratch0, float * scratch1, size_t nelem,
    dpct::queue_ptr q0, dpct::queue_ptr q1);

// Fused P2P AllReduce + Post-RMSNorm*W + Residual Add + Pre-RMSNorm*W (Mode 1, 5 ops)
bool ggml_sycl_p2p_allreduce_f32_fused_5op_dualpush_esimd(
    float * out0, float * out1, float * scratch0, float * scratch1,
    const float * post_w0, const float * post_w1,
    const float * res_in0, const float * res_in1,
    float * res_out0, float * res_out1,
    const float * pre_w0, const float * pre_w1,
    float * norm_out0, float * norm_out1,
    size_t ncols, size_t nrows, float post_eps, float pre_eps,
    bool use_dualpush, bool need_q1_barrier, dpct::queue_ptr q0, dpct::queue_ptr q1);

// Fused P2P AllReduce + RMSNorm*W (Mode 2, 2 ops; unidir for small nelem, dualpush for large)
bool ggml_sycl_p2p_allreduce_f32_fused_2op_esimd(
    float * out0, float * out1, float * scratch0, float * scratch1,
    const float * post_w0, const float * post_w1,
    float * norm_out0, float * norm_out1,
    size_t ncols, size_t nrows, float post_eps,
    bool use_dualpush, bool need_q1_barrier, dpct::queue_ptr q0, dpct::queue_ptr q1);

#endif // GGML_SYCL_DMMV_HPP
