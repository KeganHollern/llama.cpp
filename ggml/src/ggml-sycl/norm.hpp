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

#ifndef GGML_SYCL_NORM_HPP
#define GGML_SYCL_NORM_HPP

#include "common.hpp"

void ggml_sycl_op_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_rms_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

bool ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context& ctx, ggml_tensor* dst, ggml_tensor* mul,
                                 const ggml_sycl_q8_1_emit_spec * q8_spec = nullptr);

void ggml_sycl_op_rms_norm_mul_silu_fused(ggml_backend_sycl_context & ctx, ggml_tensor * rms_node,
                                          ggml_tensor * mul_w, ggml_tensor * silu_node, ggml_tensor * mul_out);

void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context& ctx, ggml_tensor* dst, ggml_tensor* scale_tensor);

void ggml_sycl_op_rms_norm_scale_pair_fused(ggml_backend_sycl_context & ctx, ggml_tensor * rms0, ggml_tensor * scale0, ggml_tensor * rms1, ggml_tensor * scale1);

void ggml_sycl_op_rms_norm_scale_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * scale_tensor, ggml_tensor * mul_tensor);

void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context& ctx, ggml_tensor* dst, ggml_tensor* mul_tensor, ggml_tensor* add_tensor, ggml_tensor* out_scale_mul = nullptr);

void ggml_sycl_op_rms_norm_triple_fused(ggml_backend_sycl_context & ctx,
                                        ggml_tensor * rms1, ggml_tensor * mul1,
                                        ggml_tensor * mul2,
                                        ggml_tensor * scale3, ggml_tensor * mul3);

bool ggml_sycl_op_add_rms_norm_fused(ggml_backend_sycl_context & ctx,
                                     ggml_tensor *               add,
                                     ggml_tensor *               rms,
                                     ggml_tensor *               mul,
                                     const ggml_sycl_q8_1_emit_spec * q8_spec = nullptr,
                                     bool *                      q8_emitted = nullptr);

void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_group_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_l2_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst);

void ggml_sycl_op_l2_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * l2_node, ggml_tensor * scale_node);

void ggml_sycl_op_l2_norm_scale_set_rows_fused(ggml_backend_sycl_context & ctx, ggml_tensor * l2_node,
                                               ggml_tensor * scale_node, ggml_tensor * set_rows);

void ggml_sycl_op_rms_norm_set_rows_fused(ggml_backend_sycl_context & ctx, ggml_tensor * rms_node,
                                          ggml_tensor * set_rows);

void ggml_sycl_op_mul_l2_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * mul_node,
                                          ggml_tensor * l2_node, ggml_tensor * scale_node,
                                          ggml_tensor * post_mul_node = nullptr);

#define GGML_SYCL_L2_BATCH_MAX 8
void ggml_sycl_l2_norm_batch(ggml_backend_sycl_context & ctx, ggml_tensor ** nodes, int count);

#endif // GGML_SYCL_NORM_HPP
