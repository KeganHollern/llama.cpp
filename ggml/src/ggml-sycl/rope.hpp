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

#ifndef GGML_SYCL_ROPE_HPP
#define GGML_SYCL_ROPE_HPP

#include "common.hpp"

void ggml_sycl_rope(ggml_backend_sycl_context & ctx, ggml_tensor *dst);

void ggml_sycl_rope_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_rope_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

void ggml_sycl_op_rms_norm_mul_rope_fused(ggml_backend_sycl_context & ctx,
                                          ggml_tensor * rms_norm, ggml_tensor * mul,
                                          ggml_tensor * rope, ggml_tensor * set_rows = nullptr);

void ggml_sycl_op_qsa_kpool_fuse(ggml_backend_sycl_context & ctx,
                                 const ggml_tensor * rows_src, int kpool, float scale,
                                 const ggml_tensor * rms_norm, const ggml_tensor * mul_w,
                                 ggml_tensor * rope, ggml_tensor * set_rows);

void ggml_sycl_op_qkv_prep_fused(ggml_backend_sycl_context & ctx,
                                 ggml_tensor * q_rms, ggml_tensor * q_mul, ggml_tensor * q_rope,
                                 ggml_tensor * k_rms, ggml_tensor * k_mul, ggml_tensor * k_rope,
                                 ggml_tensor * k_set, ggml_tensor * v_set);

#endif // GGML_SYCL_ROPE_HPP
