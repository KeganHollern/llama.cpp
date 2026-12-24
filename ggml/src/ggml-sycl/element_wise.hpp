#ifndef GGML_SYCL_ELEMENTWISE_HPP
#define GGML_SYCL_ELEMENTWISE_HPP

#include "common.hpp"
#include "ggml.h"
#include <limits> // For std::numeric_limits

#define SYCL_GLU_BLOCK_SIZE 256

template <typename T>
T neg_infinity() {
    return -std::numeric_limits<T>::infinity();
}

template<typename T_Dst, typename T_Src = T_Dst>
struct typed_data {
    const T_Src * src;
    T_Dst * dst;
};

template<typename T_Dst, typename T_Src = T_Dst>
typed_data<T_Dst, T_Src> cast_data(ggml_tensor * dst) {
    return {
        /* .src = */ static_cast<const T_Src *>(dst->src[0]->data),
        /* .dst = */ static_cast<T_Dst *>(dst->data)
    };
}

const float GELU_QUICK_COEF = -1.702f;

// Single-element activations, shared with the mat-vec kernels that fuse a GLU epilogue
// (mmvq.cpp), so both apply the same formula.
template <typename T> static __dpct_inline__ T op_tanh(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
#if defined(__INTEL_LLVM_COMPILER) && (__INTEL_LLVM_COMPILER >= 20260000)
        return sycl::ext::oneapi::experimental::tanh(x);
#else
        return static_cast<T>(sycl::tanh(static_cast<float>(x)));
#endif
    } else {
        return sycl::tanh(x);
    }
}

template <typename T> static __dpct_inline__ T op_gelu(T x) {
    const T GELU_COEF_A    = static_cast<T>(0.044715f);
    const T SQRT_2_OVER_PI = static_cast<T>(0.79788456080286535587989211986876f);
    return static_cast<T>(0.5f) * x *
           (static_cast<T>(1.0f) +
            op_tanh(SQRT_2_OVER_PI * x * (static_cast<T>(1.0f) + GELU_COEF_A * x * x)));
}

template <typename T> static __dpct_inline__ T op_exp(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::exp(x);
    } else {
        return sycl::exp(x);
    }
}

template <typename T> static __dpct_inline__ T op_silu(T x) {
    float xf = static_cast<float>(x);
    if (xf >= 0.0f) {
        return static_cast<T>(xf / (1.0f + sycl::exp(-xf)));
    } else {
        // Alternative form of equivalent expression, avoid overflow of exp function for large negative x
        float xe = sycl::exp(xf);
        return static_cast<T>((xf * xe) / (1.0f + xe));
    }
}

void ggml_sycl_sqrt(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_sin(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_cos(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_acc(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_gelu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_silu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_gelu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_swiglu_oai(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_swiglu_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_gelu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_tanh(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_sigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_hardsigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_hardswish(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_exp(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_expm1(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_log(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_softplus(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_neg(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_step(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_leaky_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_sqr(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_xielu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_sgn(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_abs(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_elu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_geglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_reglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_swiglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_geglu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_geglu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_floor(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_ceil(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_round(ggml_backend_sycl_context & ctx, ggml_tensor * dst);
void ggml_sycl_trunc(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

void ggml_sycl_arange(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// fused UNARY(silu|sigmoid|softplus) + MUL; see ggml_sycl_can_fuse() for the accepted shapes
void ggml_sycl_op_unary_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node,
                                  const ggml_sycl_q8_1_emit_spec * q8_spec = nullptr, bool * q8_emitted = nullptr);

// fused f32 ADD + UNARY(silu|sigmoid|softplus) + MUL with the bias and the scale broadcast
// over dim 0; see ggml_sycl_can_fuse() for the accepted shapes
void ggml_sycl_op_add_unary_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * add_node,
                                      ggml_tensor * unary_node, ggml_tensor * mul_node);

// Fused SITU: out = (s1 * tanh(g * s0) * sigmoid(g)) * (s3 * tanh(u * s2))
void ggml_sycl_op_situ_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * g, const ggml_tensor * u,
                             ggml_tensor * dst, float s0, float s1, float s2, float s3);

// Fused scale-tanh-scale: out = s1 * tanh(x * s0)
void ggml_sycl_op_scale_tanh_scale_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * src,
                                         ggml_tensor * dst, float s0, float s1);

void ggml_sycl_op_scale_tanh_scale_relu_sqr_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * src,
                                                  ggml_tensor * dst, float s0, float s1, bool do_sqr);

// Fused UNARY(tanh|sigmoid|silu) + MUL + ADD/SUB:
//   sub_mode == 0: dst = acc + op(x) * scale
//   sub_mode == 1: dst = acc - op(x) * scale
//   sub_mode == 2: dst = op(x) * scale - acc
void ggml_sycl_op_unary_mul_bin_fused(ggml_backend_sycl_context & ctx, ggml_unary_op op, int sub_mode,
                                      const ggml_tensor * x, const ggml_tensor * scale, const ggml_tensor * acc,
                                      ggml_tensor * dst);

// Fused MoE weighted expert reduction: dst[tok, c] = sum_{e=0}^{k-1} experts[tok, e, c] * weights[tok, e]
// weights may be nullptr for unweighted K-way expert sum.
void ggml_sycl_op_moe_weighted_sum_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * experts,
                                         const ggml_tensor * weights, ggml_tensor * dst);

// Fused depth-attention mix:
//   states = concat(states_a [D, Ba, T], norm_b ? rms_norm(states_b [D, 1, T], eps) : states_b [D, Bb, T], dim=1)
//   scores = softmax(scale * (states^T * queries)), out = states * scores
//   out_dtq=false: dst [D, Q, T]; out_dtq=true: dst [D, T, Q]. All contiguous F32.
void ggml_sycl_op_depth_mix_fused(ggml_backend_sycl_context & ctx,
                                  const ggml_tensor * states_a, const ggml_tensor * states_b,
                                  bool norm_b, float norm_eps,
                                  const ggml_tensor * queries, ggml_tensor * dst, float scale, bool out_dtq);

// Fused Inkling loop controller:
//   out = (cur - tanh(w_forget * gate) * cur) + tanh(w_gain * gate) * msg
//   w_forget, w_gain: contiguous BF16 [R, D]; gate: contiguous F32 [R, T]; cur, msg, dst: contiguous F32 [D, T].
// Fused Inkling loop controller pre-projection:
//   gate = w_down * [rms_norm(cur); rms_norm(msg)]
//   w_down: contiguous BF16 [2*D, R]; cur, msg: contiguous F32 [D, T]; dst: contiguous F32 [R, T].
void ggml_sycl_op_loop_ctrl_pre_fused(ggml_backend_sycl_context & ctx,
                                      const ggml_tensor * w_down, const ggml_tensor * cur,
                                      const ggml_tensor * msg, ggml_tensor * dst, float eps);

// Fused DSpark Markov RNN step:
//   x = [state; w1_prev; hidden_i; optional f_rnn] (no concat copies)
//   joint = w_joint * x + b_joint  (BF16 [K, 3*R])
//   if out_state: out_state = tanh(cand) + sigmoid(gate) * (state - tanh(cand))
//   out_markov = tanh(markov_pre)
void ggml_sycl_op_dspark_rnn_step_fused(ggml_backend_sycl_context & ctx,
                                        const ggml_tensor * w_joint, const ggml_tensor * b_joint,
                                        const ggml_tensor * state, const ggml_tensor * w1_prev,
                                        const ggml_tensor * hidden_i, const ggml_tensor * f_rnn,
                                        ggml_tensor * out_state, ggml_tensor * out_markov);

void ggml_sycl_op_loop_ctrl_fused(ggml_backend_sycl_context & ctx,
                                  const ggml_tensor * w_forget, const ggml_tensor * w_gain,
                                  const ggml_tensor * gate, const ggml_tensor * cur,
                                  const ggml_tensor * msg, ggml_tensor * dst);

// Direct SLM-tiled float4 F32 MUL_MAT for small K (K <= 32, K % 4 == 0, contiguous broadcast src0).
// Bypasses oneMKL launch overhead on small-K projections such as attn_rel_bias [16, 1025] x [16, 24, T].
// Fused BF16 GEMV + two biases + optional softcap (k1 * tanh(k0 * x)):
//   dst[m, n] = softcap(dot(w[m], x[:, n]) + b1[m, n?] + b2[m, n?])
//   w: contiguous BF16 [K, M]; x: contiguous F32 [K, N]; b1, b2: optional contiguous F32 [M, 1|N]; dst: F32 [M, N].
void ggml_sycl_op_bf16_mv_add2_softcap(ggml_backend_sycl_context & ctx,
                                       const ggml_tensor * w, const ggml_tensor * x,
                                       const ggml_tensor * b1, const ggml_tensor * b2,
                                       ggml_tensor * dst, bool has_softcap, float k0, float k1);

bool ggml_sycl_mul_mat_f32_small_k(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                   int64_t pad_rows = 0, const ggml_tensor * sub_src = nullptr);

void ggml_sycl_op_gdn_beta_alpha_fused(ggml_backend_sycl_context & ctx,
                                       const ggml_tensor * alpha, const ggml_tensor * dt,
                                       const ggml_tensor * ssm_a, ggml_tensor * gate_out,
                                       const ggml_tensor * beta, ggml_tensor * beta_out,
                                       bool has_clamp = false, float clamp_min = 0.0f, float clamp_max = 0.0f);

void ggml_sycl_op_strided_unary_mul_fused(ggml_backend_sycl_context & ctx,
                                          const ggml_tensor * strided_src, const ggml_tensor * other_src,
                                          ggml_tensor * dst, ggml_unary_op uop);

void ggml_sycl_op_dflash2_conv_fused(ggml_backend_sycl_context & ctx,
                                     const float * hid_ptr, const float * dyn_ptr, const float * base_ptr,
                                     const float * res_ptr, float * dst_ptr, int D, int group_size, int n_groups,
                                     int n_taps, int block_size, int n_tokens, int dyn_tok_stride);

#endif // GGML_SYCL_ELEMENTWISE_HPP
