#include "common.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml.h"
#include "element_wise.hpp"

#define SYCL_GLOBAL_ID_LOOP(K, ITEM) \
    for (auto i = ITEM.get_global_id(0); i < (size_t)K; i += ITEM.get_global_range(0))

#define SYCL_LOCAL_ID_CALC(ITEM, IDX) \
    (ITEM.get_local_range(IDX) * ITEM.get_group(IDX) + ITEM.get_local_id(IDX))

static void acc_f32(const char * x, const char * y, float * dst, const int64_t ne,
    const int64_t ne0, const int64_t ne1, const int64_t ne2,
    const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
    const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
    const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
    const int64_t s11, const int64_t s12, const int64_t s13, const int64_t offset) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int64_t i = SYCL_LOCAL_ID_CALC(item_ct1, 2);

    if (i >= ne) {
        return;
    }

    int64_t src1_idx = i - offset;

    int64_t tmp = src1_idx;
    const int64_t i13 = tmp / s13;
    tmp -= i13 * s13;
    const int64_t i12 = tmp / s12;
    tmp -= i12 * s12;
    const int64_t i11 = tmp / s11;
    tmp -= i11 * s11;
    const int64_t i10 = tmp;

    int64_t tmp_dst = i;
    const int64_t i3 = tmp_dst / (ne2*ne1*ne0);
    tmp_dst -= i3 * (ne2*ne1*ne0);
    const int64_t i2 = tmp_dst / (ne1*ne0);
    tmp_dst -= i2 * (ne1*ne0);
    const int64_t i1 = tmp_dst / ne0;
    tmp_dst -= i1 * ne0;
    const int64_t i0 = tmp_dst;

    float val = *(const float *) (x + i0*nb00 + i1*nb01 + i2*nb02 + i3*nb03);
    if (src1_idx >= 0 && i10 < ne10 && i11 < ne11 && i12 < ne12 && i13 < ne13) {
        val += *(const float *) (y + i10*nb10 + i11*nb11 + i12*nb12 + i13*nb13);
    }
    dst[i] = val;
}

/* Unary OP funcs */
template<typename T>
static __dpct_inline__ T op_sgn(T x) {
    return x > static_cast<T>(0.f) ? static_cast<T>(1.f) : ((x < static_cast<T>(0.f) ? static_cast<T>(-1.f) : static_cast<T>(0.f)));
}


template<typename T>
static __dpct_inline__ T op_abs(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fabs(x);  // or experimental namespace if needed
    } else {
        return sycl::fabs(x);
    }
}

template<typename T>
static __dpct_inline__ T op_expm1(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::expm1(static_cast<float>(x))
        );
    } else {
        return sycl::expm1(x);
    }
}

template<typename T>
static __dpct_inline__ T op_elu(T x) {
    return (x > static_cast<T>(0.f)) ? x : op_expm1(x);
}

template<typename T>
static __dpct_inline__ T op_erf(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::erf(static_cast<float>(x))
        );
    } else {
        return sycl::erf(x);
    }
}

template<typename T>
static __dpct_inline__ T op_gelu_erf(T x) {
    const T SQRT_2_INV = static_cast<T>(0.70710678118654752440084436210484f);
    return static_cast<T>(0.5f) * x * (static_cast<T>(1.0f) + op_erf(x * SQRT_2_INV));
}

template<typename T>
static __dpct_inline__ T op_gelu_quick(T x) {
    const T GELU_QUICK_COEF_LOCAL = static_cast<T>(-1.702f);
    return x * (static_cast<T>(1.0f) / (static_cast<T>(1.0f) + op_exp(GELU_QUICK_COEF_LOCAL * x)));
}

template<typename T>
static __dpct_inline__ T op_relu(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fmax(x, static_cast<T>(0));
    } else {
        return sycl::fmax(x, static_cast<T>(0));
    }
}

template<typename T>
static __dpct_inline__ T op_sigmoid(T x) {
    float xf = static_cast<float>(x);
    if (xf >= 0.0f) {
        return static_cast<T>(1.0f / (1.0f + sycl::exp(-xf)));
    } else {
        // Alternative form of equivalent expression, avoid overflow of exp function for large negative x
        float ex = sycl::exp(xf);
        return static_cast<T>(ex / (1.0f + ex));
    }
}

template<typename T>
static __dpct_inline__ T op_sqrt(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::sqrt(x);
    } else {
        return sycl::sqrt(x);
    }
}

template<typename T>
static __dpct_inline__ T op_sin(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::sin(x);
    } else {
        return sycl::sin(x);
    }
}

template<typename T>
static __dpct_inline__ T op_cos(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::cos(x);
    } else {
        return sycl::cos(x);
    }
}

template<typename T>
static __dpct_inline__ T op_hardsigmoid(T x) {
    return static_cast<T>(sycl::clamp((static_cast<float>(x) + 3.0f) / 6.0f, 0.0f, 1.0f));
}

template<typename T>
static __dpct_inline__ T op_hardswish(T x) {
    return static_cast<T>(static_cast<float>(x) * sycl::clamp((static_cast<float>(x) + 3.0f) / 6.0f, 0.0f, 1.0f));
}

template<typename T>
static __dpct_inline__ T op_log(T x) {
    if (x <= static_cast<T>(0)) {
        return neg_infinity<T>();
    }
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::log(x);
    } else {
        return sycl::log(x);
    }
}

template<typename T>
static __dpct_inline__ T op_softplus(T x) {
    const float xf = (float) x;
    const float ax = op_abs(xf);
    const float m  = sycl::fmax(xf, 0.0f);
    const float y  = m + sycl::log1p(sycl::exp(-ax));
    return (T) y;
}

template<typename T>
static __dpct_inline__ T op_neg(T x) {
    return -x;
}

template<typename T>
static __dpct_inline__ T op_step(T x) {
    return (x > static_cast<T>(0.0f)) ? static_cast<T>(1.0f) : static_cast<T>(0.0f);
}

template<typename T>
static __dpct_inline__ T op_leaky_relu(T x, float negative_slope) {
    T neg_slope_T = static_cast<T>(negative_slope);
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::fmax(x, static_cast<T>(0)) +
           sycl::ext::oneapi::experimental::fmin(x, static_cast<T>(0.0f)) * neg_slope_T;

    } else {
        return sycl::fmax(x, static_cast<T>(0)) +
           sycl::fmin(x, static_cast<T>(0.0f)) * neg_slope_T;
    }
}

template<typename T>
static __dpct_inline__ T op_xielu(T x, float alpha_n, float alpha_p, float beta, float eps) {
    const float xi        = static_cast<float>(x);
    const float gate_pos  = (xi > 0.0f);
    const float y_pos     = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = sycl::fmin(xi, eps);
    const float y_neg     = (sycl::expm1(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out       = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;
    return static_cast<T>(out);
}

template<typename T>
static __dpct_inline__ T op_sqr(T x) {
    return x * x;
}

template<typename T>
static __dpct_inline__ T op_clamp(T x, float min_val, float max_val) {
    return x < static_cast<T>(min_val) ? static_cast<T>(min_val) : (x > static_cast<T>(max_val) ? static_cast<T>(max_val) : x);
}

template<typename T>
static __dpct_inline__ T op_floor(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::floor(x);
    } else {
        return sycl::floor(x);
    }
}

template<typename T>
static __dpct_inline__ T op_ceil(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::ceil(x);
    } else {
        return sycl::ceil(x);
    }
}

template<typename T>
static __dpct_inline__ T op_round(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return static_cast<sycl::ext::oneapi::bfloat16>(
            sycl::round(static_cast<float>(x))
        );
    } else {
        return sycl::round(x);
    }
}

template<typename T>
static __dpct_inline__ T op_trunc(T x) {
    if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
        return sycl::ext::oneapi::experimental::trunc(x);
    } else {
        return sycl::trunc(x);
    }
}

template<typename T, typename F>
static void unary_op_flat_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> & item_ct1, F func) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = func(x[i]);
    }
}

template<typename T, typename F>
static void unary_op_generic_kernel(
        const T * x,
        T * dst,
        const int k,
        const sycl::uint3 ne0_fd, const sycl::uint3 ne1_fd, const sycl::uint3 ne2_fd,
        const size_t nb0,  const size_t nb1,  const size_t nb2,  const size_t nb3,
        const size_t nbd0, const size_t nbd1, const size_t nbd2, const size_t nbd3,
        const sycl::nd_item<1> & item_ct1,
        F func) {

    // 32-bit index math: k is int, so every logical index fits u32. 64-bit integer div/mod is
    // emulated on Xe and dominates this kernel otherwise, and even the 32-bit divide is worth
    // avoiding -- the divisors are launch-invariant, so the magic numbers are precomputed
    // host-side and each division becomes a multiply-high plus a shift.
    // Byte offsets are widened back to size_t only for the final address math.
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        sycl::uint2 dm = fast_div_modulo((uint32_t) i, ne0_fd);
        const uint32_t i0 = dm.y();
        dm = fast_div_modulo(dm.x(), ne1_fd);
        const uint32_t i1 = dm.y();
        dm = fast_div_modulo(dm.x(), ne2_fd);
        const uint32_t i2 = dm.y();
        const uint32_t i3 = dm.x();

        const char * src_base = (const char *) x;
        char       * dst_base = (char *) dst;

        const T * srcp = (const T *)(src_base + (size_t) i0*nb0  + (size_t) i1*nb1  + (size_t) i2*nb2  + (size_t) i3*nb3 );
        T *       dstp = (T *)(dst_base + (size_t) i0*nbd0 + (size_t) i1*nbd1 + (size_t) i2*nbd2 + (size_t) i3*nbd3);

        *dstp = func(*srcp);
    }
}

template<typename T>
static void unary_op_sqrt_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sqrt(x[i]);
    }
}

template<typename T>
static void unary_op_sin_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sin(x[i]);
    }
}

template<typename T>
static void unary_op_cos_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_cos(x[i]);
    }
}

template<typename T>
static void unary_op_log_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_log(x[i]);
    }
}


template<typename T>
static void unary_op_leaky_relu_kernel(const T * x, T * dst, const int k, float negative_slope, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_leaky_relu(x[i], negative_slope);
    }
}

template<typename T>
static void unary_op_xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_xielu(x[i], alpha_n, alpha_p, beta, eps);
    }
}

template<typename T>
static void unary_op_sqr_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_sqr(x[i]);
    }
}

template<typename T>
static void unary_op_ceil_kernel(const T * x, T * dst, const int k, const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op_ceil(x[i]);
    }
}

template<typename T, typename F>
static void unary_gated_op_flat_kernel(const T * x, const T * g, T * dst, const uint64_t k, const sycl::nd_item<1> & item_ct1, F func) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = func(x[i]) * g[i];
    }
}

template<typename T, typename F>
static void unary_gated_op_generic_kernel(
        const T * x,
        const T * g,
        T * dst,
        const uint64_t k,
        const sycl::uint3 n_fd,
        const uint64_t o0,
        const uint64_t o1,
        const sycl::nd_item<1> & item_ct1,
        F func) {

    // rows of n columns at strides o0 and o1: two halves of one fused tensor, or two tensors
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const sycl::uint2 rc = fast_div_modulo((uint32_t) i, n_fd);
        const int64_t j0 = rc.x() * o0 + rc.y();
        const int64_t j1 = o0 == o1 ? j0 : rc.x() * o1 + rc.y();
        dst[i] = func(x[j0]) * g[j1];
    }
}

// Fused UNARY + MUL. Unlike the gated ops above, `x` and `g` are separate tensors of the
// same shape; `o0`/`o1` are their row strides in elements, so a half-view needs no repack.
// `dst` is contiguous and indexed flat. Math is done in f32, as the CPU and CUDA references do.
template<typename T, typename F>
static void unary_mul_flat_kernel(const T * x, const T * g, T * dst, const int64_t k, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = (T) (op((float) x[i]) * (float) g[i]);
    }
}

template<typename T, typename F>
static void unary_mul_strided_kernel(const T * x, const T * g, T * dst, const int64_t k, const sycl::uint3 n_fd, const int64_t o0, const int64_t o1, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const sycl::uint2 rc = fast_div_modulo((uint32_t) i, n_fd);
        const int64_t j0 = rc.x() * o0 + rc.y();
        const int64_t j1 = o0 == o1 ? j0 : rc.x() * o1 + rc.y();
        dst[i] = (T) (op((float) x[j0]) * (float) g[j1]);
    }
}

template<typename T, typename F>
static void unary_mul_sycl(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, queue_ptr main_stream, F op) {
    const size_t            num_blocks = ceil_div((size_t) k, (size_t) SYCL_GLU_BLOCK_SIZE);
    const sycl::nd_range<1> range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE), sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

    // o0 == o1 == n makes (i/n)*o0 + (i%n) == i, so the strided kernel degenerates to the flat one
    if (o0 == n && o1 == n) {
        main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            unary_mul_flat_kernel(x, g, dst, k, item_ct1, op);
        });
        return;
    }

    // 32-bit fastdiv, exact only below 2^31; ggml_sycl_can_fuse() already declined past that
    GGML_ASSERT(k < ((int64_t) 1 << 31));
    const sycl::uint3 n_fd = init_fastdiv_values((uint32_t) n);
    main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        unary_mul_strided_kernel(x, g, dst, k, n_fd, o0, o1, item_ct1, op);
    });
}

// ADD(bias) + UNARY + MUL(scale) with both broadcast over dim 0, the delta-net alpha gate:
// dst[i] = op(a[i] + bias[i % ne0]) * scale[i % ne0]. k == ne0 makes that the flat index.
template<typename F>
static void add_unary_mul_flat_kernel(const float * a, const float * bias, const float * scale, float * dst,
                                      const int64_t k, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = op(a[i] + bias[i]) * scale[i];
    }
}

template<typename F>
static void add_unary_mul_bcast_kernel(const float * a, const float * bias, const float * scale, float * dst,
                                       const int64_t k, const sycl::uint3 ne0_fd, const sycl::nd_item<1> &item_ct1, F op) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        const uint32_t h = fastmodulo((uint32_t) i, ne0_fd);
        dst[i] = op(a[i] + bias[h]) * scale[h];
    }
}

template<typename F>
static void add_unary_mul_sycl(const float * a, const float * bias, const float * scale, float * dst,
                               const int64_t k, const int64_t ne0, queue_ptr main_stream, F op) {
    const size_t            num_blocks = ceil_div((size_t) k, (size_t) SYCL_GLU_BLOCK_SIZE);
    const sycl::nd_range<1> range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE), sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

    if (k == ne0) {
        main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            add_unary_mul_flat_kernel(a, bias, scale, dst, k, item_ct1, op);
        });
        return;
    }

    // 32-bit fastdiv, exact only below 2^31; ggml_sycl_can_fuse() already declined past that
    GGML_ASSERT(k < ((int64_t) 1 << 31));
    const sycl::uint3 ne0_fd = init_fastdiv_values((uint32_t) ne0);
    main_stream->parallel_for(range, [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
        add_unary_mul_bcast_kernel(a, bias, scale, dst, k, ne0_fd, item_ct1, op);
    });
}

namespace ggml_sycl_detail {
static void acc_f32_sycl(const char *x, const char *y, float *dst,
                         const int64_t n_elements,
                         const int64_t ne0, const int64_t ne1, const int64_t ne2,
                         const int64_t nb00, const int64_t nb01, const int64_t nb02, const int64_t nb03,
                         const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
                         const int64_t nb10, const int64_t nb11, const int64_t nb12, const int64_t nb13,
                         const int64_t s1, const int64_t s2, const int64_t s3,
                         const int64_t offset, queue_ptr stream) {
    const int num_blocks = (n_elements + SYCL_ACC_BLOCK_SIZE - 1) / SYCL_ACC_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_ACC_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_ACC_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> /*item_ct1*/) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                            acc_f32(x, y, dst, n_elements,
                                ne0, ne1, ne2,
                                nb00, nb01, nb02, nb03,
                                ne10, ne11, ne12, ne13,
                                nb10, nb11, nb12, nb13,
                                s1, s2, s3, offset);
                         });
}

template<typename T>
static void arange_kernel(T * dst, const int k, T start, T step,
                         const sycl::nd_item<1> &item_ct1) {
    SYCL_GLOBAL_ID_LOOP(k, item_ct1) {
        dst[i] = start + static_cast<T>(i) * step;
    }
}

template<typename KernelInvoker, typename... Args>
static inline void dispatch_ggml_sycl_op_unary(ggml_backend_sycl_context & ctx, ggml_tensor * dst, KernelInvoker kernel_invoker, Args&&... args) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32 || dst->src[0]->type == GGML_TYPE_F16 || dst->src[0]->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->src[0]->type == dst->type);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                auto data_pts = cast_data<sycl::half>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)ggml_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
#ifdef GGML_SYCL_HAS_BF16
        case GGML_TYPE_BF16:
            {
                auto data_pts = cast_data<sycl::ext::oneapi::bfloat16>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)ggml_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
#endif
        case GGML_TYPE_F32:
            {
                auto data_pts = cast_data<float>(dst);
                kernel_invoker(data_pts.src, data_pts.dst, (int)ggml_nelements(dst->src[0]), main_stream, std::forward<Args>(args)...);
                break;
            }
        default:
            GGML_ABORT("GGML tensor type not supported!\n");
    }
}

template<typename KernelInvoker, typename... Args>
static inline void dispatch_ggml_sycl_op_fused_glu(ggml_backend_sycl_context & ctx, ggml_tensor * dst, KernelInvoker kernel_invoker, Args&&... args) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32 || dst->src[0]->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->src[0]->type == dst->type);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;;
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_is_contiguous_1(dst->src[0]));
    GGML_ASSERT(ggml_is_contiguous(dst));
    // The fused GLU kernels index with 32-bit fastdiv, which is exact only for indices below
    // 2^31. A dst that large is ~8 GB at f32, and the grid sizing already narrows to 32 bits,
    // so assert the bound rather than carry a second code path for it.
    GGML_ASSERT(ggml_nelements(dst) < ((int64_t) 1 << 31));
    const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }
    switch (dst->type) {
        case GGML_TYPE_F16:
            {
                sycl::half * src0_p = (sycl::half *) src0_d;
                sycl::half * src1_p = (sycl::half *) src1_d;

                    if (!src1) {
                        src0_p += swapped ? nc : 0;
                        src1_p += swapped ? 0 : nc;
                    }
                kernel_invoker(src0_p,
                               src1_p,
                               (sycl::half *) dst_d,
                               ggml_nelements(dst),
                               nc,
                               src0_o / sizeof(sycl::half),
                               src1_o / sizeof(sycl::half),
                               main_stream,
                               std::forward<Args>(args)...);
                break;
            }
        case GGML_TYPE_F32:
            {
                float * src0_p = (float *) src0_d;
                float * src1_p = (float *) src1_d;

                    if (!src1) {
                        src0_p += swapped ? nc : 0;
                        src1_p += swapped ? 0 : nc;
                    }

                kernel_invoker(src0_p,
                               src1_p,
                               (float *) dst_d,
                               ggml_nelements(dst),
                               nc,
                               src0_o / sizeof(float),
                               src1_o / sizeof(float),
                               main_stream,
                               std::forward<Args>(args)...);
                break;
            }
        default:
            GGML_ABORT("GGML tensor type not supported!\n");
    }
}

template<typename F>
static inline void ggml_sycl_op_unary(
        ggml_backend_sycl_context & ctx, ggml_tensor * dst, F func) {

    ggml_tensor * src0 = dst->src[0];

    const int64_t ne0  = dst->ne[0];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];

    const size_t  nb0  = src0->nb[0];
    const size_t  nb1  = src0->nb[1];
    const size_t  nb2  = src0->nb[2];
    const size_t  nb3  = src0->nb[3];

    const size_t  nbd0 = dst->nb[0];
    const size_t  nbd1 = dst->nb[1];
    const size_t  nbd2 = dst->nb[2];
    const size_t  nbd3 = dst->nb[3];

    // Hot unary ops (FFN/GDN silu, sigmoid, ...) run on contiguous tensors;
    // skip the strided index math entirely for them.
    const bool contiguous = ggml_is_contiguous(src0) && ggml_is_contiguous(dst);

    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [=](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {

            const int num_blocks = ceil_div(k_elements, 256);

            if (contiguous) {
                stream->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(256),
                                      sycl::range<1>(256)),
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_op_flat_kernel(src, dst_ptr, k_elements, item_ct1, func);
                    });
            } else {
                // Launch-invariant divisors: compute the magic numbers once on the host so the
                // kernel never issues an integer divide. Only the strided path needs them.
                const sycl::uint3 ne0_fd = init_fastdiv_values((uint32_t) ne0);
                const sycl::uint3 ne1_fd = init_fastdiv_values((uint32_t) ne1);
                const sycl::uint3 ne2_fd = init_fastdiv_values((uint32_t) ne2);
                stream->parallel_for(
                    sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(256),
                                      sycl::range<1>(256)),
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_op_generic_kernel(
                            src, dst_ptr, k_elements,
                            ne0_fd, ne1_fd, ne2_fd,
                            nb0, nb1, nb2, nb3,
                            nbd0, nbd1, nbd2, nbd3,
                            item_ct1,
                            func
                        );
                    });
            }
        });
}

template<typename F>
static inline void ggml_sycl_op_unary_gated(
        ggml_backend_sycl_context & ctx, ggml_tensor * dst, F func) {

    dispatch_ggml_sycl_op_fused_glu(ctx, dst,
        [func](const auto * x_ptr, const auto * g_ptr, auto * dst_ptr, uint64_t k, uint64_t n, uint64_t o0, uint64_t o1, queue_ptr main_stream) {

            const uint32_t num_blocks = (uint32_t) ceil_div(k, SYCL_GLU_BLOCK_SIZE);
            const sycl::nd_range<1> launch_range(num_blocks * sycl::range<1>(SYCL_GLU_BLOCK_SIZE),
                                                 sycl::range<1>(SYCL_GLU_BLOCK_SIZE));

            // o0 == n and o1 == n make the index math the identity, so index flat
            // note: not ggml_is_contiguous - a fused [gate|up] src0 is contiguous with o0 == 2n
            if (o0 == n && o1 == n) {
                main_stream->parallel_for(launch_range,
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_gated_op_flat_kernel(x_ptr, g_ptr, dst_ptr, k, item_ct1, func);
                    });
            } else {
                // launch-invariant divisor, and only this path needs it
                const sycl::uint3 n_fd = init_fastdiv_values((uint32_t) n);
                main_stream->parallel_for(launch_range,
                    [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        unary_gated_op_generic_kernel(x_ptr, g_ptr, dst_ptr, k, n_fd, o0, o1, item_ct1, func);
                    });
            }
        });
}


static inline void ggml_sycl_op_arange(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    float start, stop, step;
    memcpy(&start, dst->op_params, sizeof(float));
    memcpy(&stop, (float *) dst->op_params + 1, sizeof(float));
    memcpy(&step, (float *) dst->op_params + 2, sizeof(float));
    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    float * dst_ptr = (float *)dst->data;
    const int k = (int)ggml_nelements(dst);
    const int num_blocks = ceil_div(k, SYCL_ARANGE_BLOCK_SIZE);
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_ARANGE_BLOCK_SIZE),
                          sycl::range<1>(SYCL_ARANGE_BLOCK_SIZE)),
        [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            arange_kernel(dst_ptr, k, start, step, item_ct1);
        });
}

} // namespace ggml_sycl_detail



static inline void ggml_sycl_op_sgn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_sgn(x);
    });
}


static inline void ggml_sycl_op_abs(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_abs(x);
    });
}

static inline void ggml_sycl_op_elu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_elu(x);
    });
}
static inline void ggml_sycl_op_silu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_silu(x);
    });
}

static inline void ggml_sycl_op_gelu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu(x);
    });
}

static inline void ggml_sycl_op_gelu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu_quick(x);
    });
}

static inline void ggml_sycl_op_gelu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_gelu_erf(x);
    });
}

static inline void ggml_sycl_op_tanh(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_tanh(x);
    });
}

static inline void ggml_sycl_op_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_relu(x);
    });
}

static inline void ggml_sycl_op_hardsigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_hardsigmoid(x);
    });
}

static inline void ggml_sycl_op_hardswish(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_hardswish(x);
    });
}

static inline void ggml_sycl_op_exp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_exp(x);
    });
}

static inline void ggml_sycl_op_expm1(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_expm1(x);
    });
}

static inline void ggml_sycl_op_log(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_EXP_BLOCK_SIZE); // Using EXP block size
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_EXP_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_EXP_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_log_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void ggml_sycl_op_softplus(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_softplus(x);
    });
}

static inline void ggml_sycl_op_neg(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_neg(x);
    });
}


static inline void ggml_sycl_op_step(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_step(x);
    });
}

static inline void ggml_sycl_op_sigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_sigmoid(x);
    });
}

static inline void ggml_sycl_op_sqrt(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SQRT_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SQRT_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SQRT_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sqrt_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void ggml_sycl_op_sin(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SIN_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SIN_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SIN_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sin_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void ggml_sycl_op_cos(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SIN_BLOCK_SIZE); // Using SIN block size
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SIN_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SIN_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_cos_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void ggml_sycl_op_leaky_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream, float slope) {
            const int num_blocks = ceil_div(k_elements, SYCL_RELU_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_RELU_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_RELU_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_leaky_relu_kernel(src, dst_ptr, k_elements, slope, item_ct1);
                });
        }, negative_slope);
}

static inline void ggml_sycl_op_sqr(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream) {
            const int num_blocks = ceil_div(k_elements, SYCL_SQR_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_SQR_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_SQR_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_sqr_kernel(src, dst_ptr, k_elements, item_ct1);
                });
        });
}

static inline void ggml_sycl_op_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float min_val = ggml_get_op_params_f32(dst, 0);
    const float max_val = ggml_get_op_params_f32(dst, 1);
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [min_val, max_val](auto x) {
        return op_clamp(x, min_val, max_val);
    });
}

static inline void ggml_sycl_op_xielu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);
    ggml_sycl_detail::dispatch_ggml_sycl_op_unary(ctx, dst,
        [](const auto* src, auto* dst_ptr, int k_elements, queue_ptr stream, float alpha_n_arg, float alpha_p_arg, float beta_arg, float eps_arg) {
            const int num_blocks = ceil_div(k_elements, SYCL_RELU_BLOCK_SIZE);
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(num_blocks) * sycl::range<1>(SYCL_RELU_BLOCK_SIZE),
                                  sycl::range<1>(SYCL_RELU_BLOCK_SIZE)),
                [=](sycl::nd_item<1> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    unary_op_xielu_kernel(src, dst_ptr, k_elements, alpha_n_arg, alpha_p_arg, beta_arg, eps_arg, item_ct1);
                });
        }, alpha_n, alpha_p, beta, eps);
}

static inline void ggml_sycl_op_floor(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_floor(x);
    });
}

static inline void ggml_sycl_op_ceil(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_ceil(x);
    });
}

static inline void ggml_sycl_op_round(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_round(x);
    });
}

static inline void ggml_sycl_op_trunc(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary(ctx, dst, [](auto x) {
        return op_trunc(x);
    });
}

static inline void ggml_sycl_op_acc(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];

    const char  * src0_d = (const char  *) src0->data;
    const char  * src1_d = (const char  *) src1->data;
    float       * dst_d  = (float       *)  dst->data;

    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_ASSERT(dst->nb[0] == ggml_element_size(dst));
    GGML_ASSERT(ggml_is_contiguously_allocated(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    const int64_t s1     = (int64_t) ((const int32_t *) dst->op_params)[0] / (int64_t) sizeof(float);
    const int64_t s2     = (int64_t) ((const int32_t *) dst->op_params)[1] / (int64_t) sizeof(float);
    const int64_t s3     = (int64_t) ((const int32_t *) dst->op_params)[2] / (int64_t) sizeof(float);
    const int64_t offset = (int64_t) ((const int32_t *) dst->op_params)[3] / (int64_t) sizeof(float);

    ggml_sycl_detail::acc_f32_sycl(src0_d, src1_d, dst_d, ggml_nelements(dst),
        dst->ne[0], dst->ne[1], dst->ne[2],
        src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3],
        src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
        src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3],
        s1, s2, s3, offset, stream);
}

static inline void ggml_sycl_op_geglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu(x);
    });
}

static inline void ggml_sycl_op_reglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_relu(x);
    });
}

static inline void ggml_sycl_op_swiglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_silu(x);
    });
}

// Hands `launch` the functor for the unary op of a fused unary chain. Anything else
// ggml_sycl_can_fuse() has already declined, so the default is a dispatcher bug.
template<typename F>
static void dispatch_fused_unary_op(ggml_unary_op uop, F && launch) {
    switch (uop) {
        case GGML_UNARY_OP_SILU:     launch([](float v) { return op_silu(v); });     break;
        case GGML_UNARY_OP_SIGMOID:  launch([](float v) { return op_sigmoid(v); });  break;
        case GGML_UNARY_OP_SOFTPLUS: launch([](float v) { return op_softplus(v); }); break;
        default:
            GGML_ABORT("fused unary chain: unsupported unary op %s", ggml_unary_op_name(uop));
    }
}

// dst = op(unary_node->src[0]) * other, written straight to the MUL output, saving the
// standalone unary launch. Preconditions come from ggml_sycl_can_fuse(); re-asserted here.
template <bool Q8_SOA, typename Op>
static void unary_mul_q8_f32_sycl(
        const float * x, const float * g, float * dst, void * q8_out,
        const int ncols, const int nrows, const int kx_padded,
        const int head_f4, const int x_stride_f4,
        queue_ptr stream, Op op) {
    const int n4 = ncols / 4;
    const int n_heads = (head_f4 > 0 && head_f4 < n4) ? (n4 / head_f4) : 1;
    const bool x_strided = (x_stride_f4 != head_f4);
    constexpr int WG = 256;
    const int wg_per_row = (n4 + WG - 1) / WG;
    const sycl::range<2> global_dims((size_t) nrows, (size_t) wg_per_row * WG);
    const sycl::range<2> local_dims(1, WG);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<2>(global_dims, local_dims),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row  = (int) item.get_global_id(0);
                const int i_f4 = (int) item.get_global_id(1);
                if (i_f4 >= n4) {
                    return;
                }
                sycl::float4 xv;
                if (!x_strided) {
                    xv = ((const sycl::float4 *) (x + (size_t) row * ncols))[i_f4];
                } else {
                    const int h = i_f4 / head_f4;
                    const int c = i_f4 - h * head_f4;
                    xv = ((const sycl::float4 *) x)[((size_t) row * n_heads + h) * x_stride_f4 + c];
                }
                const sycl::float4 gv = ((const sycl::float4 *) (g + (size_t) row * ncols))[i_f4];
                const sycl::float4 r(op(xv.x()) * gv.x(), op(xv.y()) * gv.y(),
                                     op(xv.z()) * gv.z(), op(xv.w()) * gv.w());
                ((sycl::float4 *) (dst + (size_t) row * ncols))[i_f4] = r;

                float bsum = r.x() + r.y() + r.z() + r.w();
                float bmax = sycl::fmax(sycl::fmax(sycl::fabs(r.x()), sycl::fabs(r.y())),
                                        sycl::fmax(sycl::fabs(r.z()), sycl::fabs(r.w())));
                const auto sg = item.get_sub_group();
                bsum += sycl::permute_group_by_xor(sg, bsum, 1);
                bsum += sycl::permute_group_by_xor(sg, bsum, 2);
                bsum += sycl::permute_group_by_xor(sg, bsum, 4);
                bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 1));
                bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 2));
                bmax  = sycl::fmax(bmax, sycl::permute_group_by_xor(sg, bmax, 4));

                const float qd = (bmax == 0.0f) ? 1.0f : (bmax / 127.0f);
                const sycl::vec<int8_t, 4> q4(
                    (int8_t) sycl::round(r.x() / qd),
                    (int8_t) sycl::round(r.y() / qd),
                    (int8_t) sycl::round(r.z() / qd),
                    (int8_t) sycl::round(r.w() / qd));
                const float d_out   = (bmax == 0.0f) ? 0.0f : qd;
                const int   blk     = i_f4 >> 3;
                const int   off     = (i_f4 & 7) << 2;
                const bool  is_head = ((i_f4 & 7) == 0);
                if constexpr (Q8_SOA) {
                    const size_t row_off = (size_t) row * (size_t) (kx_padded / QK8_1) * sizeof(block_q8_1);
                    char *       rptr    = (char *) q8_out + row_off;
                    *reinterpret_cast<sycl::vec<int8_t, 4> *>(rptr + (size_t) blk * QK8_1 + off) = q4;
                    if (is_head) {
                        *reinterpret_cast<sycl::half2 *>(rptr + (size_t) ncols + (size_t) blk * sizeof(sycl::half2)) =
                            sycl::half2(sycl::half(d_out), sycl::half(bsum));
                    }
                } else {
                    block_q8_1 * qp       = (block_q8_1 *) q8_out;
                    const size_t block_id = (size_t) blk + (size_t) row * (size_t) (kx_padded / QK8_1);
                    *reinterpret_cast<sycl::vec<int8_t, 4> *>(&qp[block_id].qs[off]) = q4;
                    if (is_head) {
                        qp[block_id].ds = sycl::half2(sycl::half(d_out), sycl::half(bsum));
                    }
                }
            });
    });
}

void ggml_sycl_op_unary_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node,
                                  const ggml_sycl_q8_1_emit_spec * q8_spec, bool * q8_emitted) {
    scope_op_debug_print scope_dbg_print(__func__, mul_node, /*num_src=*/2);

    const ggml_tensor * x = unary_node->src[0];
    const ggml_tensor * g = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    // g is picked by elimination; ggml_can_fuse()'s single-use rule rules out MUL(unary, unary)
    GGML_ASSERT(g != unary_node);
    GGML_ASSERT(x->type == g->type && x->type == mul_node->type);
    GGML_ASSERT(ggml_are_same_shape(x, g) && ggml_are_same_shape(x, mul_node));
    GGML_ASSERT(ggml_is_contiguous_1(x) && ggml_is_contiguous_1(g));
    // dst is indexed flat
    GGML_ASSERT(ggml_is_contiguous(mul_node));

    queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    if (q8_emitted) {
        *q8_emitted = false;
    }

    const int64_t k = ggml_nelements(mul_node);
    const int64_t n = mul_node->ne[0];
    const int64_t nrows = ggml_nrows(mul_node);

    const bool x_contig = ggml_is_contiguous(x);
    const bool x_head_strided = !x_contig && x->ne[3] == 1 && (x->ne[0] % 4 == 0) && (x->nb[1] % 16 == 0) &&
                                (x->nb[2] == (size_t) x->ne[1] * x->nb[1]) &&
                                q8_spec != nullptr && (x->ne[0] * x->ne[1] == q8_spec->kx) && (x->ne[2] == q8_spec->nrows);
    const bool shape_ok = q8_spec != nullptr && (
        (x_contig && n == q8_spec->kx && nrows == q8_spec->nrows) ||
        x_head_strided);
    if (mul_node->type == GGML_TYPE_F32 && q8_spec != nullptr && q8_spec->buf != nullptr &&
        (q8_spec->slot_idx == 0 || q8_spec->slot_idx == 1) &&
        shape_ok &&
        q8_spec->kx % 64 == 0 && (q8_spec->kx / 4) % WARP_SIZE == 0 && (q8_spec->kx_padded % QK8_1) == 0 &&
        ggml_is_contiguous(g) &&
        ((uintptr_t) x->data % 16) == 0 && ((uintptr_t) g->data % 16) == 0 && ((uintptr_t) mul_node->data % 16) == 0) {
        const int head_f4     = x_head_strided ? (int) (x->ne[0] / 4) : (int) (q8_spec->kx / 4);
        const int x_stride_f4 = x_head_strided ? (int) (x->nb[1] / 16) : head_f4;
        const auto dispatch_q8 = [&](auto op) {
            if (q8_spec->slot_idx == 1) {
                unary_mul_q8_f32_sycl<true>((const float *) x->data, (const float *) g->data, (float *) mul_node->data,
                                            q8_spec->buf, (int) q8_spec->kx, (int) q8_spec->nrows, (int) q8_spec->kx_padded,
                                            head_f4, x_stride_f4, main_stream, op);
            } else {
                unary_mul_q8_f32_sycl<false>((const float *) x->data, (const float *) g->data, (float *) mul_node->data,
                                             q8_spec->buf, (int) q8_spec->kx, (int) q8_spec->nrows, (int) q8_spec->kx_padded,
                                             head_f4, x_stride_f4, main_stream, op);
            }
        };
        dispatch_fused_unary_op(ggml_get_unary_op(unary_node), dispatch_q8);
        if (q8_emitted) {
            *q8_emitted = true;
        }
        return;
    }

    const auto dispatch_type = [&](auto op) {
        switch (mul_node->type) {
            case GGML_TYPE_F32:
                unary_mul_sycl((const float *) x->data, (const float *) g->data, (float *) mul_node->data,
                               k, n, x->nb[1] / sizeof(float), g->nb[1] / sizeof(float), main_stream, op);
                break;
            case GGML_TYPE_F16:
                unary_mul_sycl((const sycl::half *) x->data, (const sycl::half *) g->data, (sycl::half *) mul_node->data,
                               k, n, x->nb[1] / sizeof(sycl::half), g->nb[1] / sizeof(sycl::half), main_stream, op);
                break;
            default:
                GGML_ABORT("fused unary+mul: unsupported type %s", ggml_type_name(mul_node->type));
        }
    };

    dispatch_fused_unary_op(ggml_get_unary_op(unary_node), dispatch_type);
}

// dst = op(a + bias) * scale for an ADD + UNARY + MUL chain whose bias and scale broadcast
// over dim 0. Preconditions come from ggml_sycl_can_fuse(); re-asserted here.
void ggml_sycl_op_add_unary_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * add_node,
                                      ggml_tensor * unary_node, ggml_tensor * mul_node) {
    // the dst-arity convention the other fusions follow; a and bias live on add_node
    scope_op_debug_print scope_dbg_print(__func__, mul_node, /*num_src=*/2);

    const ggml_tensor * a     = add_node->src[0];
    const ggml_tensor * bias  = add_node->src[1];
    const ggml_tensor * scale = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];

    // scale is picked by elimination; ggml_can_fuse()'s single-use rule rules out MUL(unary, unary)
    GGML_ASSERT(scale != unary_node);
    GGML_ASSERT(a->type == GGML_TYPE_F32 && bias->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32 && mul_node->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(a, mul_node));
    // a and dst are indexed flat
    GGML_ASSERT(ggml_is_contiguous(a) && ggml_is_contiguous(mul_node));
    // bias and scale are one contiguous ne0-length row each, broadcast over the outer dims
    GGML_ASSERT(bias->ne[0] == a->ne[0] && scale->ne[0] == a->ne[0]);
    GGML_ASSERT(ggml_nrows(bias) == 1 && ggml_nrows(scale) == 1);
    GGML_ASSERT(ggml_is_contiguous(bias) && ggml_is_contiguous(scale));

    queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const auto dispatch_op = [&](auto op) {
        add_unary_mul_sycl((const float *) a->data, (const float *) bias->data, (const float *) scale->data,
                           (float *) mul_node->data, ggml_nelements(mul_node), mul_node->ne[0], main_stream, op);
    };

    dispatch_fused_unary_op(ggml_get_unary_op(unary_node), dispatch_op);
}

void ggml_sycl_op_situ_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * g, const ggml_tensor * u,
                             ggml_tensor * dst, float s0, float s1, float s2, float s3) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    GGML_ASSERT(g->type == GGML_TYPE_F32 && u->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(g->nb[0] == sizeof(float) && u->nb[0] == sizeof(float));

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr stream = ctx.stream();

    const char * g_data = (const char *) g->data;
    const char * u_data = (const char *) u->data;
    float *      d_data = (float *) dst->data;

    const size_t g_nb1 = g->nb[1], g_nb2 = g->nb[2], g_nb3 = g->nb[3];
    const size_t u_nb1 = u->nb[1], u_nb2 = u->nb[2], u_nb3 = u->nb[3];

    constexpr int64_t block_size = 256;
    const int64_t n_blocks = (total + block_size - 1) / block_size;

    const bool g_rows_cont = (ne2 == 1 || g_nb2 == (size_t) ne1 * g_nb1) && (ne3 == 1 || g_nb3 == (size_t) ne2 * g_nb2);
    const bool u_rows_cont = (ne2 == 1 || u_nb2 == (size_t) ne1 * u_nb1) && (ne3 == 1 || u_nb3 == (size_t) ne2 * u_nb2);

    if (g_rows_cont && u_rows_cont) {
        const float * g_f = (const float *) g_data;
        const float * u_f = (const float *) u_data;
        const size_t  g_rs = g_nb1 / sizeof(float);
        const size_t  u_rs = u_nb1 / sizeof(float);
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t row = i / ne0;
                const int64_t col = i - row * ne0;
                const float gv = g_f[row * g_rs + col];
                const float uv = u_f[row * u_rs + col];
                const float act = (s1 * op_tanh(gv * s0)) * op_sigmoid(gv);
                const float up  = s3 * op_tanh(uv * s2);
                d_data[i] = act * up;
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const float gv = *((const float *) (g_data + i1 * g_nb1 + i2 * g_nb2 + i3 * g_nb3) + i0);
                const float uv = *((const float *) (u_data + i1 * u_nb1 + i2 * u_nb2 + i3 * u_nb3) + i0);
                const float act = (s1 * op_tanh(gv * s0)) * op_sigmoid(gv);
                const float up  = s3 * op_tanh(uv * s2);
                d_data[i] = act * up;
            });
    }
}

void ggml_sycl_op_scale_tanh_scale_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * src,
                                         ggml_tensor * dst, float s0, float s1) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src->nb[0] == sizeof(float));

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr stream = ctx.stream();
    float * d_data = (float *) dst->data;

    constexpr int64_t block_size = 256;
    const int64_t n_blocks = (total + block_size - 1) / block_size;

    if (ggml_is_contiguous(src)) {
        const float * x_data = (const float *) src->data;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                d_data[i] = s1 * op_tanh(x_data[i] * s0);
            });
    } else {
        const char * x_data = (const char *) src->data;
        const size_t x_nb1 = src->nb[1], x_nb2 = src->nb[2], x_nb3 = src->nb[3];
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const float xv = *((const float *) (x_data + i1 * x_nb1 + i2 * x_nb2 + i3 * x_nb3) + i0);
                d_data[i] = s1 * op_tanh(xv * s0);
            });
    }
}

void ggml_sycl_op_scale_tanh_scale_relu_sqr_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * src,
                                                  ggml_tensor * dst, float s0, float s1, bool do_sqr) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src->nb[0] == sizeof(float));

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const int64_t total = ne0 * ne1 * ne2 * ne3;
    if (total == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr stream = ctx.stream();
    float * d_data = (float *) dst->data;

    constexpr int64_t block_size = 256;

    if (ggml_is_contiguous(src)) {
        const float * x_data = (const float *) src->data;
        if ((total & 3) == 0 && ((uintptr_t) x_data % 16) == 0 && ((uintptr_t) d_data % 16) == 0) {
            const int64_t total4 = total / 4;
            const int64_t n_blocks = (total4 + block_size - 1) / block_size;
            const sycl::float4 * x4 = (const sycl::float4 *) x_data;
            sycl::float4 *       d4 = (sycl::float4 *) d_data;
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
                [=](sycl::nd_item<1> item) {
                    const int64_t i = (int64_t) item.get_global_id(0);
                    if (i >= total4) {
                        return;
                    }
                    const sycl::float4 v = x4[i];
                    sycl::float4 o;
                    auto fn = [=](float f) -> float {
                        if (f <= 0.0f) {
                            return 0.0f;
                        }
                        const float t = s1 * op_tanh(f * s0);
                        return do_sqr ? (t * t) : t;
                    };
                    o.x() = fn(v.x());
                    o.y() = fn(v.y());
                    o.z() = fn(v.z());
                    o.w() = fn(v.w());
                    d4[i] = o;
                });
        } else {
            const int64_t n_blocks = (total + block_size - 1) / block_size;
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
                [=](sycl::nd_item<1> item) {
                    const int64_t i = (int64_t) item.get_global_id(0);
                    if (i >= total) {
                        return;
                    }
                    const float f = x_data[i];
                    if (f <= 0.0f) {
                        d_data[i] = 0.0f;
                    } else {
                        const float t = s1 * op_tanh(f * s0);
                        d_data[i] = do_sqr ? (t * t) : t;
                    }
                });
        }
    } else {
        const int64_t n_blocks = (total + block_size - 1) / block_size;
        const char * x_data = (const char *) src->data;
        const size_t x_nb1 = src->nb[1], x_nb2 = src->nb[2], x_nb3 = src->nb[3];
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_blocks * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item) {
                const int64_t i = (int64_t) item.get_global_id(0);
                if (i >= total) {
                    return;
                }
                const int64_t i0 = i % ne0;
                const int64_t i1 = (i / ne0) % ne1;
                const int64_t i2 = (i / (ne0 * ne1)) % ne2;
                const int64_t i3 = i / (ne0 * ne1 * ne2);
                const float f = *((const float *) (x_data + i1 * x_nb1 + i2 * x_nb2 + i3 * x_nb3) + i0);
                if (f <= 0.0f) {
                    d_data[i] = 0.0f;
                } else {
                    const float t = s1 * op_tanh(f * s0);
                    d_data[i] = do_sqr ? (t * t) : t;
                }
            });
    }
}


__dpct_inline__ float ggml_sycl_op_swiglu_oai_single(float x, float g, float alpha = 1.702f, float limit = 7.0f) {
    x = sycl::fmin(x, limit);
    g = sycl::fmax(sycl::fmin(g, limit), -limit);

    float out_glu = x / (1.0f + sycl::native::exp(-x * alpha));
    out_glu = out_glu * (1.0f + g);
    return out_glu;
}

template <typename T>
static void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k,
                              const int64_t n, const int64_t o0, const int64_t o1,
                              float alpha, float limit, sycl::nd_item<3> item_ct1) {
    const int64_t i = int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_sycl_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_sycl(const T *       x,
                            const T *       g,
                            T *             dst,
                            const int64_t   k,
                            const int64_t   n,
                            const int64_t   o0,
                            const int64_t   o1,
                            const float     alpha,
                            const float     limit,
                            dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + SYCL_GLU_BLOCK_SIZE - 1) / SYCL_GLU_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             swiglu_oai_kernel(x, g, dst, k, n, o0, o1, alpha, limit, item_ct1);
                         });
}

static void ggml_sycl_op_swiglu_oai(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   alpha   = ggml_get_op_params_f32(dst, 2);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        sycl::half * src0_p = (sycl::half *) src0_d;
        sycl::half * src1_p = (sycl::half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_oai_sycl(src0_p, src1_p, (sycl::half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(sycl::half),
                        src1_o / sizeof(sycl::half), alpha, limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_oai_sycl(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float),
                        src1_o / sizeof(float), alpha, limit, stream);
    }
}

template <typename T>
static void swiglu_clamp_kernel(const T *        gate,
                                const T *        up,
                                T *              dst,
                                const int64_t    k,
                                const int64_t    n,
                                const int64_t    o0,
                                const int64_t    o1,
                                float            limit,
                                sycl::nd_item<3> item_ct1) {
    const int64_t i = int64_t(item_ct1.get_local_range(2)) * item_ct1.get_group(2) + item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    const float gate_value = sycl::fmin((float) gate[j0], limit);
    const float up_value   = sycl::fmax(sycl::fmin((float) up[j1], limit), -limit);
    dst[i]                 = (T) (gate_value / (1.0f + sycl::native::exp(-gate_value)) * up_value);
}

template <typename T>
static void swiglu_clamp_sycl(const T *       gate,
                              const T *       up,
                              T *             dst,
                              const int64_t   k,
                              const int64_t   n,
                              const int64_t   o0,
                              const int64_t   o1,
                              float           limit,
                              dpct::queue_ptr stream) {
    const int64_t num_blocks = (k + SYCL_GLU_BLOCK_SIZE - 1) / SYCL_GLU_BLOCK_SIZE;
    stream->parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) * sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE),
                                           sycl::range<3>(1, 1, SYCL_GLU_BLOCK_SIZE)),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             swiglu_clamp_kernel(gate, up, dst, k, n, o0, o1, limit, item_ct1);
                         });
}

static void ggml_sycl_op_swiglu_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const ggml_tensor * src1   = dst->src[1];
    void *              src0_d = src0->data;
    void *              src1_d = src1 ? src1->data : src0->data;
    const int64_t       src0_o = src0->nb[1];
    const int64_t       src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void *              dst_d  = dst->data;
    const int64_t       nc     = src1 ? src0->ne[0] : src0->ne[0] / 2;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float   limit   = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        sycl::half * src0_p = (sycl::half *) src0_d;
        sycl::half * src1_p = (sycl::half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_sycl(src0_p, src1_p, (sycl::half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(sycl::half),
                          src1_o / sizeof(sycl::half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_sycl(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float),
                          src1_o / sizeof(float), limit, stream);
    }
}

static inline void ggml_sycl_op_geglu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu_erf(x);
    });
}

static inline void ggml_sycl_op_geglu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    ggml_sycl_detail::ggml_sycl_op_unary_gated(ctx, dst, [](auto x) {
        return op_gelu_quick(x);
    });
}


void ggml_sycl_sqrt(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_sqrt(ctx, dst);
}

void ggml_sycl_sin(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_sin(ctx, dst);
}

void ggml_sycl_cos(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_cos(ctx, dst);
}

void ggml_sycl_acc(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_acc(ctx, dst);
}

void ggml_sycl_gelu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_gelu(ctx, dst);
}

void ggml_sycl_silu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_silu(ctx, dst);
}

void ggml_sycl_gelu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_gelu_quick(ctx, dst);
}

void ggml_sycl_gelu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_gelu_erf(ctx, dst);
}

void ggml_sycl_tanh(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_tanh(ctx, dst);
}

void ggml_sycl_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_relu(ctx, dst);
}

void ggml_sycl_sigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_sigmoid(ctx, dst);
}

void ggml_sycl_hardsigmoid(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_hardsigmoid(ctx, dst);
}

void ggml_sycl_hardswish(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_hardswish(ctx, dst);
}

void ggml_sycl_exp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_exp(ctx, dst);
}

void ggml_sycl_expm1(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_expm1(ctx, dst);
}

void ggml_sycl_log(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_log(ctx, dst);
}

void ggml_sycl_softplus(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_softplus(ctx, dst);
}

void ggml_sycl_neg(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_neg(ctx, dst);
}

void ggml_sycl_step(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_step(ctx, dst);
}

void ggml_sycl_leaky_relu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_leaky_relu(ctx, dst);
}

void ggml_sycl_sqr(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_sqr(ctx, dst);
}

void ggml_sycl_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_clamp(ctx, dst);
}

void ggml_sycl_xielu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_xielu(ctx, dst);
}

void ggml_sycl_sgn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_sgn(ctx, dst);
}

void ggml_sycl_abs(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_abs(ctx, dst);
}

void ggml_sycl_elu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_elu(ctx, dst);
}

void ggml_sycl_geglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_geglu(ctx, dst);
}

void ggml_sycl_reglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_reglu(ctx, dst);
}

void ggml_sycl_swiglu(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_swiglu(ctx, dst);
}

void ggml_sycl_swiglu_oai(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_swiglu_oai(ctx, dst);
}

void ggml_sycl_swiglu_clamp(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_swiglu_clamp(ctx, dst);
}

void ggml_sycl_geglu_erf(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_geglu_erf(ctx, dst);
}

void ggml_sycl_geglu_quick(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_geglu_quick(ctx, dst);
}

void ggml_sycl_arange(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/0);
    ggml_sycl_detail::ggml_sycl_op_arange(ctx, dst);
}

void ggml_sycl_floor(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_floor(ctx, dst);
}

void ggml_sycl_ceil(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_ceil(ctx, dst);
}

void ggml_sycl_round(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_round(ctx, dst);
}

void ggml_sycl_trunc(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_trunc(ctx, dst);
}

void ggml_sycl_op_unary_mul_bin_fused(ggml_backend_sycl_context & ctx, ggml_unary_op op, int sub_mode,
                                      const ggml_tensor * x, const ggml_tensor * scale, const ggml_tensor * acc,
                                      ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3, " : fused UNARY+MUL+ADD/SUB");
    const int64_t n = ggml_nelements(dst);
    const float * xp = (const float *) x->data;
    const float * sp = (const float *) scale->data;
    const float * ap = (const float *) acc->data;
    float *       dp = (float *) dst->data;
    dpct::queue_ptr stream = ctx.stream();

    const auto apply_u = [](ggml_unary_op uo, float v) -> float {
        if (uo == GGML_UNARY_OP_TANH) {
            return sycl::tanh(v);
        } else if (uo == GGML_UNARY_OP_SIGMOID) {
            return 1.0f / (1.0f + sycl::exp(-v));
        } else {
            return v / (1.0f + sycl::exp(-v));
        }
    };

    const bool vec4 = (n % 4 == 0) &&
                      (((uintptr_t) xp | (uintptr_t) sp | (uintptr_t) ap | (uintptr_t) dp) & 15) == 0;
    constexpr int wg = 256;
    if (vec4) {
        const int64_t n4 = n / 4;
        const size_t  gs = (size_t) ((n4 + wg - 1) / wg) * wg;
        const sycl::float4 * xv = (const sycl::float4 *) xp;
        const sycl::float4 * sv = (const sycl::float4 *) sp;
        const sycl::float4 * av = (const sycl::float4 *) ap;
        sycl::float4 *       dv = (sycl::float4 *) dp;
        stream->parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_id(0);
            if (idx >= n4) return;
            const sycl::float4 x4 = xv[idx];
            const sycl::float4 s4 = sv[idx];
            const sycl::float4 a4 = av[idx];
            sycl::float4 u4(apply_u(op, x4.x()), apply_u(op, x4.y()), apply_u(op, x4.z()), apply_u(op, x4.w()));
            const sycl::float4 p4 = u4 * s4;
            dv[idx] = (sub_mode == 0) ? (a4 + p4) : (sub_mode == 1 ? (a4 - p4) : (p4 - a4));
        });
    } else {
        const size_t gs = (size_t) ((n + wg - 1) / wg) * wg;
        stream->parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_id(0);
            if (idx >= n) return;
            const float p = apply_u(op, xp[idx]) * sp[idx];
            const float a = ap[idx];
            dp[idx] = (sub_mode == 0) ? (a + p) : (sub_mode == 1 ? (a - p) : (p - a));
        });
    }
}

void ggml_sycl_op_moe_weighted_sum_fused(ggml_backend_sycl_context & ctx, const ggml_tensor * experts,
                                         const ggml_tensor * weights, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/weights ? 2 : 1, " : fused MoE weighted sum");
    const int64_t n_embd   = experts->ne[0];
    const int     n_exp    = (int) experts->ne[1];
    const int64_t n_tokens = experts->ne[2];

    const float * ep = (const float *) experts->data;
    const float * wp = weights ? (const float *) weights->data : nullptr;
    float *       dp = (float *) dst->data;

    const int64_t e_exp_st = (int64_t) (experts->nb[1] / sizeof(float));
    const int64_t e_tok_st = (int64_t) (experts->nb[2] / sizeof(float));
    const int64_t w_exp_st = weights ? (int64_t) (weights->nb[1] / sizeof(float)) : 0;
    const int64_t w_tok_st = (weights && weights->ne[2] > 1) ? (int64_t) (weights->nb[2] / sizeof(float)) : 0;
    const int64_t d_tok_st = (int64_t) (dst->nb[1] / sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    const bool vec4 = (n_embd % 4 == 0) && (e_exp_st % 4 == 0) && (e_tok_st % 4 == 0) && (d_tok_st % 4 == 0) &&
                      (((uintptr_t) ep | (uintptr_t) dp) & 15) == 0;
    constexpr int wg = 256;
    if (vec4) {
        const int64_t n4  = n_embd / 4;
        const size_t  gs1 = (size_t) ((n4 + wg - 1) / wg) * wg;
        const sycl::float4 * ev = (const sycl::float4 *) ep;
        sycl::float4 *       dv = (sycl::float4 *) dp;
        const int64_t e_exp_v = e_exp_st / 4;
        const int64_t e_tok_v = e_tok_st / 4;
        const int64_t d_tok_v = d_tok_st / 4;
        stream->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gs1), sycl::range<2>(1, wg)), [=](sycl::nd_item<2> it) {
            const int64_t c4  = (int64_t) it.get_global_id(1);
            if (c4 >= n4) return;
            const int64_t tok = (int64_t) it.get_group(0);
            const sycl::float4 * eb = ev + tok * e_tok_v + c4;
            const float *        wb = wp ? (wp + tok * w_tok_st) : nullptr;
            sycl::float4 acc(0.0f);
            for (int e = 0; e < n_exp; ++e) {
                const float w = wb ? wb[e * w_exp_st] : 1.0f;
                acc += eb[e * e_exp_v] * w;
            }
            dv[tok * d_tok_v + c4] = acc;
        });
    } else {
        const size_t gs1 = (size_t) ((n_embd + wg - 1) / wg) * wg;
        stream->parallel_for(sycl::nd_range<2>(sycl::range<2>((size_t) n_tokens, gs1), sycl::range<2>(1, wg)), [=](sycl::nd_item<2> it) {
            const int64_t c   = (int64_t) it.get_global_id(1);
            if (c >= n_embd) return;
            const int64_t tok = (int64_t) it.get_group(0);
            const float * eb  = ep + tok * e_tok_st + c;
            const float * wb  = wp ? (wp + tok * w_tok_st) : nullptr;
            float acc = 0.0f;
            for (int e = 0; e < n_exp; ++e) {
                const float w = wb ? wb[e * w_exp_st] : 1.0f;
                acc += eb[e * e_exp_st] * w;
            }
            dp[tok * d_tok_st + c] = acc;
        });
    }
}


// Fused depth-attention mix kernel for Inkling-2-Mini mix():
// Optionally absorbs RMS_NORM(cur) and CONCAT(blocks, last) on input and PERMUTE(0,2,1,3)+CONT on output.
// One work-group of 256 threads (16 sub-groups of 16) processes one (t, q) output slice with coalesced float4 stores.
void ggml_sycl_op_depth_mix_fused(ggml_backend_sycl_context & ctx,
                                  const ggml_tensor * states_a, const ggml_tensor * states_b,
                                  bool norm_b, float norm_eps,
                                  const ggml_tensor * queries, ggml_tensor * dst, float scale, bool out_dtq) {
    constexpr int WG    = 256;
    constexpr int NSG   = 16;
    constexpr int MAX_B = 64;

    const ggml_tensor * ref = states_a ? states_a : states_b;
    GGML_ASSERT(ref != nullptr);
    const int D   = (int) ref->ne[0];
    const int B_a = states_a ? (int) states_a->ne[1] : 0;
    const int B_b = states_b ? (int) states_b->ne[1] : 0;
    const int B   = B_a + B_b;
    const int T   = (int) ref->ne[2];
    const int Q   = (int) queries->ne[1];
    const int Tq  = (int) queries->ne[2];
    GGML_ASSERT(B > 0 && B <= MAX_B && D > 0 && (D % 4) == 0 && D <= 4096);
    GGML_ASSERT(!norm_b || (states_b != nullptr && B_b == 1));

    const float * states_a_p = states_a ? (const float *) states_a->data : nullptr;
    const float * states_b_p = states_b ? (const float *) states_b->data : nullptr;
    const float * queries_p  = (const float *) queries->data;
    float *       dst_p      = (float *) dst->data;

    const int D4 = D / 4;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sdot(sycl::range<1>(MAX_B * NSG), cgh);
        sycl::local_accessor<float, 1> sprob(sycl::range<1>(MAX_B), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * Q * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const int wg   = (int) it.get_group(0);
                const int q    = wg % Q;
                const int t    = wg / Q;
                const int tq   = (Tq == 1) ? 0 : t;
                const int tid  = (int) it.get_local_id(0);
                auto      sg   = it.get_sub_group();
                const int sgid = tid / 16;
                const int lane = tid % 16;

                const sycl::float4 * st_a4 = states_a_p ? reinterpret_cast<const sycl::float4 *>(states_a_p + (size_t) t * B_a * D) : nullptr;
                const sycl::float4 * st_b4 = states_b_p ? reinterpret_cast<const sycl::float4 *>(states_b_p + (size_t) t * B_b * D) : nullptr;
                const sycl::float4 * qr4   = reinterpret_cast<const sycl::float4 *>(queries_p + ((size_t) tq * Q + q) * D);

                // Cache this thread's slice of queries[:, q, tq] (and optionally normalized cur) in registers.
                sycl::float4 qv[4];
                sycl::float4 cv[4];
                int n_iter = 0;
                float cur_sq = 0.0f;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int v = tid + k * WG;
                    if (v < D4) {
                        qv[k] = qr4[v];
                        if (norm_b) {
                            const sycl::float4 c = st_b4[v];
                            cv[k] = c;
                            cur_sq += c.x() * c.x() + c.y() * c.y() + c.z() * c.z() + c.w() * c.w();
                        }
                        n_iter = k + 1;
                    } else {
                        qv[k] = sycl::float4(0.0f);
                        cv[k] = sycl::float4(0.0f);
                    }
                }

                if (norm_b) {
                    const float sg_sq = sycl::reduce_over_group(sg, cur_sq, sycl::plus<float>());
                    if (lane == 0) {
                        sdot[sgid] = sg_sq;
                    }
                    sycl::group_barrier(it.get_group());
                    if (sgid == 0) {
                        const float v = sdot[lane];
                        const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) {
                            sprob[0] = sycl::rsqrt(tot / (float) D + norm_eps);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    const float inv_rms = sprob[0];
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        cv[k] *= inv_rms;
                    }
                }

                // Pass 1: dot products dot(states[:, b, t], queries[:, q, tq]) for all b in [0, B)
                for (int b = 0; b < B; ++b) {
                    sycl::float4 acc(0.0f);
                    if (b < B_a) {
                        const sycl::float4 * sb = st_a4 + (size_t) b * D4;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int v = tid + k * WG;
                            if (v < D4) {
                                acc += sb[v] * qv[k];
                            }
                        }
                    } else if (norm_b) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            acc += cv[k] * qv[k];
                        }
                    } else {
                        const sycl::float4 * sb = st_b4 + (size_t) (b - B_a) * D4;
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const int v = tid + k * WG;
                            if (v < D4) {
                                acc += sb[v] * qv[k];
                            }
                        }
                    }
                    const float sum = sycl::reduce_over_group(sg, acc.x() + acc.y() + acc.z() + acc.w(), sycl::plus<float>());
                    if (lane == 0) {
                        sdot[b * NSG + sgid] = sum;
                    }
                }
                sycl::group_barrier(it.get_group());

                // Reduce 16 subgroup partials per b and compute softmax across b in [0, B)
                if (tid < B) {
                    float s = 0.0f;
#pragma unroll
                    for (int g = 0; g < NSG; ++g) {
                        s += sdot[tid * NSG + g];
                    }
                    sprob[tid] = s * scale;
                }
                sycl::group_barrier(it.get_group());

                if (sgid == 0) {
                    float m = -INFINITY;
                    for (int b = lane; b < B; b += 16) {
                        m = sycl::fmax(m, sprob[b]);
                    }
                    m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                    float l = 0.0f;
                    for (int b = lane; b < B; b += 16) {
                        const float e = sycl::exp(sprob[b] - m);
                        sprob[b] = e;
                        l += e;
                    }
                    l = sycl::reduce_over_group(sg, l, sycl::plus<float>());
                    const float inv_l = 1.0f / l;
                    for (int b = lane; b < B; b += 16) {
                        sprob[b] *= inv_l;
                    }
                }
                sycl::group_barrier(it.get_group());

                // Pass 2: weighted sum out = sum_b sprob[b] * states[:, b, t] with coalesced float4 store
                sycl::float4 * out4_p = out_dtq
                    ? reinterpret_cast<sycl::float4 *>(dst_p + ((size_t) q * T + t) * D)
                    : reinterpret_cast<sycl::float4 *>(dst_p + ((size_t) t * Q + q) * D);
                for (int k = 0; k < n_iter; ++k) {
                    const int v = tid + k * WG;
                    sycl::float4 out4(0.0f);
                    for (int b = 0; b < B_a; ++b) {
                        out4 += st_a4[(size_t) b * D4 + v] * sprob[b];
                    }
                    if (norm_b) {
                        out4 += cv[k] * sprob[B_a];
                    } else {
                        for (int b = 0; b < B_b; ++b) {
                            out4 += st_b4[(size_t) b * D4 + v] * sprob[B_a + b];
                        }
                    }
                    out4_p[v] = out4;
                }
            });
    });
}


// Fused 8-op Inkling loop controller:
//   out[d, t] = (cur[d, t] - tanh(dot(w_forget[d], gate[t])) * cur[d, t]) + tanh(dot(w_gain[d], gate[t])) * msg[d, t]
// Each 16-lane sub-group computes one row d for token t; 16 sub-groups (256 threads) per WG share gate[:, t] in SLM.
// Fused Inkling loop controller pre-projection:
//   gate[r, t] = inv_rms(cur[:, t]) * dot(w_down[r, 0:D], cur[:, t])
//              + inv_rms(msg[:, t]) * dot(w_down[r, D:2D], msg[:, t])
// Each WG handles one token t and NSG=8 output rows, staging cur and msg once in SLM.
void ggml_sycl_op_loop_ctrl_pre_fused(ggml_backend_sycl_context & ctx,
                                      const ggml_tensor * w_down, const ggml_tensor * cur,
                                      const ggml_tensor * msg, ggml_tensor * dst, float eps) {
    constexpr int NSG = 8;
    constexpr int WG  = NSG * 16;

    const int D  = (int) cur->ne[0];
    const int T  = (int) dst->ne[1];
    const int R  = (int) w_down->ne[1];
    const int D4 = D / 4;
    GGML_ASSERT(D > 0 && (D % 4) == 0 && D <= 4096 && R > 0 && T > 0);

    const uint16_t *     w_p   = (const uint16_t *) w_down->data;
    const sycl::float4 * cur4  = (const sycl::float4 *) cur->data;
    const sycl::float4 * msg4  = (const sycl::float4 *) msg->data;
    float *              dst_p = (float *) dst->data;

    const int n_row_tiles = (R + NSG - 1) / NSG;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::float4, 1> svec(sycl::range<1>((size_t) 2 * D4), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) n_row_tiles * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int t    = (int) it.get_group(0);
                const int rblk = (int) it.get_group(1);
                const int tid  = (int) it.get_local_id(1);
                const int sgid = tid / 16;
                const int lane = tid % 16;
                auto      grp  = it.get_group();
                auto      sg   = it.get_sub_group();

                const sycl::float4 * c_row = cur4 + (size_t) t * D4;
                const sycl::float4 * m_row = msg4 + (size_t) t * D4;
                float sq_c = 0.0f;
                float sq_m = 0.0f;
                for (int k4 = tid; k4 < D4; k4 += WG) {
                    const sycl::float4 cv = c_row[k4];
                    const sycl::float4 mv = m_row[k4];
                    svec[k4]      = cv;
                    svec[D4 + k4] = mv;
                    sq_c = sycl::fma(cv.x(), cv.x(), sycl::fma(cv.y(), cv.y(), sycl::fma(cv.z(), cv.z(), sycl::fma(cv.w(), cv.w(), sq_c))));
                    sq_m = sycl::fma(mv.x(), mv.x(), sycl::fma(mv.y(), mv.y(), sycl::fma(mv.z(), mv.z(), sycl::fma(mv.w(), mv.w(), sq_m))));
                }
                sq_c = sycl::reduce_over_group(grp, sq_c, sycl::plus<float>());
                sq_m = sycl::reduce_over_group(grp, sq_m, sycl::plus<float>());
                sycl::group_barrier(grp);

                const float inv_c = sycl::rsqrt(sq_c / (float) D + eps);
                const float inv_m = sycl::rsqrt(sq_m / (float) D + eps);

                const int r = rblk * NSG + sgid;
                if (r >= R) {
                    return;
                }
                const sycl::uint2 * wc = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) r * (2 * D));
                const sycl::uint2 * wm = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) r * (2 * D) + D);
                auto bf16_to_f32 = [](uint16_t h) -> float {
                    return sycl::bit_cast<float>((uint32_t) h << 16);
                };

                float ac = 0.0f;
                float am = 0.0f;
                for (int k4 = lane; k4 < D4; k4 += 16) {
                    const sycl::float4 cv = svec[k4];
                    const sycl::uint2  uc = wc[k4];
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.x() & 0xFFFFu)), cv.x(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.x() >> 16)),      cv.y(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.y() & 0xFFFFu)), cv.z(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.y() >> 16)),      cv.w(), ac);

                    const sycl::float4 mv = svec[D4 + k4];
                    const sycl::uint2  um = wm[k4];
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.x() & 0xFFFFu)), mv.x(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.x() >> 16)),      mv.y(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.y() & 0xFFFFu)), mv.z(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.y() >> 16)),      mv.w(), am);
                }
                const float sum = sycl::reduce_over_group(sg, ac * inv_c + am * inv_m, sycl::plus<float>());
                if (lane == 0) {
                    dst_p[(size_t) t * R + r] = sum;
                }
            });
    });
}

void ggml_sycl_op_dspark_rnn_step_fused(ggml_backend_sycl_context & ctx,
                                        const ggml_tensor * w_joint, const ggml_tensor * b_joint,
                                        const ggml_tensor * state, const ggml_tensor * w1_prev,
                                        const ggml_tensor * hidden_i, const ggml_tensor * f_rnn,
                                        ggml_tensor * out_state, ggml_tensor * out_markov) {
    constexpr int NSG = 4;
    constexpr int WG  = NSG * 16;

    const int R  = (int) state->ne[0];
    const int B  = (int) state->ne[1];
    const int D  = (int) hidden_i->ne[0];
    const int K  = (int) w_joint->ne[0];
    const int R4 = R / 4;
    const int D4 = D / 4;
    const int K4 = K / 4;
    const bool has_frnn  = (f_rnn != nullptr);
    const bool has_state = (out_state != nullptr);
    GGML_ASSERT(R > 0 && (R % 4) == 0 && D > 0 && (D % 4) == 0 && B > 0);
    GGML_ASSERT(K == 2 * R + D + (has_frnn ? D : 0) && K <= 8192);
    GGML_ASSERT(w_joint->ne[1] == 3 * R && b_joint->ne[0] == 3 * R);

    const uint16_t *     w_p   = (const uint16_t *) w_joint->data;
    const float *        b_p   = (const float *) b_joint->data;
    const sycl::float4 * st4   = (const sycl::float4 *) state->data;
    const sycl::float4 * w14   = (const sycl::float4 *) w1_prev->data;
    const char *         hid_b = (const char *) hidden_i->data;
    const char *         frn_b = has_frnn ? (const char *) f_rnn->data : nullptr;
    const size_t         st_nb = state->nb[1];
    const size_t         w1_nb = w1_prev->nb[1];
    const size_t         hi_nb = hidden_i->nb[1];
    const size_t         fr_nb = has_frnn ? f_rnn->nb[1] : 0;
    float *              os_p  = has_state ? (float *) out_state->data : nullptr;
    float *              om_p  = (float *) out_markov->data;

    const int n_row_tiles = (R + NSG - 1) / NSG;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::float4, 1> svec(sycl::range<1>((size_t) K4), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) B, (size_t) n_row_tiles * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int b    = (int) it.get_group(0);
                const int rblk = (int) it.get_group(1);
                const int tid  = (int) it.get_local_id(1);
                const int sgid = tid / 16;
                const int lane = tid % 16;
                auto      grp  = it.get_group();
                auto      sg   = it.get_sub_group();

                const sycl::float4 * st_row = reinterpret_cast<const sycl::float4 *>(reinterpret_cast<const char *>(st4) + (size_t) b * st_nb);
                const sycl::float4 * w1_row = reinterpret_cast<const sycl::float4 *>(reinterpret_cast<const char *>(w14) + (size_t) b * w1_nb);
                const sycl::float4 * hi_row = reinterpret_cast<const sycl::float4 *>(hid_b + (size_t) b * hi_nb);
                const sycl::float4 * fr_row = has_frnn ? reinterpret_cast<const sycl::float4 *>(frn_b + (size_t) b * fr_nb) : nullptr;

                for (int k4 = tid; k4 < K4; k4 += WG) {
                    sycl::float4 v;
                    if (k4 < R4) {
                        v = st_row[k4];
                    } else if (k4 < 2 * R4) {
                        v = w1_row[k4 - R4];
                    } else if (k4 < 2 * R4 + D4) {
                        v = hi_row[k4 - 2 * R4];
                    } else {
                        v = fr_row[k4 - 2 * R4 - D4];
                    }
                    svec[k4] = v;
                }
                sycl::group_barrier(grp);

                const int r = rblk * NSG + sgid;
                if (r >= R) {
                    return;
                }
                auto bf16_to_f32 = [](uint16_t h) -> float {
                    return sycl::bit_cast<float>((uint32_t) h << 16);
                };

                const sycl::uint2 * wm = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) (r + 2 * R) * K);
                if (!has_state) {
                    float am = 0.0f;
                    for (int k4 = lane; k4 < K4; k4 += 16) {
                        const sycl::float4 xv = svec[k4];
                        const sycl::uint2  um = wm[k4];
                        am = sycl::fma(bf16_to_f32((uint16_t) (um.x() & 0xFFFFu)), xv.x(), am);
                        am = sycl::fma(bf16_to_f32((uint16_t) (um.x() >> 16)),      xv.y(), am);
                        am = sycl::fma(bf16_to_f32((uint16_t) (um.y() & 0xFFFFu)), xv.z(), am);
                        am = sycl::fma(bf16_to_f32((uint16_t) (um.y() >> 16)),      xv.w(), am);
                    }
                    am = sycl::reduce_over_group(sg, am, sycl::plus<float>()) + b_p[r + 2 * R];
                    if (lane == 0) {
                        om_p[(size_t) b * R + r] = sycl::tanh(am);
                    }
                    return;
                }

                const sycl::uint2 * wg_w = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) r * K);
                const sycl::uint2 * wc_w = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) (r + R) * K);
                float ag = 0.0f;
                float ac = 0.0f;
                float am = 0.0f;
                for (int k4 = lane; k4 < K4; k4 += 16) {
                    const sycl::float4 xv = svec[k4];
                    const sycl::uint2  ug = wg_w[k4];
                    ag = sycl::fma(bf16_to_f32((uint16_t) (ug.x() & 0xFFFFu)), xv.x(), ag);
                    ag = sycl::fma(bf16_to_f32((uint16_t) (ug.x() >> 16)),      xv.y(), ag);
                    ag = sycl::fma(bf16_to_f32((uint16_t) (ug.y() & 0xFFFFu)), xv.z(), ag);
                    ag = sycl::fma(bf16_to_f32((uint16_t) (ug.y() >> 16)),      xv.w(), ag);

                    const sycl::uint2  uc = wc_w[k4];
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.x() & 0xFFFFu)), xv.x(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.x() >> 16)),      xv.y(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.y() & 0xFFFFu)), xv.z(), ac);
                    ac = sycl::fma(bf16_to_f32((uint16_t) (uc.y() >> 16)),      xv.w(), ac);

                    const sycl::uint2  um = wm[k4];
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.x() & 0xFFFFu)), xv.x(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.x() >> 16)),      xv.y(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.y() & 0xFFFFu)), xv.z(), am);
                    am = sycl::fma(bf16_to_f32((uint16_t) (um.y() >> 16)),      xv.w(), am);
                }
                ag = sycl::reduce_over_group(sg, ag, sycl::plus<float>()) + b_p[r];
                ac = sycl::reduce_over_group(sg, ac, sycl::plus<float>()) + b_p[r + R];
                am = sycl::reduce_over_group(sg, am, sycl::plus<float>()) + b_p[r + 2 * R];
                if (lane == 0) {
                    const float gate = 1.0f / (1.0f + sycl::exp(-ag));
                    const float cand = sycl::tanh(ac);
                    const float st0  = reinterpret_cast<const float *>(st_row)[r];
                    os_p[(size_t) b * R + r] = cand + gate * (st0 - cand);
                    om_p[(size_t) b * R + r] = sycl::tanh(am);
                }
            });
    });
}

void ggml_sycl_op_loop_ctrl_fused(ggml_backend_sycl_context & ctx,
                                  const ggml_tensor * w_forget, const ggml_tensor * w_gain,
                                  const ggml_tensor * gate, const ggml_tensor * cur,
                                  const ggml_tensor * msg, ggml_tensor * dst) {
    constexpr int MAX_R = 256;
    constexpr int NSG   = 8;
    constexpr int WG    = NSG * 16;

    const int R = (int) gate->ne[0];
    const int T = (int) gate->ne[1];
    const int D = (int) w_forget->ne[1];
    GGML_ASSERT(R > 0 && R <= MAX_R && (R % 4) == 0 && D > 0 && T > 0);

    const uint16_t * wf_p  = (const uint16_t *) w_forget->data;
    const uint16_t * wg_p  = (const uint16_t *) w_gain->data;
    const float *    g_p   = (const float *) gate->data;
    const float *    cur_p = (const float *) cur->data;
    const float *    msg_p = (const float *) msg->data;
    float *          dst_p = (float *) dst->data;

    const int n_row_tiles = (D + NSG - 1) / NSG;
    const int R4          = R / 4;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sgate(sycl::range<1>(MAX_R), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) T, (size_t) n_row_tiles * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int t    = (int) it.get_group(0);
                const int rblk = (int) it.get_group(1);
                const int tid  = (int) it.get_local_id(1);
                const int sgid = tid / 16;
                const int lane = tid % 16;
                auto      sg   = it.get_sub_group();

                for (int idx = tid; idx < R; idx += WG) {
                    sgate[idx] = g_p[(size_t) t * R + idx];
                }
                sycl::group_barrier(it.get_group());

                const int d = rblk * NSG + sgid;
                if (d >= D) {
                    return;
                }
                const sycl::uint2 * wf_row = reinterpret_cast<const sycl::uint2 *>(wf_p + (size_t) d * R);
                const sycl::uint2 * wg_row = reinterpret_cast<const sycl::uint2 *>(wg_p + (size_t) d * R);
                auto bf16_to_f32 = [](uint16_t h) -> float {
                    return sycl::bit_cast<float>((uint32_t) h << 16);
                };

                float sf     = 0.0f;
                float sg_acc = 0.0f;
                for (int k4 = lane; k4 < R4; k4 += 16) {
                    const int   k  = k4 * 4;
                    const float g0 = sgate[k + 0];
                    const float g1 = sgate[k + 1];
                    const float g2 = sgate[k + 2];
                    const float g3 = sgate[k + 3];

                    const sycl::uint2 uf = wf_row[k4];
                    sf = sycl::fma(bf16_to_f32((uint16_t) (uf.x() & 0xFFFFu)), g0, sf);
                    sf = sycl::fma(bf16_to_f32((uint16_t) (uf.x() >> 16)),      g1, sf);
                    sf = sycl::fma(bf16_to_f32((uint16_t) (uf.y() & 0xFFFFu)), g2, sf);
                    sf = sycl::fma(bf16_to_f32((uint16_t) (uf.y() >> 16)),      g3, sf);

                    const sycl::uint2 ug = wg_row[k4];
                    sg_acc = sycl::fma(bf16_to_f32((uint16_t) (ug.x() & 0xFFFFu)), g0, sg_acc);
                    sg_acc = sycl::fma(bf16_to_f32((uint16_t) (ug.x() >> 16)),      g1, sg_acc);
                    sg_acc = sycl::fma(bf16_to_f32((uint16_t) (ug.y() & 0xFFFFu)), g2, sg_acc);
                    sg_acc = sycl::fma(bf16_to_f32((uint16_t) (ug.y() >> 16)),      g3, sg_acc);
                }
                sf     = sycl::reduce_over_group(sg, sf, sycl::plus<float>());
                sg_acc = sycl::reduce_over_group(sg, sg_acc, sycl::plus<float>());
                if (lane == 0) {
                    const size_t idx = (size_t) t * D + d;
                    const float  c   = cur_p[idx];
                    const float  m   = msg_p[idx];
                    const float  fv  = sycl::tanh(sf);
                    const float  gv  = sycl::tanh(sg_acc);
                    dst_p[idx] = (c - fv * c) + gv * m;
                }
            });
    });
}

// Direct SLM-tiled float4 F32 MUL_MAT for small K (K <= 32, K % 4 == 0, contiguous broadcast src0).
// Fused BF16 GEMV + two biases + optional softcap (used by DSpark Markov markov_w2 + w2_b + base_i + softcap).
void ggml_sycl_op_bf16_mv_add2_softcap(ggml_backend_sycl_context & ctx,
                                       const ggml_tensor * w, const ggml_tensor * x,
                                       const ggml_tensor * b1, const ggml_tensor * b2,
                                       ggml_tensor * dst, bool has_softcap, float k0, float k1) {
    constexpr int NSG = 8;
    constexpr int WG  = NSG * 16;

    const int K  = (int) w->ne[0];
    const int M  = (int) w->ne[1];
    const int N  = (int) x->ne[1];
    const int K4 = K / 4;
    GGML_ASSERT(K > 0 && (K % 4) == 0 && K <= 512 && M > 0 && N > 0);

    const uint16_t * w_p   = (const uint16_t *) w->data;
    const float *    x_p   = (const float *) x->data;
    const float *    b1_p  = b1 ? (const float *) b1->data : nullptr;
    const float *    b2_p  = b2 ? (const float *) b2->data : nullptr;
    const size_t     b1_st = (b1 && b1->ne[1] == N) ? (size_t) M : 0;
    const size_t     b2_st = (b2 && b2->ne[1] == N) ? (size_t) M : 0;
    float *          dst_p = (float *) dst->data;

    const int n_row_tiles = (M + NSG - 1) / NSG;
    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> sx(sycl::range<1>((size_t) K), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) N, (size_t) n_row_tiles * WG),
                              sycl::range<2>(1, WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int n    = (int) it.get_group(0);
                const int rblk = (int) it.get_group(1);
                const int tid  = (int) it.get_local_id(1);
                const int sgid = tid / 16;
                const int lane = tid % 16;
                auto      sg   = it.get_sub_group();

                const float * xn = x_p + (size_t) n * K;
                for (int idx = tid; idx < K; idx += WG) {
                    sx[idx] = xn[idx];
                }
                sycl::group_barrier(it.get_group());

                const int m = rblk * NSG + sgid;
                if (m >= M) {
                    return;
                }
                const sycl::uint2 * w_row = reinterpret_cast<const sycl::uint2 *>(w_p + (size_t) m * K);
                auto bf16_to_f32 = [](uint16_t h) -> float {
                    return sycl::bit_cast<float>((uint32_t) h << 16);
                };

                float acc = 0.0f;
                for (int k4 = lane; k4 < K4; k4 += 16) {
                    const int         k = k4 * 4;
                    const sycl::uint2 u = w_row[k4];
                    acc = sycl::fma(bf16_to_f32((uint16_t) (u.x() & 0xFFFFu)), sx[k + 0], acc);
                    acc = sycl::fma(bf16_to_f32((uint16_t) (u.x() >> 16)),      sx[k + 1], acc);
                    acc = sycl::fma(bf16_to_f32((uint16_t) (u.y() & 0xFFFFu)), sx[k + 2], acc);
                    acc = sycl::fma(bf16_to_f32((uint16_t) (u.y() >> 16)),      sx[k + 3], acc);
                }
                acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
                if (lane == 0) {
                    if (b1_p != nullptr) {
                        acc += b1_p[(size_t) n * b1_st + m];
                    }
                    if (b2_p != nullptr) {
                        acc += b2_p[(size_t) n * b2_st + m];
                    }
                    if (has_softcap) {
                        acc = k1 * sycl::tanh(k0 * acc);
                    }
                    dst_p[(size_t) n * M + m] = acc;
                }
            });
    });
}

bool ggml_sycl_mul_mat_f32_small_k(ggml_backend_sycl_context & ctx,
                                   const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                   int64_t pad_rows, const ggml_tensor * sub_src) {
    static const int enable_small_k = ggml_sycl_get_env("GGML_SYCL_F32_SMALL_K", 1);
    if (!enable_small_k) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || pad_rows < 0) {
        return false;
    }
    const int64_t K     = src0->ne[0];
    const int64_t M_src = src0->ne[1];
    const int64_t M     = M_src + pad_rows;
    const int64_t N     = src1->ne[1] * src1->ne[2] * src1->ne[3];
    // Zero-barrier 1D fast path for very-small-K hyper-connection matmuls (e.g. NemoChonk K=1,3 M=1,3 up to large N).
    if (pad_rows == 0 && sub_src == nullptr && K >= 1 && K <= 8 && M_src >= 1 && M_src <= 8 &&
        M == dst->ne[0] && N >= 1 && N <= 4194304) {
        const float * a_f   = (const float *) src0->data;
        const float * b_f   = (const float *) src1->data;
        float *       dst_p = (float *) dst->data;
        const int     Ki    = (int) K;
        const int     Mi    = (int) M_src;
        const int64_t Ni    = N;
        SYCL_CHECK(ggml_sycl_set_device(ctx.device));
        constexpr size_t WG = 256;
        const size_t nwg = ((size_t) Ni + WG - 1) / WG;
        ctx.stream()->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> sW(sycl::range<1>(64), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nwg * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int tid = (int) it.get_local_id(0);
                    if (tid < Mi * Ki) {
                        sW[tid] = a_f[tid];
                    }
                    sycl::group_barrier(it.get_group());
                    const int64_t col = (int64_t) it.get_global_id(0);
                    if (col >= Ni) {
                        return;
                    }
                    float b_loc[8];
                    const float * bc = b_f + col * Ki;
                    for (int k = 0; k < Ki; ++k) {
                        b_loc[k] = bc[k];
                    }
                    float * dc = dst_p + col * Mi;
                    for (int m = 0; m < Mi; ++m) {
                        float acc = 0.0f;
                        for (int k = 0; k < Ki; ++k) {
                            acc = sycl::fma(sW[m * Ki + k], b_loc[k], acc);
                        }
                        dc[m] = acc;
                    }
                });
        });
        return true;
    }
    if (K < 4 || K > 32 || (K % 4) != 0 || M_src < 1 || M != dst->ne[0] || N < 1 || N > 4096) {
        return false;
    }
    if (sub_src != nullptr) {
        if (sub_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(sub_src) ||
            sub_src->ne[0] != 1 || sub_src->ne[1] != dst->ne[1] ||
            sub_src->ne[2] != dst->ne[2] || sub_src->ne[3] != dst->ne[3]) {
            return false;
        }
    }
    if (((uintptr_t) src0->data % 16) != 0 || ((uintptr_t) src1->data % 16) != 0) {
        return false;
    }

    const int K4     = (int) (K / 4);
    const int Mi_src = (int) M_src;
    const int Mi     = (int) M;
    const int Ni     = (int) N;
    const sycl::float4 * a4    = (const sycl::float4 *) src0->data;
    const sycl::float4 * b4    = (const sycl::float4 *) src1->data;
    const float *        sub_p = sub_src ? (const float *) sub_src->data : nullptr;
    float *              dst_p = (float *) dst->data;

    constexpr int TM = 16;
    constexpr int TN = 16;
    const int gm = (Mi + TM - 1) / TM;
    const int gn = (Ni + TN - 1) / TN;

    dpct::queue_ptr stream = ctx.stream();
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<sycl::float4, 1> sA(sycl::range<1>(TM * 8), cgh);
        sycl::local_accessor<sycl::float4, 1> sB(sycl::range<1>(TN * 8), cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) gm * TM, (size_t) gn * TN),
                              sycl::range<2>(TM, TN)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int lr   = (int) it.get_local_id(0);
                const int lc   = (int) it.get_local_id(1);
                const int tid  = lr * TN + lc;
                const int row0 = (int) it.get_group(0) * TM;
                const int col0 = (int) it.get_group(1) * TN;

                if (tid < TM * K4) {
                    const int r  = tid / K4;
                    const int k4 = tid % K4;
                    const int gr = row0 + r;
                    sA[r * 8 + k4] = (gr < Mi_src) ? a4[(size_t) gr * K4 + k4] : sycl::float4(0.0f);
                }
                if (tid < TN * K4) {
                    const int c  = tid / K4;
                    const int k4 = tid % K4;
                    const int gc = col0 + c;
                    sB[c * 8 + k4] = (gc < Ni) ? b4[(size_t) gc * K4 + k4] : sycl::float4(0.0f);
                }
                sycl::group_barrier(it.get_group());

                const int gr = row0 + lr;
                const int gc = col0 + lc;
                if (gr < Mi && gc < Ni) {
                    float acc = 0.0f;
                    for (int k4 = 0; k4 < K4; ++k4) {
                        const sycl::float4 av = sA[lr * 8 + k4];
                        const sycl::float4 bv = sB[lc * 8 + k4];
                        acc = sycl::fma(av.x(), bv.x(),
                              sycl::fma(av.y(), bv.y(),
                              sycl::fma(av.z(), bv.z(),
                              sycl::fma(av.w(), bv.w(), acc))));
                    }
                    if (sub_p != nullptr) {
                        acc -= sub_p[gc];
                    }
                    dst_p[(size_t) gc * Mi + gr] = acc;
                }
            });
    });
    return true;
}

void ggml_sycl_op_gdn_beta_alpha_fused(ggml_backend_sycl_context & ctx,
                                       const ggml_tensor * alpha, const ggml_tensor * dt,
                                       const ggml_tensor * ssm_a, ggml_tensor * gate_out,
                                       const ggml_tensor * beta, ggml_tensor * beta_out,
                                       bool has_clamp, float clamp_min, float clamp_max) {
    scope_op_debug_print scope_dbg_print(__func__, gate_out, /*num_src=*/beta_out ? 4 : 3,
                                         beta_out ? " : fused gdn_beta_alpha" : " : fused gdn_alpha_strided");
    GGML_ASSERT(alpha->type == GGML_TYPE_F32 && dt->type == GGML_TYPE_F32 &&
                ssm_a->type == GGML_TYPE_F32 && gate_out->type == GGML_TYPE_F32);
    GGML_ASSERT(alpha->nb[0] == sizeof(float) && ggml_is_contiguous(gate_out));
    const int64_t H = alpha->ne[0];
    const int64_t T = alpha->ne[1];
    const int64_t S = alpha->ne[2];
    const int64_t total = H * T * S;
    if (total == 0) {
        return;
    }

    const float * ap = (const float *) alpha->data;
    const float * dp = (const float *) dt->data;
    const float * sp = (const float *) ssm_a->data;
    float *       gp = (float *) gate_out->data;
    const int64_t a_s1 = (int64_t) (alpha->nb[1] / sizeof(float));
    const int64_t a_s2 = (int64_t) (alpha->nb[2] / sizeof(float));

    const bool has_beta = (beta != nullptr && beta_out != nullptr);
    const float * bp = has_beta ? (const float *) beta->data : nullptr;
    float *       bo = has_beta ? (float *) beta_out->data : nullptr;
    const int64_t b_s1 = has_beta ? (int64_t) (beta->nb[1] / sizeof(float)) : 0;
    const int64_t b_s2 = has_beta ? (int64_t) (beta->nb[2] / sizeof(float)) : 0;
    const int64_t b_s3 = has_beta ? (int64_t) (beta->nb[3] / sizeof(float)) : 0;

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    constexpr int WG = 256;
    const size_t nwg = (size_t) ((total + WG - 1) / WG);
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(nwg * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            const int64_t idx = (int64_t) it.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int64_t h  = idx % H;
            const int64_t ts = idx / H;
            const int64_t t  = ts % T;
            const int64_t s  = ts / T;

            const float av = ap[h + t * a_s1 + s * a_s2] + dp[h];
            float gv = op_softplus(av) * sp[h];
            if (has_clamp) {
                gv = sycl::clamp(gv, clamp_min, clamp_max);
            }
            gp[idx] = gv;

            if (has_beta) {
                const float bv = bp[h * b_s1 + t * b_s2 + s * b_s3];
                bo[idx] = op_sigmoid(bv);
            }
        });
}

void ggml_sycl_op_strided_unary_mul_fused(ggml_backend_sycl_context & ctx,
                                          const ggml_tensor * strided_src, const ggml_tensor * other_src,
                                          ggml_tensor * dst, ggml_unary_op uop) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2, " : fused cont_unary_mul");
    GGML_ASSERT(strided_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(strided_src->nb[0] == sizeof(float) && ggml_is_contiguous(other_src) && ggml_is_contiguous(dst));

    const int64_t d0 = strided_src->ne[0];
    const int64_t d1 = strided_src->ne[1];
    const int64_t d2 = strided_src->ne[2];
    const int64_t d3 = strided_src->ne[3];
    const int64_t total = d0 * d1 * d2 * d3;
    if (total == 0) {
        return;
    }

    const float * xp = (const float *) strided_src->data;
    const float * gp = (const float *) other_src->data;
    float *       dp = (float *) dst->data;

    const int64_t s1 = (int64_t) (strided_src->nb[1] / sizeof(float));
    const int64_t s2 = (int64_t) (strided_src->nb[2] / sizeof(float));
    const int64_t s3 = (int64_t) (strided_src->nb[3] / sizeof(float));
    const bool is_silu = (uop == GGML_UNARY_OP_SILU);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    constexpr int WG = 256;
    const bool vec4 = (d0 % 4 == 0) && (s1 % 4 == 0) && (s2 % 4 == 0) && (s3 % 4 == 0) &&
                      (((uintptr_t) xp | (uintptr_t) gp | (uintptr_t) dp) & 15) == 0;
    if (vec4) {
        const int64_t d0_4 = d0 / 4;
        const int64_t s1_4 = s1 / 4;
        const int64_t s2_4 = s2 / 4;
        const int64_t s3_4 = s3 / 4;
        const int64_t tot4 = total / 4;
        const size_t  nwg  = (size_t) ((tot4 + WG - 1) / WG);
        const sycl::float4 * xv = (const sycl::float4 *) xp;
        const sycl::float4 * gv = (const sycl::float4 *) gp;
        sycl::float4 *       dv = (sycl::float4 *) dp;
        ctx.stream()->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t) it.get_global_id(0);
                if (idx >= tot4) {
                    return;
                }
                const int64_t i0 = idx % d0_4;
                const int64_t r1 = idx / d0_4;
                const int64_t i1 = r1 % d1;
                const int64_t r2 = r1 / d1;
                const int64_t i2 = r2 % d2;
                const int64_t i3 = r2 / d2;
                const sycl::float4 x = xv[i0 + i1 * s1_4 + i2 * s2_4 + i3 * s3_4];
                const sycl::float4 g = gv[idx];
                sycl::float4 u;
                if (is_silu) {
                    u = sycl::float4(op_silu(x.x()), op_silu(x.y()), op_silu(x.z()), op_silu(x.w()));
                } else {
                    u = sycl::float4(op_sigmoid(x.x()), op_sigmoid(x.y()), op_sigmoid(x.z()), op_sigmoid(x.w()));
                }
                dv[idx] = u * g;
            });
    } else {
        const size_t nwg = (size_t) ((total + WG - 1) / WG);
        ctx.stream()->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nwg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int64_t idx = (int64_t) it.get_global_id(0);
                if (idx >= total) {
                    return;
                }
                const int64_t i0 = idx % d0;
                const int64_t r1 = idx / d0;
                const int64_t i1 = r1 % d1;
                const int64_t r2 = r1 / d1;
                const int64_t i2 = r2 % d2;
                const int64_t i3 = r2 / d2;
                const float x = xp[i0 + i1 * s1 + i2 * s2 + i3 * s3];
                const float u = is_silu ? op_silu(x) : op_sigmoid(x);
                dp[idx] = u * gp[idx];
            });
    }
}

void ggml_sycl_op_dflash2_conv_fused(ggml_backend_sycl_context & ctx,
                                     const float * hid_ptr, const float * dyn_ptr, const float * base_ptr,
                                     const float * res_ptr, float * dst_ptr, int D, int group_size, int n_groups,
                                     int n_taps, int block_size, int n_tokens, int dyn_tok_stride) {
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const int64_t total = (int64_t) n_tokens * D;
    constexpr int WG = 256;
    const int64_t n_wg = (total + WG - 1) / WG;
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t idx = (int64_t) item.get_global_id(0);
            if (idx >= total) {
                return;
            }
            const int tok = (int) (idx / D);
            const int c   = (int) (idx - (int64_t) tok * D);
            const int g   = c / group_size;
            const int pos_in_blk = tok % block_size;
            const int max_tap = (pos_in_blk + 1 < n_taps) ? (pos_in_blk + 1) : n_taps;
            const float * dyn_tok = dyn_ptr + (size_t) tok * dyn_tok_stride + g;
            float acc = 0.0f;
            for (int tap = 0; tap < max_tap; ++tap) {
                const float w = dyn_tok[(size_t) tap * n_groups] + base_ptr[(size_t) tap * D + c];
                acc = sycl::fma(w, hid_ptr[(size_t) (tok - tap) * D + c], acc);
            }
            dst_ptr[idx] = res_ptr ? (acc + res_ptr[idx]) : acc;
        });
}
