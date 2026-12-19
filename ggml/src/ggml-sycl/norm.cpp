#include "norm.hpp"

#include "fusion.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/presets.hpp"

static void norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, sycl::float2* s_sum, int block_size) {

    const int nthreads = item_ct1.get_local_range(2);
    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x += src_offset;
    dst += dst_offset;

    sycl::float2 mean_var = sycl::float2(0.f, 0.f);

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        mean_var.x() += xi;
        mean_var.y() += xi * xi;
    }

    // sum up partial sums
    mean_var = warp_reduce_sum(mean_var, item_ct1);
    if  (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = mean_var;
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        mean_var = 0.f;
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        for (size_t i = 0; i < nreduce; i += 1)
        {
            mean_var += s_sum[wi_in_sg + i * WARP_SIZE];
        }
        mean_var = warp_reduce_sum(mean_var, item_ct1);
    }

    const float mean = mean_var.x() / ncols;
    const float var = mean_var.y() / ncols - mean * mean;
    const float inv_std = sycl::rsqrt(var + eps);

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = (x[col * src_stride_col] - mean) * inv_std;
    }
}

static void group_norm_f32(const float* x, float* dst, const int64_t group_size, const int64_t sample_size, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size) {
    const int64_t group_start = item_ct1.get_group(2) * group_size;
    if (group_start >= sample_size) {
        return;
    }
    const int64_t count = sycl::min(group_size, sample_size - group_start);
    const int64_t offset = item_ct1.get_group(1) * sample_size + group_start;
    x += offset;
    dst += offset;

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = block_size / WARP_SIZE;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int64_t j = tid; j < count; j += block_size) {
        tmp += x[j];
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        /*
        DPCT1118:1: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:54: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        tmp = 0.f;
        for (int i = lane_id; i < nwarps; i += WARP_SIZE) {
            tmp += s_sum[i];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float mean = tmp / count;
    if (block_size > WARP_SIZE) {
        // All subgroups must finish reading the mean before reusing the scratch space for variance.
        item_ct1.barrier(sycl::access::fence_space::local_space);
    }
    tmp = 0.0f;

    for (int64_t j = tid; j < count; j += block_size) {
        float xi = x[j] - mean;
        dst[j] = xi;
        tmp += xi * xi;
    }

    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {

        int warp_id = item_ct1.get_local_id(2) / WARP_SIZE;
        int lane_id = item_ct1.get_local_id(2) % WARP_SIZE;
        if (lane_id == 0) {
            s_sum[warp_id] = tmp;
        }
        /*
        DPCT1118:2: SYCL group functions and algorithms must be encountered in
        converged control flow. You may need to adjust the code.
        */
        /*
        DPCT1065:55: Consider replacing sycl::nd_item::barrier() with
        sycl::nd_item::barrier(sycl::access::fence_space::local_space) for
        better performance if there is no access to global memory.
        */
        item_ct1.barrier();
        tmp = 0.f;
        for (int i = lane_id; i < nwarps; i += WARP_SIZE) {
            tmp += s_sum[i];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    float variance = tmp / count;
    float scale = sycl::rsqrt(variance + eps);
    for (int64_t j = tid; j < count; j += block_size) {
        dst[j] *= scale;
    }
}

template <bool do_multiply = false, bool do_add = false>
static void rms_norm_f32(const float* x, float* dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const sycl::nd_item<3>& item_ct1, float* s_sum, int block_size,
    const float* mul = nullptr, const int64_t mul_stride_row = 0, const int64_t mul_stride_channel = 0,
    const int64_t mul_stride_sample = 0, const int mul_nrows = 0, const int mul_nchannels = 0, const int mul_nsamples = 0,
    const float* add = nullptr, const int64_t add_stride_row = 0, const int64_t add_stride_channel = 0,
    const int64_t add_stride_sample = 0, const int add_nrows = 0, const int add_nchannels = 0, const int add_nsamples = 0,
    const float scale_mul = 1.0f, const float * out_scale = nullptr) {

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");

    const int sample  = item_ct1.get_group(0);
    const int channel = item_ct1.get_group(1);
    const int row     = item_ct1.get_group(2);

    const int nthreads = item_ct1.get_local_range(2);

    const int tid = item_ct1.get_local_id(2);
    const int nwarps = nthreads / WARP_SIZE;

    const auto src_offset = calculate_offset<3>({src_stride_sample, src_stride_channel, src_stride_row}, {sample, channel, row});
    const auto dst_offset = calculate_offset<3>({dst_stride_sample, dst_stride_channel, dst_stride_row}, {sample, channel, row});

    x   += src_offset;
    dst += dst_offset;

    if constexpr (do_multiply) {
        const int mul_row     = row     % mul_nrows;
        const int mul_channel = channel % mul_nchannels;
        const int mul_sample  = sample  % mul_nsamples;
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = row     % add_nrows;
        const int add_channel = channel % add_nchannels;
        const int add_sample  = sample  % add_nsamples;
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    // float4 path for contiguous, 16-byte aligned rows (decode), views and odd lengths stay strided
    bool contig = src_stride_col == 1 && dst_stride_col == 1 && ncols % 4 == 0 && (uintptr_t) x % 16 == 0 &&
                  (uintptr_t) dst % 16 == 0;
    if constexpr (do_multiply) {
        contig = contig && (uintptr_t) mul % 16 == 0;
    }
    if constexpr (do_add) {
        contig = contig && (uintptr_t) add % 16 == 0;
    }
    const int n4 = ncols / 4;

    if (contig) {
        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        for (int i = tid; i < n4; i += block_size) {
            const sycl::float4 v = x4[i];
            tmp += sycl::dot(v, v);
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            const float xi = x[col * src_stride_col];
            tmp += xi * xi;
        }
    }

    // sum up partial sums
    tmp = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        const auto sg_id = sub_group.get_group_linear_id();
        const auto wi_in_sg = sub_group.get_local_linear_id();
        if (wi_in_sg == 0) {
            s_sum[sg_id] = tmp;
        }

        item_ct1.barrier(sycl::access::fence_space::local_space);
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        tmp = 0.f;
        for (size_t i = 0; i < nreduce; i += 1)
        {
            tmp += s_sum[wi_in_sg + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    const float mean  = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);
    const float os    = (do_add && out_scale != nullptr) ? out_scale[0] : 1.0f;

    if (contig) {
        const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
        sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);
        const sycl::float4 * m4 = reinterpret_cast<const sycl::float4 *>(mul);
        const sycl::float4 * a4 = reinterpret_cast<const sycl::float4 *>(add);
        for (int i = tid; i < n4; i += block_size) {
            const sycl::float4 v = x4[i];
            if constexpr (do_multiply && do_add) {
                const sycl::float4 m = m4[i];
                const sycl::float4 a = a4[i];
                const sycl::float4 r = scale * v * m + a;
                d4[i]                = (out_scale != nullptr) ? (r * os) : r;
            } else if constexpr (do_multiply) {
                const sycl::float4 m = m4[i];
                d4[i]                = (scale * v * scale_mul) * m;
            } else {
                d4[i] = scale * v * scale_mul;
            }
        }
    } else {
        for (int col = tid; col < ncols; col += block_size) {
            if constexpr (do_multiply && do_add) {
                const float r = scale * x[col * src_stride_col] * mul[col] + add[col];
                dst[col * dst_stride_col] = (out_scale != nullptr) ? (r * os) : r;
            } else if constexpr (do_multiply) {
                dst[col * dst_stride_col] = (scale * x[col * src_stride_col] * scale_mul) * mul[col];
            } else {
                // folded epilogue of a fused GGML_OP_SCALE consumer (qwen35 GDN l2 norms);
                // the explicit temporary keeps the float evaluation order identical to
                // running rms_norm and scale as two separate kernels
                const float v             = scale * x[col * src_stride_col];
                dst[col * dst_stride_col] = v * scale_mul;
            }
        }
    }
}

template<int warp_size>
static void l2_norm_f32(const float * x, float * dst, const int ncols,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel,
    const int64_t src_stride_sample, const int64_t dst_stride_col, const int64_t dst_stride_row,
    const int64_t dst_stride_channel, const int64_t dst_stride_sample, const float eps,
    const sycl::nd_item<3>& item_ct1, float* s_sum, const int block_size) {

    const int row     = item_ct1.get_group(2);
    const int channel = item_ct1.get_group(1);
    const int sample  = item_ct1.get_group(0);
    const int tid     = item_ct1.get_local_id(2);

    x   += sample*src_stride_sample + channel*src_stride_channel + row*src_stride_row;
    dst += sample*dst_stride_sample + channel*dst_stride_channel + row*dst_stride_row;

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col * src_stride_col];
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, s_sum, block_size);
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps));

    for (int col = tid; col < ncols; col += block_size) {
        dst[col * dst_stride_col] = scale * x[col * src_stride_col];
    }
}

static void norm_f32_sycl(const float * x, float * dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const float eps, queue_ptr stream, int device) {

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:17: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<sycl::float2, 1> s_sum_acc_ct1(
                            sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void group_norm_f32_sycl(const float* x, float* dst,
    const int num_groups, const float eps, const int64_t group_size,
    const int64_t sample_size, const int64_t batch_size, queue_ptr stream, int device) {
    const sycl::range<3> groups(1, batch_size, num_groups);
    if (group_size < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            const float eps_ct4 = eps;
            cgh.parallel_for(
                sycl::nd_range<3>(groups * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(
                        x, dst, group_size, sample_size, eps_ct4, item_ct1,
                        nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int max_work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        const int work_group_size = max_work_group_size / WARP_SIZE * WARP_SIZE;
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:18: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */

        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);

            const float eps_ct4 = eps;

            cgh.parallel_for(
                sycl::nd_range<3>(groups * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    group_norm_f32(x, dst, group_size, sample_size,
                        eps_ct4, item_ct1,
                        get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void rms_norm_f32_sycl(const float* x, float* dst, const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, queue_ptr stream, int device) {
    // printf("%s ncols=%d, nrows=%d, WARP_SIZE=%d\n", __func__, ncols, nrows, WARP_SIZE);

    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        /*
        DPCT1049:19: The work-group size passed to the SYCL kernel may exceed
        the limit. To get the device limit, query
        info::device::max_work_group_size. Adjust the work-group size if needed.
        */
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

static void rms_norm_scale_f32_sycl(const float* x, float* dst, const int ncols, const int nrows,
    const int nchannels, const int nsamples,
    const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
    const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
    const float eps, const float scale_mul, queue_ptr stream, int device) {
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        scale_mul);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE),
                cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        nullptr, 0, 0, 0, 0, 0, 0,
                        scale_mul);
                });
            });
    }
}

template <bool Q8_SOA, int Dims = 3>
__dpct_inline__ static void rms_norm_write_q8_1_float4(
        const sycl::float4 r, void * __restrict__ q8_out,
        const int row, const int kx, const int kx_padded, const int i_f4,
        const sycl::nd_item<Dims> & item_ct1) {
    static_assert(QK8_1 == 32);
    float bsum = r.x() + r.y() + r.z() + r.w();
    float bmax = sycl::fmax(sycl::fmax(sycl::fabs(r.x()), sycl::fabs(r.y())),
                            sycl::fmax(sycl::fabs(r.z()), sycl::fabs(r.w())));
    const auto sg = item_ct1.get_sub_group();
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
            *reinterpret_cast<sycl::half2 *>(rptr + (size_t) kx + (size_t) blk * sizeof(sycl::half2)) =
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
}

template <bool Q8_SOA>
static void rms_norm_mul_q8_f32_sycl(
        const float * x, const float * mul, float * dst, void * q8_out,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int kx_padded, const float eps, queue_ptr stream, int device) {
    const int n4 = ncols / 4;
    const int dev_wg = ggml_sycl_info().max_work_group_sizes[device];
    int wg = WARP_SIZE;
    while (wg * 2 <= dev_wg && wg < n4) {
        wg *= 2;
    }
    const int nwarps = wg / WARP_SIZE;
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    const sycl::range<3> block_dims(1, 1, wg);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(std::max(1, nwarps)), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(global_dims * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row     = item_ct1.get_group(2);
                const int channel = item_ct1.get_group(1);
                const int sample  = item_ct1.get_group(0);
                const int tid     = item_ct1.get_local_id(2);
                const int row_lin = (sample * nchannels + channel) * nrows + row;

                const float * xr = x + sample * src_stride_sample + channel * src_stride_channel + row * src_stride_row;
                float *       dr = dst + (size_t) row_lin * ncols;
                const int mr = row % mul_nrows;
                const int mc = channel % mul_nchannels;
                const int ms = sample % mul_nsamples;
                const float * mrp = mul + ms * mul_stride_sample + mc * mul_stride_channel + mr * mul_stride_row;

                const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(xr);
                sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dr);
                const sycl::float4 * m4 = reinterpret_cast<const sycl::float4 *>(mrp);

                float tmp = 0.0f;
                if (n4 <= wg) {
                    const sycl::float4 v = (tid < n4) ? x4[tid] : sycl::float4(0.0f);
                    if (tid < n4) {
                        tmp = sycl::dot(v, v);
                    }
                    tmp = warp_reduce_sum(tmp, item_ct1);
                    if (wg > WARP_SIZE) {
                        const auto sg = item_ct1.get_sub_group();
                        if (sg.get_local_linear_id() == 0) {
                            s_sum[sg.get_group_linear_id()] = tmp;
                        }
                        item_ct1.barrier(sycl::access::fence_space::local_space);
                        const size_t nreduce = ceil_div((size_t) nwarps, (size_t) WARP_SIZE);
                        tmp = 0.0f;
                        for (size_t r_i = 0; r_i < nreduce; ++r_i) {
                            const size_t idx = sg.get_local_linear_id() + r_i * WARP_SIZE;
                            if (idx < (size_t) nwarps) {
                                tmp += s_sum[idx];
                            }
                        }
                        tmp = warp_reduce_sum(tmp, item_ct1);
                    }
                    const float scale = sycl::rsqrt(tmp / ncols + eps);
                    if (tid < n4) {
                        const sycl::float4 r = (scale * v) * m4[tid];
                        d4[tid] = r;
                        rms_norm_write_q8_1_float4<Q8_SOA>(r, q8_out, row_lin, ncols, kx_padded, tid, item_ct1);
                    }
                } else {
                    for (int i = tid; i < n4; i += wg) {
                        const sycl::float4 v = x4[i];
                        tmp += sycl::dot(v, v);
                    }
                    tmp = warp_reduce_sum(tmp, item_ct1);
                    if (wg > WARP_SIZE) {
                        const auto sg = item_ct1.get_sub_group();
                        if (sg.get_local_linear_id() == 0) {
                            s_sum[sg.get_group_linear_id()] = tmp;
                        }
                        item_ct1.barrier(sycl::access::fence_space::local_space);
                        const size_t nreduce = ceil_div((size_t) nwarps, (size_t) WARP_SIZE);
                        tmp = 0.0f;
                        for (size_t r_i = 0; r_i < nreduce; ++r_i) {
                            const size_t idx = sg.get_local_linear_id() + r_i * WARP_SIZE;
                            if (idx < (size_t) nwarps) {
                                tmp += s_sum[idx];
                            }
                        }
                        tmp = warp_reduce_sum(tmp, item_ct1);
                    }
                    const float scale = sycl::rsqrt(tmp / ncols + eps);
                    for (int i = tid; i < n4; i += wg) {
                        const sycl::float4 r = (scale * x4[i]) * m4[i];
                        d4[i] = r;
                        rms_norm_write_q8_1_float4<Q8_SOA>(r, q8_out, row_lin, ncols, kx_padded, i, item_ct1);
                    }
                }
            });
    });
}

static void rms_norm_mul_f32_sycl(const float* x, const float* mul, float* dst, const int ncols, const int nrows,
        const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const float eps, queue_ptr stream, int device, const float scale_mul = 1.0f) {
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        nullptr, 0, 0, 0, 0, 0, 0, scale_mul);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        nullptr, 0, 0, 0, 0, 0, 0, scale_mul);
                });
            });
    }
}

static void rms_norm_mul_add_f32_sycl(const float* x, const float* mul, const float* add, float* dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t src_stride_col, const int64_t src_stride_row, const int64_t src_stride_channel, const int64_t src_stride_sample,
        const int64_t dst_stride_col, const int64_t dst_stride_row, const int64_t dst_stride_channel, const int64_t dst_stride_sample,
        const int64_t mul_stride_row, const int64_t mul_stride_channel, const int64_t mul_stride_sample,
        const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int64_t add_stride_row, const int64_t add_stride_channel, const int64_t add_stride_sample,
        const int add_nrows, const int add_nchannels, const int add_nsamples,
        const float eps, queue_ptr stream, int device, const float * out_scale = nullptr) {
    const sycl::range<3> global_dims(nsamples, nchannels, nrows);
    if (ncols < 1024) {
        const sycl::range<3> block_dims(1, 1, WARP_SIZE);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, nullptr, WARP_SIZE,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        1.0f, out_scale);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(global_dims * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    rms_norm_f32<true, true>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size,
                        mul, mul_stride_row, mul_stride_channel, mul_stride_sample, mul_nrows, mul_nchannels, mul_nsamples,
                        add, add_stride_row, add_stride_channel, add_stride_sample, add_nrows, add_nchannels, add_nsamples,
                        1.0f, out_scale);
                });
            });
    }
}

template<int warp_size>
static void l2_norm_f32_sycl(const float *   x,
                             float *         dst,
                             const int       ncols,
                             const int       nrows,
                             const int       nchannels,
                             const int       nsamples,
                             const int64_t   src_stride_col,
                             const int64_t   src_stride_row,
                             const int64_t   src_stride_channel,
                             const int64_t   src_stride_sample,
                             const int64_t   dst_stride_col,
                             const int64_t   dst_stride_row,
                             const int64_t   dst_stride_channel,
                             const int64_t   dst_stride_sample,
                             const float     eps,
                             queue_ptr       stream,
                             int             device) {
    const dpct::dim3 blocks_num(nrows, nchannels, nsamples);

    if (ncols < 1024) {
        const dpct::dim3 block_dims(warp_size, 1, 1);
        stream->submit([&](sycl::handler& cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1,
                        nullptr, warp_size);
                });
            });
    }
    else {
        const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        assert(work_group_size % (warp_size * warp_size) == 0);
        const sycl::range<3> block_dims(1, 1, work_group_size);
        int lsm_size =  block_dims[2] > warp_size ? work_group_size / warp_size * sizeof(float): 0;
        stream->submit([&](sycl::handler& cgh) {
            sycl::local_accessor<float, 1> s_sum_acc_ct1(sycl::range<1>(lsm_size),
                cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims,
                    block_dims),
                [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_f32<warp_size>(x, dst, ncols,
                        src_stride_col, src_stride_row, src_stride_channel, src_stride_sample,
                        dst_stride_col, dst_stride_row, dst_stride_channel, dst_stride_sample,
                        eps, item_ct1, get_pointer(s_sum_acc_ct1), work_group_size);
                });
            });
    }
}

// Batched L2 norm: N independent same-shape F32 tensors in one launch; the tensor
// index is folded into grid dim0 and each row's reduction is identical to the
// single-tensor kernel, so the result is bit-exact.
struct l2_batch_ptrs {
    const float * src[GGML_SYCL_L2_BATCH_MAX];
    float *       dst[GGML_SYCL_L2_BATCH_MAX];
};

// One stride set shared by the whole batch: the caller only groups tensors whose nb[]
// all match, so per-tensor state stays two pointers.
struct l2_batch_strides {
    int     ne1, ne2;
    int64_t ss0, ss1, ss2, ss3;
    int64_t ds0, ds1, ds2, ds3;
};

template <int warp_size>
static void l2_norm_f32_batch(l2_batch_ptrs p, l2_batch_strides st, const int ncols, const float eps,
                              const sycl::nd_item<3> & item_ct1) {
    const int t   = item_ct1.get_group(0);  // tensor index
    const int r   = item_ct1.get_group(2);  // flattened row over ne1*ne2*ne3
    const int tid = item_ct1.get_local_id(2);

    const int i1 = r % st.ne1;
    const int i2 = (r / st.ne1) % st.ne2;
    const int i3 = r / (st.ne1 * st.ne2);

    const float * x   = p.src[t] + i3 * st.ss3 + i2 * st.ss2 + i1 * st.ss1;
    float *       dst = p.dst[t] + i3 * st.ds3 + i2 * st.ds2 + i1 * st.ds1;

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += warp_size) {
        const float xi = x[col * st.ss0];
        tmp += xi * xi;
    }
    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, (float *) nullptr, warp_size);
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps));
    for (int col = tid; col < ncols; col += warp_size) {
        dst[col * st.ds0] = scale * x[col * st.ss0];
    }
}

template <int warp_size>
static void l2_norm_f32_batch_sycl(l2_batch_ptrs p, l2_batch_strides st, const int n_tensors,
                                   const int ncols, const int nrows_total, const float eps,
                                   queue_ptr stream) {
    const dpct::dim3 blocks_num(nrows_total, 1, n_tensors);
    const dpct::dim3 block_dims(warp_size, 1, 1);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(blocks_num * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                l2_norm_f32_batch<warp_size>(p, st, ncols, eps, item_ct1);
            });
    });
}

void ggml_sycl_op_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

void ggml_sycl_op_group_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    int num_groups = dst->op_params[0];
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params + 1, sizeof(float));

    const int64_t channel_size = src0->ne[0] * src0->ne[1];
    const int64_t group_size = channel_size * ((src0->ne[2] + num_groups - 1) / num_groups);
    const int64_t sample_size = channel_size * src0->ne[2];
    group_norm_f32_sycl(src0_dd, dst_dd, num_groups, eps, group_size, sample_size, src0->ne[3], main_stream, ctx.device);
}

void ggml_sycl_op_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {

    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;
    rms_norm_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, main_stream, ctx.device);
}

// Fused rms_norm + scale (the qwen35 GDN l2-norm pair build_gdn_l2_norm emits):
// the scale factor is a host scalar in the GGML_OP_SCALE node's op_params, so
// unlike the mul variants there is no second device tensor to wire up.
static void rms_norm_scale_pair_f32_sycl(
    const float * __restrict__ x0, float * __restrict__ dst0,
    const float * __restrict__ x1, float * __restrict__ dst1,
    const int ncols, const int nrows, const int nchannels, const int nsamples,
    const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
    const int64_t ds0, const int64_t ds1, const int64_t ds2, const int64_t ds3,
    const float eps, const float scale_mul, queue_ptr stream) {
    GGML_ASSERT(ncols < 1024);
    const sycl::range<3> global_dims((size_t) (2 * nsamples), (size_t) nchannels, (size_t) nrows);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(global_dims * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1)
        [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int g0      = (int) item_ct1.get_group(0);
            const int pair    = (g0 >= nsamples) ? 1 : 0;
            const int sample  = pair ? (g0 - nsamples) : g0;
            const int channel = (int) item_ct1.get_group(1);
            const int row     = (int) item_ct1.get_group(2);
            const int tid     = (int) item_ct1.get_local_id(2);

            const int64_t src_off = (int64_t) sample * ss3 + (int64_t) channel * ss2 + (int64_t) row * ss1;
            const int64_t dst_off = (int64_t) sample * ds3 + (int64_t) channel * ds2 + (int64_t) row * ds1;
            const float * x   = (pair ? x1 : x0) + src_off;
            float *       dst = (pair ? dst1 : dst0) + dst_off;

            float tmp = 0.0f;
            const bool contig = ss0 == 1 && ds0 == 1 && (ncols % 4 == 0) &&
                                (((uintptr_t) x | (uintptr_t) dst) & 15) == 0;
            const int n4 = ncols / 4;
            if (contig) {
                const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
                for (int i = tid; i < n4; i += WARP_SIZE) {
                    const sycl::float4 v = x4[i];
                    tmp += sycl::dot(v, v);
                }
            } else {
                for (int col = tid; col < ncols; col += WARP_SIZE) {
                    const float xi = x[col * ss0];
                    tmp += xi * xi;
                }
            }
            tmp = warp_reduce_sum(tmp, item_ct1);
            const float scale = sycl::rsqrt(tmp / (float) ncols + eps);
            if (contig) {
                const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(x);
                sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst);
                for (int i = tid; i < n4; i += WARP_SIZE) {
                    d4[i] = scale * x4[i] * scale_mul;
                }
            } else {
                for (int col = tid; col < ncols; col += WARP_SIZE) {
                    const float v = scale * x[col * ss0];
                    dst[col * ds0] = v * scale_mul;
                }
            }
        });
}

void ggml_sycl_op_rms_norm_scale_pair_fused(ggml_backend_sycl_context & ctx,
                                            ggml_tensor * rms0, ggml_tensor * scale0,
                                            ggml_tensor * rms1, ggml_tensor * scale1) {
    scope_op_debug_print scope_dbg_print(__func__, scale1, /*num_src=*/2, " : fused rms_norm_scale_pair");
    const ggml_tensor * x0 = rms0->src[0];
    const ggml_tensor * x1 = rms1->src[0];
    GGML_ASSERT(x0->type == GGML_TYPE_F32 && x1->type == GGML_TYPE_F32 &&
                scale0->type == GGML_TYPE_F32 && scale1->type == GGML_TYPE_F32);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    float eps = 0.0f, scale_mul = 1.0f;
    memcpy(&eps, rms0->op_params, sizeof(float));
    memcpy(&scale_mul, scale0->op_params, sizeof(float));

    constexpr size_t fs = sizeof(float);
    rms_norm_scale_pair_f32_sycl(
        static_cast<const float *>(x0->data), static_cast<float *>(scale0->data),
        static_cast<const float *>(x1->data), static_cast<float *>(scale1->data),
        (int) x0->ne[0], (int) x0->ne[1], (int) x0->ne[2], (int) x0->ne[3],
        (int64_t) (x0->nb[0] / fs), (int64_t) (x0->nb[1] / fs), (int64_t) (x0->nb[2] / fs), (int64_t) (x0->nb[3] / fs),
        (int64_t) (scale0->nb[0] / fs), (int64_t) (scale0->nb[1] / fs), (int64_t) (scale0->nb[2] / fs), (int64_t) (scale0->nb[3] / fs),
        eps, scale_mul, ctx.stream());
}

void ggml_sycl_op_rms_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                       ggml_tensor * scale_tensor) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_tensor->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(scale_tensor->data);

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    float scale_mul;
    memcpy(&scale_mul, scale_tensor->op_params, sizeof(float));
    GGML_ASSERT(scale_mul >= 0.0f);

    GGML_TENSOR_UNARY_OP_LOCALS
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(scale_tensor->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(scale_tensor->nb[0] % tdst == 0 && scale_tensor->nb[1] % tdst == 0 &&
                scale_tensor->nb[2] % tdst == 0 && scale_tensor->nb[3] % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = scale_tensor->nb[0] / tdst;
    const int64_t ds1 = scale_tensor->nb[1] / tdst;
    const int64_t ds2 = scale_tensor->nb[2] / tdst;
    const int64_t ds3 = scale_tensor->nb[3] / tdst;
    rms_norm_scale_f32_sycl(src0_dd, dst_dd, ne00, ne01, ne02, ne03,
        ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, scale_mul, main_stream, ctx.device);
}

bool ggml_sycl_op_rms_norm_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst, ggml_tensor * mul_tensor,
                                 const ggml_sycl_q8_1_emit_spec * q8_spec) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }
    float * dst_dd = static_cast<float *>(mul_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(mul_tensor->type);
    GGML_ASSERT(mul_tensor->nb[0] == tdst);
    const int64_t d00 = mul_tensor->nb[0] / tdst;
    const int64_t d01 = mul_tensor->nb[1] / tdst;
    const int64_t d02 = mul_tensor->nb[2] / tdst;
    const int64_t d03 = mul_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const int64_t nrows_tot = ne01 * ne02 * ne03;
    if (q8_spec != nullptr && q8_spec->buf != nullptr && (q8_spec->slot_idx == 0 || q8_spec->slot_idx == 1) &&
        ne00 == q8_spec->kx && nrows_tot == q8_spec->nrows &&
        ne00 % 64 == 0 && (ne00 / 4) % WARP_SIZE == 0 && (q8_spec->kx_padded % QK8_1) == 0 &&
        s00 == 1 && d00 == 1 && d01 == ne00 &&
        (ne02 == 1 || d02 == ne01 * ne00) && (ne03 == 1 || d03 == ne02 * ne01 * ne00) &&
        ((uintptr_t) src0_dd % 16) == 0 && ((uintptr_t) mul_dd % 16) == 0 && ((uintptr_t) dst_dd % 16) == 0 &&
        ((s01 * (int64_t) sizeof(float)) % 16) == 0 && ((s02 * (int64_t) sizeof(float)) % 16) == 0 &&
        ((s03 * (int64_t) sizeof(float)) % 16) == 0 && ((mul_s01 * (int64_t) sizeof(float)) % 16) == 0 &&
        ((mul_s02 * (int64_t) sizeof(float)) % 16) == 0 && ((mul_s03 * (int64_t) sizeof(float)) % 16) == 0) {
        if (q8_spec->slot_idx == 1) {
            rms_norm_mul_q8_f32_sycl<true>(src0_dd, mul_dd, dst_dd, q8_spec->buf,
                (int) ne00, (int) ne01, (int) ne02, (int) ne03,
                s01, s02, s03, mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
                (int) q8_spec->kx_padded, eps, main_stream, ctx.device);
        } else {
            rms_norm_mul_q8_f32_sycl<false>(src0_dd, mul_dd, dst_dd, q8_spec->buf,
                (int) ne00, (int) ne01, (int) ne02, (int) ne03,
                s01, s02, s03, mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
                (int) q8_spec->kx_padded, eps, main_stream, ctx.device);
        }
        return true;
    }

    rms_norm_mul_f32_sycl(src0_dd, mul_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples, eps, main_stream, ctx.device);
    return false;
}

void ggml_sycl_op_rms_norm_scale_mul_fused(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                           ggml_tensor * scale_tensor, ggml_tensor * mul_tensor) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));
    float scale_mul = 1.0f;
    memcpy(&scale_mul, scale_tensor->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const ggml_tensor * mul_src = (mul_tensor->src[0] == scale_tensor) ? mul_tensor->src[1] : mul_tensor->src[0];
    const float *       mul_dd  = static_cast<const float *>(mul_src->data);
    float *             dst_dd  = static_cast<float *>(mul_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                scale_tensor->type == GGML_TYPE_F32 && mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const size_t fs = sizeof(float);
    rms_norm_mul_f32_sycl(src0_dd, mul_dd, dst_dd,
        (int) rms_norm_src->ne[0], (int) rms_norm_src->ne[1], (int) rms_norm_src->ne[2], (int) rms_norm_src->ne[3],
        rms_norm_src->nb[0] / fs, rms_norm_src->nb[1] / fs, rms_norm_src->nb[2] / fs, rms_norm_src->nb[3] / fs,
        mul_tensor->nb[0] / fs, mul_tensor->nb[1] / fs, mul_tensor->nb[2] / fs, mul_tensor->nb[3] / fs,
        mul_src->nb[1] / fs, mul_src->nb[2] / fs, mul_src->nb[3] / fs,
        (int) mul_src->ne[1], (int) mul_src->ne[2], (int) mul_src->ne[3],
        eps, main_stream, ctx.device, scale_mul);
}

void ggml_sycl_op_rms_norm_fused_add(ggml_backend_sycl_context & ctx, ggml_tensor * dst,
                                     ggml_tensor * mul_tensor, ggml_tensor * add_tensor,
                                     ggml_tensor * out_scale_mul) {
    const ggml_tensor * rms_norm_src = dst->src[0];
    float eps = 0.0f;
    memcpy(&eps, dst->op_params, sizeof(float));

    const float *       src0_dd = static_cast<const float *>(rms_norm_src->data);
    const float *       mul_dd  = nullptr;
    const ggml_tensor * mul_src = nullptr;
    if (mul_tensor->src[0] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[1]->data);
        mul_src = mul_tensor->src[1];
    } else if (mul_tensor->src[1] == dst) {
        mul_dd  = static_cast<const float *>(mul_tensor->src[0]->data);
        mul_src = mul_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const float *       add_dd  = nullptr;
    const ggml_tensor * add_src = nullptr;
    if (add_tensor->src[0] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[1]->data);
        add_src = add_tensor->src[1];
    } else if (add_tensor->src[1] == mul_tensor) {
        add_dd  = static_cast<const float *>(add_tensor->src[0]->data);
        add_src = add_tensor->src[0];
    } else {
        GGML_ASSERT(false);
    }

    const ggml_tensor * out_tensor = out_scale_mul ? out_scale_mul : add_tensor;
    const float * out_scale_dd = nullptr;
    if (out_scale_mul != nullptr) {
        const ggml_tensor * os_src = (out_scale_mul->src[0] == add_tensor) ? out_scale_mul->src[1] : out_scale_mul->src[0];
        out_scale_dd = static_cast<const float *>(os_src->data);
    }
    float * dst_dd = static_cast<float *>(out_tensor->data);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    GGML_ASSERT(rms_norm_src->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(mul_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(add_tensor->type == GGML_TYPE_F32);
    GGML_ASSERT(eps >= 0.0f);

    const int64_t ne00 = rms_norm_src->ne[0];
    const int64_t ne01 = rms_norm_src->ne[1];
    const int64_t ne02 = rms_norm_src->ne[2];
    const int64_t ne03 = rms_norm_src->ne[3];

    const size_t ts0 = ggml_type_size(rms_norm_src->type);
    GGML_ASSERT(rms_norm_src->nb[0] == ts0);
    const int64_t s00 = rms_norm_src->nb[0] / ts0;
    const int64_t s01 = rms_norm_src->nb[1] / ts0;
    const int64_t s02 = rms_norm_src->nb[2] / ts0;
    const int64_t s03 = rms_norm_src->nb[3] / ts0;

    const size_t tdst = ggml_type_size(out_tensor->type);
    GGML_ASSERT(out_tensor->nb[0] == tdst);
    const int64_t d00 = out_tensor->nb[0] / tdst;
    const int64_t d01 = out_tensor->nb[1] / tdst;
    const int64_t d02 = out_tensor->nb[2] / tdst;
    const int64_t d03 = out_tensor->nb[3] / tdst;

    const size_t ts_mul = ggml_type_size(mul_src->type);
    GGML_ASSERT(mul_src->nb[0] == ts_mul);
    const int64_t mul_s01 = mul_src->nb[1] / ts_mul;
    const int64_t mul_s02 = mul_src->nb[2] / ts_mul;
    const int64_t mul_s03 = mul_src->nb[3] / ts_mul;
    const int mul_nrows     = mul_src->ne[1];
    const int mul_nchannels = mul_src->ne[2];
    const int mul_nsamples  = mul_src->ne[3];

    const size_t ts_add = ggml_type_size(add_src->type);
    GGML_ASSERT(add_src->nb[0] == ts_add);
    const int64_t add_s01 = add_src->nb[1] / ts_add;
    const int64_t add_s02 = add_src->nb[2] / ts_add;
    const int64_t add_s03 = add_src->nb[3] / ts_add;
    const int add_nrows     = add_src->ne[1];
    const int add_nchannels = add_src->ne[2];
    const int add_nsamples  = add_src->ne[3];

    rms_norm_mul_add_f32_sycl(src0_dd, mul_dd, add_dd, dst_dd, ne00, ne01, ne02, ne03,
        s00, s01, s02, s03, d00, d01, d02, d03,
        mul_s01, mul_s02, mul_s03, mul_nrows, mul_nchannels, mul_nsamples,
        add_s01, add_s02, add_s03, add_nrows, add_nchannels, add_nsamples, eps, main_stream, ctx.device, out_scale_dd);
}

// ADD(a, b) -> RMS_NORM -> MUL(w) in one launch. The sum (read by a later residual add) and
// normed * w are written after a barrier, as mul->data may alias a.
template <int Q8_MODE = 0>
static void add_rms_norm_mul_f32(const float *            a,
                                 const float *            b,
                                 float *                  sum,
                                 const float *            mul,
                                 float *                  dst,
                                 const int                ncols,
                                 const float              eps,
                                 const sycl::nd_item<3> & item_ct1,
                                 float *                  s_sum,
                                 const int                block_size,
                                 void *                   q8_out = nullptr,
                                 const int                kx_padded = 0) {
    const int    row = item_ct1.get_group(2);
    const size_t off = (size_t) row * ncols;
    const int    tid = item_ct1.get_local_id(2);
    const int    n4  = ncols / 4;

    const sycl::float4 * a4 = reinterpret_cast<const sycl::float4 *>(a + off);
    const sycl::float4 * b4 = reinterpret_cast<const sycl::float4 *>(b + off);

    sycl::float4 v[2];
    float        tmp = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            const sycl::float4 va = a4[i];
            const sycl::float4 vb = b4[i];
            v[k]                  = va + vb;
            tmp += sycl::dot(v[k], v[k]);
        }
    }

    const int nwarps = block_size / WARP_SIZE;
    tmp              = warp_reduce_sum(tmp, item_ct1);
    if (block_size > WARP_SIZE) {
        const auto sub_group = item_ct1.get_sub_group();
        if (sub_group.get_local_linear_id() == 0) {
            s_sum[sub_group.get_group_linear_id()] = tmp;
        }
        item_ct1.barrier(sycl::access::fence_space::local_space);
        const size_t nreduce = ceil_div(nwarps, WARP_SIZE);
        tmp                  = 0.0f;
        for (size_t i = 0; i < nreduce; i += 1) {
            tmp += s_sum[sub_group.get_local_linear_id() + i * WARP_SIZE];
        }
        tmp = warp_reduce_sum(tmp, item_ct1);
    }

    const float mean  = tmp / ncols;
    const float scale = sycl::rsqrt(mean + eps);

    sycl::float4 *       s4 = reinterpret_cast<sycl::float4 *>(sum + off);
    sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst + off);
    const sycl::float4 * m4 = reinterpret_cast<const sycl::float4 *>(mul);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            const sycl::float4 m = m4[i];
            const sycl::float4 u = scale * v[k] * m;
            s4[i]                = v[k];
            d4[i]                = u;
            if constexpr (Q8_MODE == 1) {
                rms_norm_write_q8_1_float4<false>(u, q8_out, row, ncols, kx_padded, i, item_ct1);
            } else if constexpr (Q8_MODE == 2) {
                rms_norm_write_q8_1_float4<true>(u, q8_out, row, ncols, kx_padded, i, item_ct1);
            }
        }
    }
}

template <int Q8_MODE = 0>
static void add_rms_norm_mul_f32_sycl(const float * a,
                                      const float * b,
                                      float *       sum,
                                      const float * mul,
                                      float *       dst,
                                      const int     ncols,
                                      const int     nrows,
                                      const float   eps,
                                      queue_ptr     stream,
                                      int           device,
                                      void *        q8_out = nullptr,
                                      const int     kx_padded = 0) {
    const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
    GGML_ASSERT(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
    const sycl::range<3> global_dims(1, 1, nrows);
    const sycl::range<3> block_dims(1, 1, work_group_size);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(2 * (work_group_size / WARP_SIZE)), cgh);
        cgh.parallel_for(sycl::nd_range<3>(global_dims * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             add_rms_norm_mul_f32<Q8_MODE>(a, b, sum, mul, dst, ncols, eps, item_ct1, get_pointer(s_sum),
                                                           work_group_size, q8_out, kx_padded);
                         });
    });
}

bool ggml_sycl_op_add_rms_norm_fused(ggml_backend_sycl_context & ctx,
                                     ggml_tensor *               add,
                                     ggml_tensor *               rms,
                                     ggml_tensor *               mul,
                                     const ggml_sycl_q8_1_emit_spec * q8_spec,
                                     bool *                      q8_emitted) {
    ggml_tensor * a     = add->src[0];
    ggml_tensor * b     = add->src[1];
    ggml_tensor * w     = mul->src[0] == rms ? mul->src[1] : mul->src[0];
    const int64_t ncols = add->ne[0];
    const int     wg    = ggml_sycl_info().max_work_group_sizes[ctx.device];
    // whole rows of float4, at most two per work-item, from 16-byte aligned contiguous tensors
    if (add->ne[2] != 1 || add->ne[3] != 1 || ncols < 1024 || ncols % 4 != 0 || ncols > 8 * (int64_t) wg ||
        w->ne[1] != 1) {
        return false;
    }
    for (const ggml_tensor * t : { a, b, add, mul, w }) {
        if (!ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    float eps = 0.0f;
    memcpy(&eps, rms->op_params, sizeof(float));
    if (!(eps >= 0.0f)) {
        return false;
    }
    if (q8_emitted) {
        *q8_emitted = false;
    }
    if (q8_spec != nullptr && q8_spec->buf != nullptr && (q8_spec->slot_idx == 0 || q8_spec->slot_idx == 1) &&
        ncols == q8_spec->kx && add->ne[1] == q8_spec->nrows &&
        ncols % 64 == 0 && (ncols / 4) % WARP_SIZE == 0 && (q8_spec->kx_padded % QK8_1) == 0) {
        if (q8_spec->slot_idx == 1) {
            add_rms_norm_mul_f32_sycl<2>((const float *) a->data, (const float *) b->data, (float *) add->data,
                                         (const float *) w->data, (float *) mul->data, (int) ncols, (int) add->ne[1], eps,
                                         ctx.stream(), ctx.device, q8_spec->buf, (int) q8_spec->kx_padded);
        } else {
            add_rms_norm_mul_f32_sycl<1>((const float *) a->data, (const float *) b->data, (float *) add->data,
                                         (const float *) w->data, (float *) mul->data, (int) ncols, (int) add->ne[1], eps,
                                         ctx.stream(), ctx.device, q8_spec->buf, (int) q8_spec->kx_padded);
        }
        if (q8_emitted) {
            *q8_emitted = true;
        }
        return true;
    }
    add_rms_norm_mul_f32_sycl<0>((const float *) a->data, (const float *) b->data, (float *) add->data,
                                 (const float *) w->data, (float *) mul->data, (int) ncols, (int) add->ne[1], eps,
                                 ctx.stream(), ctx.device);
    return true;
}

void ggml_sycl_op_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32); // dz
    GGML_ASSERT(dst->src[1]->type == GGML_TYPE_F32); // x
    GGML_ASSERT(dst->type         == GGML_TYPE_F32);

    float eps = 1e-5f;
    std::memcpy(&eps, dst->op_params, sizeof(float));
    if (!(eps > 0.0f) || !std::isfinite(eps)) eps = 1e-5f;

    const float * g_base  = static_cast<const float *>(dst->src[0]->data); // dz
    const float * x_base  = static_cast<const float *>(dst->src[1]->data); // x
          float * dx_base = static_cast<      float *>(dst->data);

    const int64_t D  = dst->ne[0];
    const int64_t n1 = dst->ne[1], n2 = dst->ne[2], n3 = dst->ne[3]; (void) n3;
    const int64_t N  = ggml_nrows(dst);
    if (D == 0 || N == 0) return;

    const ggml_tensor *G = dst->src[0];
    const ggml_tensor *X = dst->src[1];
    const int ts = (int) ggml_type_size(X->type);
    GGML_ASSERT((size_t) X->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) G->nb[0]   == (size_t) ts);
    GGML_ASSERT((size_t) dst->nb[0] == (size_t) ts);

    const int64_t xs1 = X->nb[1] / ts, xs2 = X->nb[2] / ts, xs3 = X->nb[3] / ts;
    const int64_t gs1 = G->nb[1] / ts, gs2 = G->nb[2] / ts, gs3 = G->nb[3] / ts;
    const int64_t ds1 = dst->nb[1] / ts, ds2 = dst->nb[2] / ts, ds3 = dst->nb[3] / ts;

    dpct::queue_ptr q = ctx.stream();

    // work-group size: multiple of WARP_SIZE, capped by device and 256, and not larger than D
    const int device_max_wg = ggml_sycl_info().max_work_group_sizes[ctx.device];
    auto roundup = [](int v, int m) { return ((v + m - 1) / m) * m; };
    int wg_cap = 256;
    if (device_max_wg > 0) wg_cap = std::min(wg_cap, device_max_wg);
    int WG = std::max(WARP_SIZE, std::min(roundup((int)std::min<int64_t>(D, wg_cap), WARP_SIZE), wg_cap));

    // FP32 path: per-thread compensated accumulation + hierarchical reduction
    q->submit([&](sycl::handler &cgh) {
        const int nwarps_loc = std::max(1, WG / WARP_SIZE);
        // store one partial value per warp (xx and xg) for cross-warp reduction
        auto l_xx   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);
        auto l_xg   = sycl::local_accessor<sycl::float2, 1>(sycl::range<1>(nwarps_loc), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(1, 1, N) * sycl::range<3>(1, 1, WG),
                              sycl::range<3>(1, 1, WG)),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row = item_ct1.get_group(2);
                const int tid = item_ct1.get_local_id(2);

                const int64_t i1 = row % n1;
                const int64_t i2 = (row / n1) % n2;
                const int64_t i3 = row / (n1 * n2);

                const float *__restrict x_row = x_base + i3 * xs3 + i2 * xs2 + i1 * xs1;
                const float *__restrict g_row = g_base + i3 * gs3 + i2 * gs2 + i1 * gs1;
                float *__restrict d_row       = dx_base + i3 * ds3 + i2 * ds2 + i1 * ds1;

                // per-thread accumulation (compensated by default)
                float sum_xx = 0.f, sum_xg = 0.f;
#ifndef GGML_SYCL_RMS_BACK_FAST
                float c_xx = 0.f, c_xg = 0.f;
#endif
                for (int64_t col = tid; col < D; col += WG) {
                    const float xv = x_row[col];
                    const float gv = g_row[col];
#ifdef GGML_SYCL_RMS_BACK_FAST
                    sum_xx += xv * xv;
                    sum_xg += xv * gv;
#else
                    float y1 = xv * xv - c_xx;
                    float t1 = sum_xx + y1;
                    c_xx = (t1 - sum_xx) - y1;
                    sum_xx = t1;

                    float y2 = xv * gv - c_xg;
                    float t2 = sum_xg + y2;
                    c_xg = (t2 - sum_xg) - y2;
                    sum_xg = t2;
#endif
                }

                // warp-level reduction
                sycl::float2 xx = sycl::float2(sum_xx,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xx
#else
                    0.f
#endif
                );
                sycl::float2 xg = sycl::float2(sum_xg,
#ifndef GGML_SYCL_RMS_BACK_FAST
                    c_xg
#else
                    0.f
#endif
                );
                xx = warp_reduce_sum(xx, item_ct1);
                xg = warp_reduce_sum(xg, item_ct1);

                // cross-warp reduction using local memory (single barrier)
                const auto sub_group = item_ct1.get_sub_group();
                const auto sg_id     = sub_group.get_group_linear_id();
                const auto wi_in_sg  = sub_group.get_local_linear_id();
                const int nthreads   = item_ct1.get_local_range(2);
                const int nwarps     = nthreads / WARP_SIZE;

                sycl::float2 xx_total = xx;
                sycl::float2 xg_total = xg;
                if (nwarps > 1) {
                    if (wi_in_sg == 0) {
                        l_xx[sg_id] = xx;
                        l_xg[sg_id] = xg;
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);

                    if (sg_id == 0) {
                        const unsigned wi_u = wi_in_sg;
                        sycl::float2 xx_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xx[wi_u] : sycl::float2(0.f, 0.f);
                        sycl::float2 xg_first = (wi_u < static_cast<unsigned>(nwarps)) ? l_xg[wi_u] : sycl::float2(0.f, 0.f);
                        xx_total = warp_reduce_sum(xx_first, item_ct1);
                        xg_total = warp_reduce_sum(xg_first, item_ct1);
                    } else {
                        // other subgroups keep their local totals; they'll be ignored
                        xx_total = xx;
                        xg_total = xg;
                    }
                    // ensure all threads see the first-subgroup result via broadcast below
                }

                // compute inv_r and coeff once per row and broadcast to the whole work-group
                float inv_r = 0.f;
                float coeff = 0.f;
                if (tid == 0) {
                    const float sum_xx_f  = xx_total.x() + xx_total.y();
                    const float sum_xdz_f = xg_total.x() + xg_total.y();
                    const float mean_eps  = sum_xx_f / (float) D + eps;
                    const float sum_eps   = sum_xx_f + eps * (float) D;
                    inv_r = sycl::rsqrt(mean_eps);
                    coeff = -sum_xdz_f / sum_eps;
                }
                inv_r = sycl::group_broadcast(item_ct1.get_group(), inv_r);
                coeff = sycl::group_broadcast(item_ct1.get_group(), coeff);

                for (int64_t col = tid; col < D; col += WG) {
                    d_row[col] = (g_row[col] + coeff * x_row[col]) * inv_r;
                }
            });
    });

}

void ggml_sycl_op_l2_norm(ggml_backend_sycl_context& ctx, ggml_tensor* dst) {
    const ggml_tensor * src0 = dst->src[0];
    const float * src0_d = (const float *) src0->data;
    float * dst_d = (float *) dst->data;
    dpct::queue_ptr     stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);

    GGML_TENSOR_UNARY_OP_LOCALS;

    float eps;
    memcpy(&eps, dst->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    const size_t ts0 = ggml_type_size(src0->type);
    const size_t tdst = ggml_type_size(dst->type);
    GGML_ASSERT(nb00 % ts0 == 0 && nb01 % ts0 == 0 && nb02 % ts0 == 0 && nb03 % ts0 == 0);
    GGML_ASSERT(nb0 % tdst == 0 && nb1 % tdst == 0 && nb2 % tdst == 0 && nb3 % tdst == 0);
    const int64_t ss0 = nb00 / ts0;
    const int64_t ss1 = nb01 / ts0;
    const int64_t ss2 = nb02 / ts0;
    const int64_t ss3 = nb03 / ts0;
    const int64_t ds0 = nb0 / tdst;
    const int64_t ds1 = nb1 / tdst;
    const int64_t ds2 = nb2 / tdst;
    const int64_t ds3 = nb3 / tdst;

    /*support both WARP_SIZE or WARP_32_SIZE in code
      choose by hardware for better performance
    */
    l2_norm_f32_sycl<WARP_SIZE>(src0_d, dst_d, ne00, ne01, ne02, ne03,
            ss0, ss1, ss2, ss3, ds0, ds1, ds2, ds3, eps, stream, ctx.device);
}

template <int warp_size, bool HAS_MUL>
static void l2_norm_scale_f32(const float * x, const float * w, const float * tau, float * dst, const int ncols,
                              const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
                              const int64_t ws0, const int64_t ws1, const int64_t ws2, const int64_t ws3,
                              const int64_t w_ne0, const int64_t w_ne1, const int64_t w_ne2, const int64_t w_ne3,
                              const int64_t ts2, const int64_t t_ne2,
                              const int64_t ds0, const int64_t ds1, const int64_t ds2, const int64_t ds3,
                              const float eps, const float out_scale,
                              const sycl::nd_item<3> & item_ct1, float * s_sum, const int block_size) {
    const int row     = item_ct1.get_group(2);
    const int channel = item_ct1.get_group(1);
    const int sample  = item_ct1.get_group(0);
    const int tid     = item_ct1.get_local_id(2);

    x   += sample * ss3 + channel * ss2 + row * ss1;
    dst += sample * ds3 + channel * ds2 + row * ds1;
    const float * wp = nullptr;
    if constexpr (HAS_MUL) {
        wp = w + (sample % w_ne3) * ws3 + (channel % w_ne2) * ws2 + (row % w_ne1) * ws1;
    }

    float tmp = 0.0f;
    for (int col = tid; col < ncols; col += block_size) {
        float xi = x[col * ss0];
        if constexpr (HAS_MUL) {
            const float wi = (w_ne0 == ncols) ? wp[col * ws0] : wp[(col % w_ne0) * ws0];
            xi *= wi;
        }
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, warp_size>(tmp, s_sum, block_size);
    const float t_mul = (tau != nullptr) ? tau[(channel % t_ne2) * ts2] : 1.0f;
    const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps)) * out_scale * t_mul;

    for (int col = tid; col < ncols; col += block_size) {
        float xi = x[col * ss0];
        if constexpr (HAS_MUL) {
            const float wi = (w_ne0 == ncols) ? wp[col * ws0] : wp[(col % w_ne0) * ws0];
            xi *= wi;
        }
        dst[col * ds0] = scale * xi;
    }
}

template <int warp_size, bool HAS_MUL>
static void l2_norm_scale_f32_sycl(const float * x, const float * w, const float * tau, float * dst,
                                   const int ncols, const int nrows, const int nchannels, const int nsamples,
                                   const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
                                   const int64_t ws0, const int64_t ws1, const int64_t ws2, const int64_t ws3,
                                   const int64_t w_ne0, const int64_t w_ne1, const int64_t w_ne2, const int64_t w_ne3,
                                   const int64_t ts2, const int64_t t_ne2,
                                   const int64_t ds0, const int64_t ds1, const int64_t ds2, const int64_t ds3,
                                   const float eps, const float out_scale, queue_ptr stream, int device) {
    const dpct::dim3 blocks_num(nrows, nchannels, nsamples);
    if (ncols < 1024) {
        const dpct::dim3 block_dims(warp_size, 1, 1);
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_scale_f32<warp_size, HAS_MUL>(
                        x, w, tau, dst, ncols, ss0, ss1, ss2, ss3, ws0, ws1, ws2, ws3,
                        w_ne0, w_ne1, w_ne2, w_ne3, ts2, t_ne2, ds0, ds1, ds2, ds3,
                        eps, out_scale, item_ct1, nullptr, warp_size);
                });
        });
    } else {
        const int            work_group_size = ggml_sycl_info().max_work_group_sizes[device];
        const sycl::range<3> block_dims(1, 1, work_group_size);
        const int            nwarps = std::max(1, work_group_size / warp_size);
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> s_sum(sycl::range<1>(nwarps), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(blocks_num * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                    l2_norm_scale_f32<warp_size, HAS_MUL>(
                        x, w, tau, dst, ncols, ss0, ss1, ss2, ss3, ws0, ws1, ws2, ws3,
                        w_ne0, w_ne1, w_ne2, w_ne3, ts2, t_ne2, ds0, ds1, ds2, ds3,
                        eps, out_scale, item_ct1, get_pointer(s_sum), work_group_size);
                });
        });
    }
}

template <int warp_size, typename D>
static void l2_norm_scale_set_rows_f32_sycl(
        const float * x, D * dst, const int64_t * row_indices, const int64_t set_rows_stride,
        const int ncols, const int nrows, const int nchannels,
        const int64_t ss0, const int64_t ss1, const int64_t ss2,
        const float eps, const float out_scale, queue_ptr stream) {
    const dpct::dim3 blocks_num(nrows, nchannels, 1);
    const dpct::dim3 block_dims(warp_size, 1, 1);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(blocks_num * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                const int row     = item_ct1.get_group(2);
                const int channel = item_ct1.get_group(1);
                const int tid     = item_ct1.get_local_id(2);
                const float * xp  = x + (int64_t) channel * ss2 + (int64_t) row * ss1;
                float tmp = 0.0f;
                for (int col = tid; col < ncols; col += warp_size) {
                    const float xi = xp[col * ss0];
                    tmp += xi * xi;
                }
                tmp = sycl::reduce_over_group(item_ct1.get_sub_group(), tmp, sycl::plus<float>());
                const float scale = sycl::rsqrt(sycl::fmax(tmp, eps * eps)) * out_scale;
                D * dstc = dst + row_indices[channel] * set_rows_stride + (int64_t) row * ncols;
                for (int col = tid; col < ncols; col += warp_size) {
                    dstc[col] = static_cast<D>(scale * xp[col * ss0]);
                }
            });
    });
}

void ggml_sycl_op_l2_norm_scale_set_rows_fused(ggml_backend_sycl_context & ctx, ggml_tensor * l2_node,
                                               ggml_tensor * scale_node, ggml_tensor * set_rows) {
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const ggml_tensor * src0 = l2_node->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && l2_node->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[3] == 1 && src0->ne[0] < 1024);
    float eps = 0.0f, out_scale = 1.0f;
    memcpy(&eps, l2_node->op_params, sizeof(float));
    memcpy(&out_scale, scale_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    constexpr size_t fs = sizeof(float);
    const int64_t * row_indices     = static_cast<const int64_t *>(set_rows->src[1]->data);
    const int64_t   set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    if (set_rows->type == GGML_TYPE_F16) {
        l2_norm_scale_set_rows_f32_sycl<WARP_SIZE, sycl::half>(
            static_cast<const float *>(src0->data), static_cast<sycl::half *>(set_rows->data),
            row_indices, set_rows_stride, (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2],
            src0->nb[0] / fs, src0->nb[1] / fs, src0->nb[2] / fs, eps, out_scale, ctx.stream());
    } else if (set_rows->type == GGML_TYPE_F32) {
        l2_norm_scale_set_rows_f32_sycl<WARP_SIZE, float>(
            static_cast<const float *>(src0->data), static_cast<float *>(set_rows->data),
            row_indices, set_rows_stride, (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2],
            src0->nb[0] / fs, src0->nb[1] / fs, src0->nb[2] / fs, eps, out_scale, ctx.stream());
    } else {
        GGML_ABORT("l2_norm_scale_set_rows_fused: unsupported set_rows type");
    }
}

template <int warp_size, typename D>
static void rms_norm_set_rows_f32_sycl(
        const float * x, D * dst, const int64_t * row_indices, const int64_t set_rows_stride,
        const int ncols, const int nrows, const int nchannels,
        const int64_t ss0, const int64_t ss1, const int64_t ss2,
        const float eps, queue_ptr stream) {
    const dpct::dim3 blocks_num(nrows, nchannels, 1);
    const dpct::dim3 block_dims(warp_size, 1, 1);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(blocks_num * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(warp_size)]] {
                const int row     = item_ct1.get_group(2);
                const int channel = item_ct1.get_group(1);
                const int tid     = item_ct1.get_local_id(2);
                const float * xp  = x + (int64_t) channel * ss2 + (int64_t) row * ss1;
                float tmp = 0.0f;
                for (int col = tid; col < ncols; col += warp_size) {
                    const float xi = xp[col * ss0];
                    tmp += xi * xi;
                }
                tmp = sycl::reduce_over_group(item_ct1.get_sub_group(), tmp, sycl::plus<float>());
                const float scale = sycl::rsqrt(tmp / (float) ncols + eps);
                D * dstc = dst + row_indices[channel] * set_rows_stride + (int64_t) row * ncols;
                for (int col = tid; col < ncols; col += warp_size) {
                    dstc[col] = static_cast<D>(scale * xp[col * ss0]);
                }
            });
    });
}

void ggml_sycl_op_rms_norm_set_rows_fused(ggml_backend_sycl_context & ctx, ggml_tensor * rms_node,
                                          ggml_tensor * set_rows) {
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const ggml_tensor * src0 = rms_node->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && rms_node->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[3] == 1 && src0->ne[0] < 1024);
    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    constexpr size_t fs = sizeof(float);
    const int64_t * row_indices     = static_cast<const int64_t *>(set_rows->src[1]->data);
    const int64_t   set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    if (set_rows->type == GGML_TYPE_F16) {
        rms_norm_set_rows_f32_sycl<WARP_SIZE, sycl::half>(
            static_cast<const float *>(src0->data), static_cast<sycl::half *>(set_rows->data),
            row_indices, set_rows_stride, (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2],
            src0->nb[0] / fs, src0->nb[1] / fs, src0->nb[2] / fs, eps, ctx.stream());
    } else if (set_rows->type == GGML_TYPE_F32) {
        rms_norm_set_rows_f32_sycl<WARP_SIZE, float>(
            static_cast<const float *>(src0->data), static_cast<float *>(set_rows->data),
            row_indices, set_rows_stride, (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2],
            src0->nb[0] / fs, src0->nb[1] / fs, src0->nb[2] / fs, eps, ctx.stream());
    } else {
        GGML_ABORT("rms_norm_set_rows_fused: unsupported set_rows type");
    }
}

void ggml_sycl_op_l2_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * l2_node, ggml_tensor * scale_node) {
    const ggml_tensor * src0 = l2_node->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32 && l2_node->type == GGML_TYPE_F32 && scale_node->type == GGML_TYPE_F32);
    float eps = 0.0f, out_scale = 1.0f;
    memcpy(&eps, l2_node->op_params, sizeof(float));
    memcpy(&out_scale, scale_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    constexpr size_t fs = sizeof(float);
    l2_norm_scale_f32_sycl<WARP_SIZE, false>(
        static_cast<const float *>(src0->data), nullptr, nullptr, static_cast<float *>(scale_node->data),
        (int) src0->ne[0], (int) src0->ne[1], (int) src0->ne[2], (int) src0->ne[3],
        src0->nb[0] / fs, src0->nb[1] / fs, src0->nb[2] / fs, src0->nb[3] / fs,
        0, 0, 0, 0, 1, 1, 1, 1, 0, 1,
        scale_node->nb[0] / fs, scale_node->nb[1] / fs, scale_node->nb[2] / fs, scale_node->nb[3] / fs,
        eps, out_scale, ctx.stream(), ctx.device);
}

void ggml_sycl_op_mul_l2_norm_scale_fused(ggml_backend_sycl_context & ctx, ggml_tensor * mul_node,
                                          ggml_tensor * l2_node, ggml_tensor * scale_node,
                                          ggml_tensor * post_mul_node) {
    const ggml_tensor * x = ggml_are_same_shape(mul_node->src[0], mul_node) ? mul_node->src[0] : mul_node->src[1];
    const ggml_tensor * w = (x == mul_node->src[0]) ? mul_node->src[1] : mul_node->src[0];
    ggml_tensor * out = post_mul_node ? post_mul_node : scale_node;
    const ggml_tensor * tau = nullptr;
    if (post_mul_node != nullptr) {
        tau = (post_mul_node->src[0] == scale_node) ? post_mul_node->src[1] : post_mul_node->src[0];
    }
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && out->type == GGML_TYPE_F32);
    float eps = 0.0f, out_scale = 1.0f;
    memcpy(&eps, l2_node->op_params, sizeof(float));
    memcpy(&out_scale, scale_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    constexpr size_t fs = sizeof(float);
    l2_norm_scale_f32_sycl<WARP_SIZE, true>(
        static_cast<const float *>(x->data), static_cast<const float *>(w->data),
        tau ? static_cast<const float *>(tau->data) : nullptr, static_cast<float *>(out->data),
        (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3],
        x->nb[0] / fs, x->nb[1] / fs, x->nb[2] / fs, x->nb[3] / fs,
        w->nb[0] / fs, w->nb[1] / fs, w->nb[2] / fs, w->nb[3] / fs,
        w->ne[0], w->ne[1], w->ne[2], w->ne[3],
        tau ? (int64_t) (tau->nb[2] / fs) : 0, tau ? tau->ne[2] : 1,
        out->nb[0] / fs, out->nb[1] / fs, out->nb[2] / fs, out->nb[3] / fs,
        eps, out_scale, ctx.stream(), ctx.device);
}

// nodes[0..count) are independent, same-shape, same-eps, same-nb L2_NORM ops validated
// by the caller; requires ncols < 1024 (the warp reduction path).
void ggml_sycl_l2_norm_batch(ggml_backend_sycl_context & ctx, ggml_tensor ** nodes, int count) {
    const ggml_tensor * s0 = nodes[0]->src[0];
    const int ncols       = (int) s0->ne[0];
    const int nrows_total = (int) ggml_nrows(s0);
    float eps;
    memcpy(&eps, nodes[0]->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);

    l2_batch_ptrs p{};
    for (int t = 0; t < count; ++t) {
        p.src[t] = (const float *) nodes[t]->src[0]->data;
        p.dst[t] = (float *) nodes[t]->data;
    }

    const ggml_tensor * d0 = nodes[0];
    const size_t        ts = ggml_type_size(GGML_TYPE_F32);
    l2_batch_strides    st{};
    st.ne1 = (int) s0->ne[1];
    st.ne2 = (int) s0->ne[2];
    st.ss0 = s0->nb[0] / ts; st.ss1 = s0->nb[1] / ts; st.ss2 = s0->nb[2] / ts; st.ss3 = s0->nb[3] / ts;
    st.ds0 = d0->nb[0] / ts; st.ds1 = d0->nb[1] / ts; st.ds2 = d0->nb[2] / ts; st.ds3 = d0->nb[3] / ts;

    l2_norm_f32_batch_sycl<WARP_SIZE>(p, st, count, ncols, nrows_total, eps, ctx.stream());
}

// Fused GDN post-norm: dst = rms_norm(x, eps) * w * silu(z).
// Fast path: 16-lane sub-group per row with float4 loads/stores (zero SLM barrier) for ncols <= 512 && ncols % 4 == 0.
template <bool USE_SIGMOID>
static void rms_norm_mul_silu_f32_sycl(
        const float * x, const float * w, const float * z, float * dst,
        int ncols, int nrows, int nchannels, int nsamples,
        int64_t xs1, int64_t xs2, int64_t xs3,
        int64_t ws1, int64_t ws2, int64_t ws3, int w_ne1, int w_ne2, int w_ne3,
        int64_t zs1, int64_t zs2, int64_t zs3,
        int64_t ds1, int64_t ds2, int64_t ds3,
        float eps, dpct::queue_ptr stream) {
    const int64_t total_rows = (int64_t) nrows * nchannels * nsamples;
    if (total_rows == 0 || ncols == 0) {
        return;
    }

    const bool can_vec4 = (ncols % 4 == 0) &&
                          ((uintptr_t) x % 16 == 0) && ((uintptr_t) w % 16 == 0) &&
                          ((uintptr_t) z % 16 == 0) && ((uintptr_t) dst % 16 == 0) &&
                          (xs1 % 4 == 0) && (xs2 % 4 == 0) && (xs3 % 4 == 0) &&
                          (ws1 % 4 == 0) && (ws2 % 4 == 0) && (ws3 % 4 == 0) &&
                          (zs1 % 4 == 0) && (zs2 % 4 == 0) && (zs3 % 4 == 0) &&
                          (ds1 % 4 == 0) && (ds2 % 4 == 0) && (ds3 % 4 == 0);

    if (can_vec4 && ncols <= 512) {
        // 16-lane sub-group per row, 8 rows per 128-thread work-group.
        constexpr int SG = 16;
        constexpr int ROWS_PER_WG = 8;
        constexpr int WG = SG * ROWS_PER_WG;
        const int64_t nwg = (total_rows + ROWS_PER_WG - 1) / ROWS_PER_WG;
        const int ncols4 = ncols / 4;
        const int64_t xs1_4 = xs1 / 4, xs2_4 = xs2 / 4, xs3_4 = xs3 / 4;
        const int64_t ws1_4 = ws1 / 4, ws2_4 = ws2 / 4, ws3_4 = ws3 / 4;
        const int64_t zs1_4 = zs1 / 4, zs2_4 = zs2 / 4, zs3_4 = zs3 / 4;
        const int64_t ds1_4 = ds1 / 4, ds2_4 = ds2 / 4, ds3_4 = ds3 / 4;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nwg * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int tid  = (int) it.get_local_id(0);
                const int sgid = tid / SG;
                const int lane = tid % SG;
                const int64_t row_id = (int64_t) it.get_group(0) * ROWS_PER_WG + sgid;
                if (row_id >= total_rows) {
                    return;
                }
                const int64_t r  = row_id % nrows;
                const int64_t rc = row_id / nrows;
                const int64_t c  = rc % nchannels;
                const int64_t s  = rc / nchannels;

                const sycl::float4 * x4 = (const sycl::float4 *) x + s * xs3_4 + c * xs2_4 + r * xs1_4;
                const sycl::float4 * w4 = (const sycl::float4 *) w + (s % w_ne3) * ws3_4 + (c % w_ne2) * ws2_4 + (r % w_ne1) * ws1_4;
                const sycl::float4 * z4 = (const sycl::float4 *) z + s * zs3_4 + c * zs2_4 + r * zs1_4;
                sycl::float4 *       d4 = (sycl::float4 *) dst + s * ds3_4 + c * ds2_4 + r * ds1_4;

                // Up to 512 / 4 / 16 = 8 float4s per lane.
                sycl::float4 xv[8];
                float tmp = 0.0f;
                int k = 0;
                for (int i = lane; i < ncols4; i += SG, ++k) {
                    const sycl::float4 v = x4[i];
                    xv[k] = v;
                    tmp += v.x() * v.x() + v.y() * v.y() + v.z() * v.z() + v.w() * v.w();
                }
                const float mean  = sycl::reduce_over_group(it.get_sub_group(), tmp, sycl::plus<>()) / (float) ncols;
                const float scale = sycl::rsqrt(mean + eps);

                k = 0;
                for (int i = lane; i < ncols4; i += SG, ++k) {
                    const sycl::float4 wv = w4[i];
                    const sycl::float4 zv = z4[i];
                    const sycl::float4 sv = USE_SIGMOID
                        ? sycl::float4(
                            1.0f / (1.0f + sycl::exp(-zv.x())),
                            1.0f / (1.0f + sycl::exp(-zv.y())),
                            1.0f / (1.0f + sycl::exp(-zv.z())),
                            1.0f / (1.0f + sycl::exp(-zv.w())))
                        : sycl::float4(
                            zv.x() / (1.0f + sycl::exp(-zv.x())),
                            zv.y() / (1.0f + sycl::exp(-zv.y())),
                            zv.z() / (1.0f + sycl::exp(-zv.z())),
                            zv.w() / (1.0f + sycl::exp(-zv.w())));
                    d4[i] = xv[k] * scale * wv * sv;
                }
            });
        return;
    }

    // General fallback: 1 work-group of 256 threads per row.
    constexpr int WG = 256;
    constexpr int SG = 16;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(WG / SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) total_rows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int64_t row_id = (int64_t) it.get_group(0);
                const int tid  = (int) it.get_local_id(0);
                const int sgid = tid / SG;
                const int lane = tid % SG;
                auto      sg   = it.get_sub_group();

                const int64_t r  = row_id % nrows;
                const int64_t rc = row_id / nrows;
                const int64_t c  = rc % nchannels;
                const int64_t s  = rc / nchannels;

                const float * xr = x + s * xs3 + c * xs2 + r * xs1;
                const float * wr = w + (s % w_ne3) * ws3 + (c % w_ne2) * ws2 + (r % w_ne1) * ws1;
                const float * zr = z + s * zs3 + c * zs2 + r * zs1;
                float *       dr = dst + s * ds3 + c * ds2 + r * ds1;

                float tmp = 0.0f;
                for (int i = tid; i < ncols; i += WG) {
                    const float xi = xr[i];
                    tmp += xi * xi;
                }
                const float sg_sum = sycl::reduce_over_group(sg, tmp, sycl::plus<>());
                if (lane == 0) {
                    s_sum[sgid] = sg_sum;
                }
                it.barrier(sycl::access::fence_space::local_space);
                float total = 0.0f;
                if (sgid == 0) {
                    const float v = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    total = sycl::reduce_over_group(sg, v, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(total / (float) ncols + eps);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float scale = s_sum[0];
                for (int i = tid; i < ncols; i += WG) {
                    const float zi = zr[i];
                    const float si = USE_SIGMOID ? (1.0f / (1.0f + sycl::exp(-zi))) : (zi / (1.0f + sycl::exp(-zi)));
                    dr[i] = xr[i] * scale * wr[i] * si;
                }
            });
    });
}

void ggml_sycl_op_rms_norm_mul_silu_fused(ggml_backend_sycl_context & ctx, ggml_tensor * rms_node,
                                          ggml_tensor * mul_w, ggml_tensor * silu_node, ggml_tensor * mul_out) {
    scope_op_debug_print scope_dbg_print(__func__, mul_out, /*num_src=*/2);
    const ggml_tensor * x = rms_node->src[0];
    const ggml_tensor * w = (mul_w->src[0] == rms_node) ? mul_w->src[1] : mul_w->src[0];
    const ggml_tensor * z = silu_node->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_node->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
                z->type == GGML_TYPE_F32 && mul_out->type == GGML_TYPE_F32);

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    constexpr size_t fs = sizeof(float);
    if (ggml_get_unary_op(silu_node) == GGML_UNARY_OP_SIGMOID) {
        rms_norm_mul_silu_f32_sycl<true>(
            static_cast<const float *>(x->data), static_cast<const float *>(w->data),
            static_cast<const float *>(z->data), static_cast<float *>(mul_out->data),
            (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3],
            x->nb[1] / fs, x->nb[2] / fs, x->nb[3] / fs,
            w->nb[1] / fs, w->nb[2] / fs, w->nb[3] / fs, (int) w->ne[1], (int) w->ne[2], (int) w->ne[3],
            z->nb[1] / fs, z->nb[2] / fs, z->nb[3] / fs,
            mul_out->nb[1] / fs, mul_out->nb[2] / fs, mul_out->nb[3] / fs,
            eps, ctx.stream());
    } else {
        rms_norm_mul_silu_f32_sycl<false>(
            static_cast<const float *>(x->data), static_cast<const float *>(w->data),
            static_cast<const float *>(z->data), static_cast<float *>(mul_out->data),
            (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3],
            x->nb[1] / fs, x->nb[2] / fs, x->nb[3] / fs,
            w->nb[1] / fs, w->nb[2] / fs, w->nb[3] / fs, (int) w->ne[1], (int) w->ne[2], (int) w->ne[3],
            z->nb[1] / fs, z->nb[2] / fs, z->nb[3] / fs,
            mul_out->nb[1] / fs, mul_out->nb[2] / fs, mul_out->nb[3] / fs,
            eps, ctx.stream());
    }
}


// Triple-output fused RMS_NORM for Gemma-4 MoE layers:
// Reads attn_out once, computes rsqrt(mean(x^2)+eps) once, and writes:
//   d1 = rms(x) * w1  (ffn_norm_1)
//   d2 = rms(x) * w2  (ffn_norm_2)
//   d3 = rms(x) * s3 * w3  (router input)
void ggml_sycl_op_rms_norm_triple_fused(ggml_backend_sycl_context & ctx,
                                        ggml_tensor * rms1, ggml_tensor * mul1,
                                        ggml_tensor * mul2,
                                        ggml_tensor * scale3, ggml_tensor * mul3) {
    const ggml_tensor * x  = rms1->src[0];
    const ggml_tensor * w1 = (mul1->src[0] == rms1) ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * w2 = (mul2->src[0]->op == GGML_OP_RMS_NORM) ? mul2->src[1] : mul2->src[0];
    const ggml_tensor * w3 = (mul3->src[0] == scale3) ? mul3->src[1] : mul3->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms1->op_params, sizeof(float));
    float s3 = 1.0f;
    memcpy(&s3, scale3->op_params, sizeof(float));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const int     ncols = (int) x->ne[0];
    const int64_t nrows = ggml_nrows(x);
    if (nrows <= 0) {
        return;
    }

    const float * xp  = static_cast<const float *>(x->data);
    const float * w1p = static_cast<const float *>(w1->data);
    const float * w2p = static_cast<const float *>(w2->data);
    const float * w3p = static_cast<const float *>(w3->data);
    float *       d1p = static_cast<float *>(mul1->data);
    float *       d2p = static_cast<float *>(mul2->data);
    float *       d3p = static_cast<float *>(mul3->data);

    constexpr size_t fs = sizeof(float);
    const int64_t xs1  = x->nb[1] / fs;
    const int64_t d1s1 = mul1->nb[1] / fs;
    const int64_t d2s1 = mul2->nb[1] / fs;
    const int64_t d3s1 = mul3->nb[1] / fs;

    constexpr int WG   = 256;
    constexpr int SG   = 16;
    constexpr int N_SG = WG / SG;
    const bool vec4 = (ncols % 4 == 0) && (xs1 % 4 == 0) && (d1s1 % 4 == 0) && (d2s1 % 4 == 0) && (d3s1 % 4 == 0) &&
                      (((uintptr_t) xp & 15) == 0) && (((uintptr_t) w1p & 15) == 0) &&
                      (((uintptr_t) w2p & 15) == 0) && (((uintptr_t) w3p & 15) == 0) &&
                      (((uintptr_t) d1p & 15) == 0) && (((uintptr_t) d2p & 15) == 0) && (((uintptr_t) d3p & 15) == 0);

    ctx.stream()->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(N_SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                const int64_t row  = (int64_t) it.get_group(0);
                const int     tid  = (int) it.get_local_id(0);
                const int     sgid = tid / SG;
                const int     lane = tid % SG;
                auto          sg   = it.get_sub_group();

                const float * xr  = xp + row * xs1;
                float *       d1r = d1p + row * d1s1;
                float *       d2r = d2p + row * d2s1;
                float *       d3r = d3p + row * d3s1;

                float tmp = 0.0f;
                if (vec4) {
                    const sycl::float4 * x4 = reinterpret_cast<const sycl::float4 *>(xr);
                    const int n4 = ncols / 4;
                    for (int i = tid; i < n4; i += WG) {
                        const sycl::float4 v = x4[i];
                        tmp += sycl::dot(v, v);
                    }
                } else {
                    for (int i = tid; i < ncols; i += WG) {
                        const float v = xr[i];
                        tmp += v * v;
                    }
                }
                const float sg_sum = sycl::reduce_over_group(sg, tmp, sycl::plus<>());
                if (lane == 0) {
                    s_sum[sgid] = sg_sum;
                }
                it.barrier(sycl::access::fence_space::local_space);
                if (sgid == 0) {
                    const float v = (lane < N_SG) ? s_sum[lane] : 0.0f;
                    const float total = sycl::reduce_over_group(sg, v, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(total / (float) ncols + eps);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
                const float rms  = s_sum[0];
                const float rms3 = rms * s3;

                if (vec4) {
                    const sycl::float4 * x4  = reinterpret_cast<const sycl::float4 *>(xr);
                    const sycl::float4 * w14 = reinterpret_cast<const sycl::float4 *>(w1p);
                    const sycl::float4 * w24 = reinterpret_cast<const sycl::float4 *>(w2p);
                    const sycl::float4 * w34 = reinterpret_cast<const sycl::float4 *>(w3p);
                    sycl::float4 *       o14 = reinterpret_cast<sycl::float4 *>(d1r);
                    sycl::float4 *       o24 = reinterpret_cast<sycl::float4 *>(d2r);
                    sycl::float4 *       o34 = reinterpret_cast<sycl::float4 *>(d3r);
                    const int n4 = ncols / 4;
                    for (int i = tid; i < n4; i += WG) {
                        const sycl::float4 v  = x4[i];
                        const sycl::float4 vr = v * rms;
                        o14[i] = vr * w14[i];
                        o24[i] = vr * w24[i];
                        o34[i] = (v * rms3) * w34[i];
                    }
                } else {
                    for (int i = tid; i < ncols; i += WG) {
                        const float v  = xr[i];
                        const float vr = v * rms;
                        d1r[i] = vr * w1p[i];
                        d2r[i] = vr * w2p[i];
                        d3r[i] = (v * rms3) * w3p[i];
                    }
                }
            });
    });
}

// Fused Mamba2/GDP post-gate + per-head RMS norm + weight scale:
//   g = out * silu(z),  y = rms_norm(g, dim=v, eps) * w[head*v + i]
void ggml_sycl_op_silu_mul_rms_norm_mul_fused(
        ggml_backend_sycl_context & ctx,
        const ggml_tensor * out_t, const ggml_tensor * z_t,
        const ggml_tensor * w_t, ggml_tensor * dst_t,
        int64_t v, int64_t h, int64_t n_tokens, float eps) {
    scope_op_debug_print scope_dbg_print(__func__, dst_t, /*num_src=*/3);
    GGML_ASSERT(out_t->type == GGML_TYPE_F32 && z_t->type == GGML_TYPE_F32 &&
                w_t->type == GGML_TYPE_F32 && dst_t->type == GGML_TYPE_F32);

    const int64_t total_rows = h * n_tokens;
    if (total_rows == 0 || v == 0) {
        return;
    }

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const float * out_p = (const float *) out_t->data;
    const float * z_p   = (const float *) z_t->data;
    const float * w_p   = (const float *) w_t->data;
    float *       dst_p = (float *) dst_t->data;
    const bool    w_is_full = (ggml_nelements(w_t) == v * h);

    const bool can_vec4 = ((v & 3) == 0) &&
                          (((uintptr_t) out_p & 15) == 0) && (((uintptr_t) z_p & 15) == 0) &&
                          (((uintptr_t) w_p & 15) == 0) && (((uintptr_t) dst_p & 15) == 0);

    if (can_vec4 && v <= 512) {
        constexpr int SG = 16;
        constexpr int ROWS_PER_WG = 8;
        constexpr int WG = SG * ROWS_PER_WG;
        const int64_t v4 = v >> 2;
        const int64_t n_wgs = (total_rows + ROWS_PER_WG - 1) / ROWS_PER_WG;
        const sycl::float4 * out4 = (const sycl::float4 *) out_p;
        const sycl::float4 * z4   = (const sycl::float4 *) z_p;
        const sycl::float4 * w4   = (const sycl::float4 *) w_p;
        sycl::float4 *       dst4 = (sycl::float4 *) dst_p;
        const float inv_v = 1.0f / (float) v;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wgs * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int64_t row = (int64_t) it.get_group(0) * ROWS_PER_WG + sgid;
                if (row >= total_rows) {
                    return;
                }
                const int64_t head = row % h;
                const int64_t row_off = row * v4;
                const int64_t w_off   = w_is_full ? (head * v4) : 0;

                if (v4 == SG) {
                    // Exact 1 float4 per lane (v = 64): single register pass, zero SLM/barrier!
                    const sycl::float4 ov = out4[row_off + lane];
                    const sycl::float4 zv = z4[row_off + lane];
                    const sycl::float4 wv = w4[w_off + lane];
                    sycl::float4 gv;
                    gv.x() = ov.x() * (zv.x() / (1.0f + sycl::exp(-zv.x())));
                    gv.y() = ov.y() * (zv.y() / (1.0f + sycl::exp(-zv.y())));
                    gv.z() = ov.z() * (zv.z() / (1.0f + sycl::exp(-zv.z())));
                    gv.w() = ov.w() * (zv.w() / (1.0f + sycl::exp(-zv.w())));
                    const float ss_lane = gv.x()*gv.x() + gv.y()*gv.y() + gv.z()*gv.z() + gv.w()*gv.w();
                    const float ss = sycl::reduce_over_group(sg, ss_lane, sycl::plus<>());
                    const float scale = sycl::rsqrt(ss * inv_v + eps);
                    dst4[row_off + lane] = gv * (wv * scale);
                } else {
                    float ss_lane = 0.0f;
                    for (int64_t c = lane; c < v4; c += SG) {
                        const sycl::float4 ov = out4[row_off + c];
                        const sycl::float4 zv = z4[row_off + c];
                        const float gx = ov.x() * (zv.x() / (1.0f + sycl::exp(-zv.x())));
                        const float gy = ov.y() * (zv.y() / (1.0f + sycl::exp(-zv.y())));
                        const float gz = ov.z() * (zv.z() / (1.0f + sycl::exp(-zv.z())));
                        const float gw = ov.w() * (zv.w() / (1.0f + sycl::exp(-zv.w())));
                        ss_lane += gx*gx + gy*gy + gz*gz + gw*gw;
                    }
                    const float ss = sycl::reduce_over_group(sg, ss_lane, sycl::plus<>());
                    const float scale = sycl::rsqrt(ss * inv_v + eps);
                    for (int64_t c = lane; c < v4; c += SG) {
                        const sycl::float4 ov = out4[row_off + c];
                        const sycl::float4 zv = z4[row_off + c];
                        const sycl::float4 wv = w4[w_off + c];
                        sycl::float4 gv;
                        gv.x() = ov.x() * (zv.x() / (1.0f + sycl::exp(-zv.x())));
                        gv.y() = ov.y() * (zv.y() / (1.0f + sycl::exp(-zv.y())));
                        gv.z() = ov.z() * (zv.z() / (1.0f + sycl::exp(-zv.z())));
                        gv.w() = ov.w() * (zv.w() / (1.0f + sycl::exp(-zv.w())));
                        dst4[row_off + c] = gv * (wv * scale);
                    }
                }
            });
        return;
    }

    constexpr int WG = 256;
    constexpr int SG = 16;
    const float inv_v = 1.0f / (float) v;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(WG / SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) total_rows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int tid  = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int64_t row = (int64_t) it.get_group(0);
                const int64_t head = row % h;
                const float * orow = out_p + row * v;
                const float * zrow = z_p + row * v;
                const float * wrow = w_p + (w_is_full ? (head * v) : 0);
                float *       drow = dst_p + row * v;

                float tmp = 0.0f;
                for (int64_t c = tid; c < v; c += WG) {
                    const float z = zrow[c];
                    const float g = orow[c] * (z / (1.0f + sycl::exp(-z)));
                    tmp += g * g;
                }
                const float sg_sum = sycl::reduce_over_group(sg, tmp, sycl::plus<>());
                if (lane == 0) {
                    s_sum[sgid] = sg_sum;
                }
                sycl::group_barrier(it.get_group());
                if (sgid == 0) {
                    const float vv = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    const float tot = sycl::reduce_over_group(sg, vv, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(tot * inv_v + eps);
                    }
                }
                sycl::group_barrier(it.get_group());
                const float scale = s_sum[0];
                for (int64_t c = tid; c < v; c += WG) {
                    const float z = zrow[c];
                    const float g = orow[c] * (z / (1.0f + sycl::exp(-z)));
                    drow[c] = g * scale * wrow[c];
                }
            });
    });
}

// Fused wide-residual read + RMS norm + weight scale (1 or 2 reads on the same streams [K, D*T]).
// Fast path (K == 3, D % 4 == 0, 16-byte aligned, D <= 4096): float4 coalesced loads/stores + optional fused Q8_1 emit.
template <bool EMIT_Q8, bool Q8_SOA>
static void wide_res_read_norm_k3_vec4_sycl(
        const float * streams,
        const float * w1, const float * norm1, float * dst1,
        const float * w2, const float * norm2, float * dst2,
        void * q8_out, int kx_padded,
        int D, int T, float eps1, float eps2, dpct::queue_ptr stream) {
    constexpr int WG = 256;
    constexpr int SG = 16;
    constexpr int MAX_REG4 = 4; // covers D <= 4096
    const int n4 = D >> 2;
    const bool has_second = (w2 != nullptr);
    const float inv_d = 1.0f / (float) D;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>((WG / SG) * 2), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int tid  = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int tok  = (int) it.get_group(0);

                const float w10 = w1[0], w11 = w1[1], w12 = w1[2];
                const float w20 = has_second ? w2[0] : 0.0f;
                const float w21 = has_second ? w2[1] : 0.0f;
                const float w22 = has_second ? w2[2] : 0.0f;

                const sycl::float4 * s4  = (const sycl::float4 *) (streams + (size_t) tok * (size_t) D * 3);
                const sycl::float4 * m14 = (const sycl::float4 *) norm1;
                const sycl::float4 * m24 = has_second ? (const sycl::float4 *) norm2 : nullptr;
                sycl::float4 *       d14 = (sycl::float4 *) (dst1 + (size_t) tok * D);
                sycl::float4 *       d24 = has_second ? (sycl::float4 *) (dst2 + (size_t) tok * D) : nullptr;

                sycl::float4 r1_reg[MAX_REG4];
                sycl::float4 r2_reg[MAX_REG4];
                float ss1 = 0.0f;
                float ss2 = 0.0f;

                int idx = 0;
                for (int i4 = tid; i4 < n4; i4 += WG, ++idx) {
                    const sycl::float4 a = s4[3 * i4 + 0];
                    const sycl::float4 b = s4[3 * i4 + 1];
                    const sycl::float4 c = s4[3 * i4 + 2];
                    const sycl::float4 v1(
                        w10 * a.x() + w11 * a.y() + w12 * a.z(),
                        w10 * a.w() + w11 * b.x() + w12 * b.y(),
                        w10 * b.z() + w11 * b.w() + w12 * c.x(),
                        w10 * c.y() + w11 * c.z() + w12 * c.w());
                    r1_reg[idx] = v1;
                    ss1 += sycl::dot(v1, v1);
                    if (has_second) {
                        const sycl::float4 v2(
                            w20 * a.x() + w21 * a.y() + w22 * a.z(),
                            w20 * a.w() + w21 * b.x() + w22 * b.y(),
                            w20 * b.z() + w21 * b.w() + w22 * c.x(),
                            w20 * c.y() + w21 * c.z() + w22 * c.w());
                        r2_reg[idx] = v2;
                        ss2 += sycl::dot(v2, v2);
                    }
                }

                const float sg_ss1 = sycl::reduce_over_group(sg, ss1, sycl::plus<>());
                const float sg_ss2 = has_second ? sycl::reduce_over_group(sg, ss2, sycl::plus<>()) : 0.0f;
                if (lane == 0) {
                    s_sum[sgid] = sg_ss1;
                    if (has_second) {
                        s_sum[WG / SG + sgid] = sg_ss2;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (sgid == 0) {
                    const float v1 = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    const float t1 = sycl::reduce_over_group(sg, v1, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(t1 * inv_d + eps1);
                    }
                    if (has_second) {
                        const float v2 = (lane < WG / SG) ? s_sum[WG / SG + lane] : 0.0f;
                        const float t2 = sycl::reduce_over_group(sg, v2, sycl::plus<>());
                        if (lane == 0) {
                            s_sum[1] = sycl::rsqrt(t2 * inv_d + eps2);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                const float sc1 = s_sum[0];
                const float sc2 = has_second ? s_sum[1] : 0.0f;

                idx = 0;
                for (int i4 = tid; i4 < n4; i4 += WG, ++idx) {
                    const sycl::float4 o1 = (r1_reg[idx] * sc1) * m14[i4];
                    d14[i4] = o1;
                    if constexpr (EMIT_Q8) {
                        rms_norm_write_q8_1_float4<Q8_SOA, 1>(o1, q8_out, tok, D, kx_padded, i4, it);
                    }
                    if (has_second) {
                        d24[i4] = (r2_reg[idx] * sc2) * m24[i4];
                    }
                }
            });
    });
}

void ggml_sycl_op_wide_res_read_norm_fused(
        ggml_backend_sycl_context & ctx,
        const float * streams,
        const float * w1, const float * norm1, float * dst1,
        const float * w2, const float * norm2, float * dst2,
        int K, int D, int T, float eps1, float eps2,
        const ggml_sycl_q8_1_emit_spec * q8_spec1, bool * q8_emitted1) {
    if (q8_emitted1) {
        *q8_emitted1 = false;
    }
    if (T == 0 || D == 0 || K <= 0) {
        return;
    }
    GGML_ASSERT(K <= 8);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    const bool can_vec4 = (K == 3) && ((D & 3) == 0) && (D <= 4096) &&
                          (((uintptr_t) streams & 15) == 0) &&
                          (((uintptr_t) norm1 & 15) == 0) && (((uintptr_t) dst1 & 15) == 0) &&
                          (w2 == nullptr || ((((uintptr_t) norm2 & 15) == 0) && (((uintptr_t) dst2 & 15) == 0)));

    if (can_vec4) {
        const bool emit_q8 = q8_spec1 != nullptr && q8_spec1->buf != nullptr &&
                             (q8_spec1->slot_idx == 0 || q8_spec1->slot_idx == 1) &&
                             D == q8_spec1->kx && T == q8_spec1->nrows &&
                             (D % 64) == 0 && (q8_spec1->kx_padded % QK8_1) == 0;
        if (emit_q8) {
            if (q8_spec1->slot_idx == 1) {
                wide_res_read_norm_k3_vec4_sycl<true, true>(
                    streams, w1, norm1, dst1, w2, norm2, dst2,
                    q8_spec1->buf, (int) q8_spec1->kx_padded, D, T, eps1, eps2, stream);
            } else {
                wide_res_read_norm_k3_vec4_sycl<true, false>(
                    streams, w1, norm1, dst1, w2, norm2, dst2,
                    q8_spec1->buf, (int) q8_spec1->kx_padded, D, T, eps1, eps2, stream);
            }
            if (q8_emitted1) {
                *q8_emitted1 = true;
            }
        } else {
            wide_res_read_norm_k3_vec4_sycl<false, false>(
                streams, w1, norm1, dst1, w2, norm2, dst2,
                nullptr, 0, D, T, eps1, eps2, stream);
        }
        return;
    }

    constexpr int WG = 256;
    constexpr int SG = 16;
    constexpr int MAX_REG = 16;
    const bool has_second = (w2 != nullptr);
    const float inv_d = 1.0f / (float) D;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>((WG / SG) * 2), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int tid  = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int tok  = (int) it.get_group(0);

                float rw1[8];
                float rw2[8];
                for (int k = 0; k < K; ++k) {
                    rw1[k] = w1[k];
                    if (has_second) {
                        rw2[k] = w2[k];
                    }
                }

                const float * s_tok  = streams + (size_t) tok * (size_t) D * K;
                float *       d1_tok = dst1 + (size_t) tok * D;
                float *       d2_tok = has_second ? (dst2 + (size_t) tok * D) : nullptr;

                float r1_reg[MAX_REG];
                float r2_reg[MAX_REG];
                float ss1 = 0.0f;
                float ss2 = 0.0f;
                const bool fits_reg = (D <= WG * MAX_REG);

                int idx = 0;
                for (int c = tid; c < D; c += WG, ++idx) {
                    const float * sc = s_tok + (size_t) c * K;
                    float v1 = 0.0f;
                    float v2 = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        const float sv = sc[k];
                        v1 += rw1[k] * sv;
                        if (has_second) {
                            v2 += rw2[k] * sv;
                        }
                    }
                    ss1 += v1 * v1;
                    if (fits_reg) {
                        r1_reg[idx] = v1;
                    }
                    if (has_second) {
                        ss2 += v2 * v2;
                        if (fits_reg) {
                            r2_reg[idx] = v2;
                        }
                    }
                }

                const float sg_ss1 = sycl::reduce_over_group(sg, ss1, sycl::plus<>());
                const float sg_ss2 = has_second ? sycl::reduce_over_group(sg, ss2, sycl::plus<>()) : 0.0f;
                if (lane == 0) {
                    s_sum[sgid] = sg_ss1;
                    if (has_second) {
                        s_sum[WG / SG + sgid] = sg_ss2;
                    }
                }
                sycl::group_barrier(it.get_group());
                if (sgid == 0) {
                    const float v1 = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    const float t1 = sycl::reduce_over_group(sg, v1, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(t1 * inv_d + eps1);
                    }
                    if (has_second) {
                        const float v2 = (lane < WG / SG) ? s_sum[WG / SG + lane] : 0.0f;
                        const float t2 = sycl::reduce_over_group(sg, v2, sycl::plus<>());
                        if (lane == 0) {
                            s_sum[1] = sycl::rsqrt(t2 * inv_d + eps2);
                        }
                    }
                }
                sycl::group_barrier(it.get_group());
                const float sc1 = s_sum[0];
                const float sc2 = has_second ? s_sum[1] : 0.0f;

                if (fits_reg) {
                    idx = 0;
                    for (int c = tid; c < D; c += WG, ++idx) {
                        d1_tok[c] = r1_reg[idx] * sc1 * norm1[c];
                        if (has_second) {
                            d2_tok[c] = r2_reg[idx] * sc2 * norm2[c];
                        }
                    }
                } else {
                    for (int c = tid; c < D; c += WG) {
                        const float * sc = s_tok + (size_t) c * K;
                        float v1 = 0.0f;
                        float v2 = 0.0f;
                        for (int k = 0; k < K; ++k) {
                            const float sv = sc[k];
                            v1 += rw1[k] * sv;
                            if (has_second) {
                                v2 += rw2[k] * sv;
                            }
                        }
                        d1_tok[c] = v1 * sc1 * norm1[c];
                        if (has_second) {
                            d2_tok[c] = v2 * sc2 * norm2[c];
                        }
                    }
                }
            });
    });
}

template <bool EMIT_Q8, bool Q8_SOA>
static void wide_res_write_step_k3_vec4_sycl(
        const float * mixed_prev, const float * u, const float * write_w,
        float * new_streams, bool write_streams,
        const float * mix_next, float * mix_out,
        const float * read_w, const float * norm_w, float * norm_out,
        void * q8_out, int kx_padded,
        int D, int T, float eps, dpct::queue_ptr stream) {
    constexpr int WG = 256;
    constexpr int SG = 16;
    constexpr int MAX_REG4 = 4;
    const int n4 = D >> 2;
    const bool has_mix = (mix_next != nullptr);
    const float inv_d = 1.0f / (float) D;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(WG / SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int tid  = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int tok  = (int) it.get_group(0);

                const float ww0 = write_w[0], ww1 = write_w[1], ww2 = write_w[2];
                const float rw0 = read_w[0],  rw1 = read_w[1],  rw2 = read_w[2];
                float m00 = 0.0f, m01 = 0.0f, m02 = 0.0f;
                float m10 = 0.0f, m11 = 0.0f, m12 = 0.0f;
                float m20 = 0.0f, m21 = 0.0f, m22 = 0.0f;
                if (has_mix) {
                    m00 = mix_next[0]; m01 = mix_next[1]; m02 = mix_next[2];
                    m10 = mix_next[3]; m11 = mix_next[4]; m12 = mix_next[5];
                    m20 = mix_next[6]; m21 = mix_next[7]; m22 = mix_next[8];
                }

                const sycl::float4 * mp4 = (const sycl::float4 *) (mixed_prev + (size_t) tok * (size_t) D * 3);
                const sycl::float4 * u4  = (const sycl::float4 *) (u + (size_t) tok * D);
                sycl::float4 *       ns4 = write_streams ? (sycl::float4 *) (new_streams + (size_t) tok * (size_t) D * 3) : nullptr;
                sycl::float4 *       mo4 = has_mix ? (sycl::float4 *) (mix_out + (size_t) tok * (size_t) D * 3) : nullptr;
                const sycl::float4 * nw4 = (const sycl::float4 *) norm_w;
                sycl::float4 *       no4 = (sycl::float4 *) (norm_out + (size_t) tok * D);

                sycl::float4 r_reg[MAX_REG4];
                float ss = 0.0f;

                int idx = 0;
                for (int i4 = tid; i4 < n4; i4 += WG, ++idx) {
                    const sycl::float4 a  = mp4[3 * i4 + 0];
                    const sycl::float4 b  = mp4[3 * i4 + 1];
                    const sycl::float4 c  = mp4[3 * i4 + 2];
                    const sycl::float4 uv = u4[i4];

                    const float s00 = a.x() + ww0 * uv.x(), s01 = a.y() + ww1 * uv.x(), s02 = a.z() + ww2 * uv.x();
                    const float s10 = a.w() + ww0 * uv.y(), s11 = b.x() + ww1 * uv.y(), s12 = b.y() + ww2 * uv.y();
                    const float s20 = b.z() + ww0 * uv.z(), s21 = b.w() + ww1 * uv.z(), s22 = c.x() + ww2 * uv.z();
                    const float s30 = c.y() + ww0 * uv.w(), s31 = c.z() + ww1 * uv.w(), s32 = c.w() + ww2 * uv.w();

                    if (write_streams) {
                        ns4[3 * i4 + 0] = sycl::float4(s00, s01, s02, s10);
                        ns4[3 * i4 + 1] = sycl::float4(s11, s12, s20, s21);
                        ns4[3 * i4 + 2] = sycl::float4(s22, s30, s31, s32);
                    }
                    if (has_mix) {
                        const float o00 = m00*s00 + m01*s01 + m02*s02;
                        const float o01 = m10*s00 + m11*s01 + m12*s02;
                        const float o02 = m20*s00 + m21*s01 + m22*s02;
                        const float o10 = m00*s10 + m01*s11 + m02*s12;
                        const float o11 = m10*s10 + m11*s11 + m12*s12;
                        const float o12 = m20*s10 + m21*s11 + m22*s12;
                        const float o20 = m00*s20 + m01*s21 + m02*s22;
                        const float o21 = m10*s20 + m11*s21 + m12*s22;
                        const float o22 = m20*s20 + m21*s21 + m22*s22;
                        const float o30 = m00*s30 + m01*s31 + m02*s32;
                        const float o31 = m10*s30 + m11*s31 + m12*s32;
                        const float o32 = m20*s30 + m21*s31 + m22*s32;
                        mo4[3 * i4 + 0] = sycl::float4(o00, o01, o02, o10);
                        mo4[3 * i4 + 1] = sycl::float4(o11, o12, o20, o21);
                        mo4[3 * i4 + 2] = sycl::float4(o22, o30, o31, o32);
                    }

                    const sycl::float4 rv(
                        rw0*s00 + rw1*s01 + rw2*s02,
                        rw0*s10 + rw1*s11 + rw2*s12,
                        rw0*s20 + rw1*s21 + rw2*s22,
                        rw0*s30 + rw1*s31 + rw2*s32);
                    r_reg[idx] = rv;
                    ss += sycl::dot(rv, rv);
                }

                const float sg_ss = sycl::reduce_over_group(sg, ss, sycl::plus<>());
                if (lane == 0) {
                    s_sum[sgid] = sg_ss;
                }
                sycl::group_barrier(it.get_group());
                if (sgid == 0) {
                    const float vv  = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    const float tot = sycl::reduce_over_group(sg, vv, sycl::plus<>());
                    if (lane == 0) {
                        s_sum[0] = sycl::rsqrt(tot * inv_d + eps);
                    }
                }
                sycl::group_barrier(it.get_group());
                const float scale = s_sum[0];

                idx = 0;
                for (int i4 = tid; i4 < n4; i4 += WG, ++idx) {
                    const sycl::float4 ov = (r_reg[idx] * scale) * nw4[i4];
                    no4[i4] = ov;
                    if constexpr (EMIT_Q8) {
                        rms_norm_write_q8_1_float4<Q8_SOA, 1>(ov, q8_out, tok, D, kx_padded, i4, it);
                    }
                }
            });
    });
}

void ggml_sycl_op_wide_res_write_step_fused(
        ggml_backend_sycl_context & ctx,
        const float * mixed_prev, const float * u, const float * write_w,
        float * new_streams, bool write_streams,
        const float * mix_next, float * mix_out,
        const float * read_w, const float * norm_w, float * norm_out,
        int K, int D, int T, float eps,
        const ggml_sycl_q8_1_emit_spec * q8_spec, bool * q8_emitted) {
    if (q8_emitted) {
        *q8_emitted = false;
    }
    if (T == 0 || D == 0 || K <= 0) {
        return;
    }
    GGML_ASSERT(K <= 8);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr stream = ctx.stream();

    constexpr int WG = 256;
    if (read_w == nullptr && mix_next == nullptr) {
        const int64_t total = (int64_t) D * T;
        if (K == 3 && ((total & 3) == 0) &&
            (((uintptr_t) mixed_prev & 15) == 0) && (((uintptr_t) u & 15) == 0) && (((uintptr_t) new_streams & 15) == 0)) {
            const int64_t total4 = total >> 2;
            const int64_t nblk   = (total4 + WG - 1) / WG;
            const sycl::float4 * mp4 = (const sycl::float4 *) mixed_prev;
            const sycl::float4 * u4  = (const sycl::float4 *) u;
            sycl::float4 *       ns4 = (sycl::float4 *) new_streams;
            stream->parallel_for(
                sycl::nd_range<1>(sycl::range<1>((size_t) nblk * WG), sycl::range<1>(WG)),
                [=](sycl::nd_item<1> it) {
                    const int64_t i4 = (int64_t) it.get_global_id(0);
                    if (i4 >= total4) {
                        return;
                    }
                    const float w0 = write_w[0], w1 = write_w[1], w2 = write_w[2];
                    const sycl::float4 a  = mp4[3 * i4 + 0];
                    const sycl::float4 b  = mp4[3 * i4 + 1];
                    const sycl::float4 c  = mp4[3 * i4 + 2];
                    const sycl::float4 uv = u4[i4];
                    ns4[3 * i4 + 0] = sycl::float4(a.x() + w0*uv.x(), a.y() + w1*uv.x(), a.z() + w2*uv.x(), a.w() + w0*uv.y());
                    ns4[3 * i4 + 1] = sycl::float4(b.x() + w1*uv.y(), b.y() + w2*uv.y(), b.z() + w0*uv.z(), b.w() + w1*uv.z());
                    ns4[3 * i4 + 2] = sycl::float4(c.x() + w2*uv.z(), c.y() + w0*uv.w(), c.z() + w1*uv.w(), c.w() + w2*uv.w());
                });
            return;
        }
        const int64_t nblk = (total + WG - 1) / WG;
        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) nblk * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) {
                const int64_t c = (int64_t) it.get_global_id(0);
                if (c >= total) {
                    return;
                }
                const float uv = u[c];
                const float * mp = mixed_prev + c * K;
                float *       ns = new_streams + c * K;
                for (int k = 0; k < K; ++k) {
                    ns[k] = mp[k] + write_w[k] * uv;
                }
            });
        return;
    }

    const bool can_vec4 = (K == 3) && (read_w != nullptr) && ((D & 3) == 0) && (D <= 4096) &&
                          (((uintptr_t) mixed_prev & 15) == 0) && (((uintptr_t) u & 15) == 0) &&
                          (((uintptr_t) norm_w & 15) == 0) && (((uintptr_t) norm_out & 15) == 0) &&
                          (!write_streams || (((uintptr_t) new_streams & 15) == 0)) &&
                          (mix_next == nullptr || (((uintptr_t) mix_out & 15) == 0));

    if (can_vec4) {
        const bool emit_q8 = q8_spec != nullptr && q8_spec->buf != nullptr &&
                             (q8_spec->slot_idx == 0 || q8_spec->slot_idx == 1) &&
                             D == q8_spec->kx && T == q8_spec->nrows &&
                             (D % 64) == 0 && (q8_spec->kx_padded % QK8_1) == 0;
        if (emit_q8) {
            if (q8_spec->slot_idx == 1) {
                wide_res_write_step_k3_vec4_sycl<true, true>(
                    mixed_prev, u, write_w, new_streams, write_streams,
                    mix_next, mix_out, read_w, norm_w, norm_out,
                    q8_spec->buf, (int) q8_spec->kx_padded, D, T, eps, stream);
            } else {
                wide_res_write_step_k3_vec4_sycl<true, false>(
                    mixed_prev, u, write_w, new_streams, write_streams,
                    mix_next, mix_out, read_w, norm_w, norm_out,
                    q8_spec->buf, (int) q8_spec->kx_padded, D, T, eps, stream);
            }
            if (q8_emitted) {
                *q8_emitted = true;
            }
        } else {
            wide_res_write_step_k3_vec4_sycl<false, false>(
                mixed_prev, u, write_w, new_streams, write_streams,
                mix_next, mix_out, read_w, norm_w, norm_out,
                nullptr, 0, D, T, eps, stream);
        }
        return;
    }

    constexpr int SG = 16;
    constexpr int MAX_REG = 16;
    const bool has_mix  = (mix_next != nullptr);
    const bool has_read = (read_w != nullptr);
    const float inv_d   = 1.0f / (float) D;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(WG / SG), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(SG)]] {
                auto sg = it.get_sub_group();
                const int tid  = (int) it.get_local_id(0);
                const int lane = (int) sg.get_local_linear_id();
                const int sgid = (int) sg.get_group_linear_id();
                const int tok  = (int) it.get_group(0);

                float ww[8], rw[8], mm[64];
                for (int k = 0; k < K; ++k) {
                    ww[k] = write_w[k];
                    if (has_read) rw[k] = read_w[k];
                }
                if (has_mix) {
                    for (int j = 0; j < K * K; ++j) mm[j] = mix_next[j];
                }

                const float * mp_tok = mixed_prev + (size_t) tok * (size_t) D * K;
                const float * u_tok  = u + (size_t) tok * D;
                float *       ns_tok = write_streams ? (new_streams + (size_t) tok * (size_t) D * K) : nullptr;
                float *       mo_tok = has_mix ? (mix_out + (size_t) tok * (size_t) D * K) : nullptr;
                float *       no_tok = has_read ? (norm_out + (size_t) tok * D) : nullptr;

                float r_reg[MAX_REG];
                float ss = 0.0f;
                const bool fits_reg = (D <= WG * MAX_REG);

                int idx = 0;
                for (int c = tid; c < D; c += WG, ++idx) {
                    const float uv = u_tok[c];
                    const float * mp = mp_tok + (size_t) c * K;
                    float sv[8];
                    for (int k = 0; k < K; ++k) {
                        sv[k] = mp[k] + ww[k] * uv;
                        if (write_streams) ns_tok[(size_t) c * K + k] = sv[k];
                    }
                    if (has_mix) {
                        float * mo = mo_tok + (size_t) c * K;
                        for (int r = 0; r < K; ++r) {
                            float acc = 0.0f;
                            for (int k = 0; k < K; ++k) acc += mm[r * K + k] * sv[k];
                            mo[r] = acc;
                        }
                    }
                    if (has_read) {
                        float rv = 0.0f;
                        for (int k = 0; k < K; ++k) rv += rw[k] * sv[k];
                        ss += rv * rv;
                        if (fits_reg) r_reg[idx] = rv;
                    }
                }
                if (!has_read) return;
                const float sg_ss = sycl::reduce_over_group(sg, ss, sycl::plus<>());
                if (lane == 0) s_sum[sgid] = sg_ss;
                sycl::group_barrier(it.get_group());
                if (sgid == 0) {
                    const float vv  = (lane < WG / SG) ? s_sum[lane] : 0.0f;
                    const float tot = sycl::reduce_over_group(sg, vv, sycl::plus<>());
                    if (lane == 0) s_sum[0] = sycl::rsqrt(tot * inv_d + eps);
                }
                sycl::group_barrier(it.get_group());
                const float scale = s_sum[0];
                if (fits_reg) {
                    idx = 0;
                    for (int c = tid; c < D; c += WG, ++idx) no_tok[c] = r_reg[idx] * scale * norm_w[c];
                } else {
                    for (int c = tid; c < D; c += WG) {
                        const float uv = u_tok[c];
                        const float * mp = mp_tok + (size_t) c * K;
                        float rv = 0.0f;
                        for (int k = 0; k < K; ++k) rv += rw[k] * (mp[k] + ww[k] * uv);
                        no_tok[c] = rv * scale * norm_w[c];
                    }
                }
            });
    });
}

// Fused post-norm + residual add + pre-norm (+ optional Q8_1 emit) in 1 kernel launch:
//   res_out  = res_in + rms_norm(x, eps1) * post_w
//   norm_out = rms_norm(res_out, eps2) * pre_w
// Holds x and res_out in registers (<= 2 float4/thread, ncols <= 8*wg) so aliasing res_out/norm_out
// with x or res_in is safe after the barriers.
template <int Q8_MODE = 0>
static void post_norm_add_pre_norm_mul_f32(
        const float * __restrict__ x,
        const float * __restrict__ post_w,
        const float * __restrict__ res_in,
        float * __restrict__       res_out,
        const float * __restrict__ pre_w,
        float * __restrict__       norm_out,
        const int                  ncols,
        const float                eps1,
        const float                eps2,
        const sycl::nd_item<3> &   item_ct1,
        float *                    s_sum,
        const int                  block_size,
        void *                     q8_out,
        const int                  kx_padded) {
    const int row = item_ct1.get_group(2);
    const int tid = item_ct1.get_local_id(2);
    const int n4  = ncols / 4;

    const sycl::float4 * x4      = (const sycl::float4 *) (x + (size_t) row * ncols);
    const sycl::float4 * pw4     = (const sycl::float4 *) post_w;
    const sycl::float4 * ri4     = (const sycl::float4 *) (res_in + (size_t) row * ncols);
    sycl::float4 *       ro4     = (sycl::float4 *) (res_out + (size_t) row * ncols);
    const sycl::float4 * nw4     = (const sycl::float4 *) pre_w;
    sycl::float4 *       no4     = (sycl::float4 *) (norm_out + (size_t) row * ncols);

    sycl::float4 vx[2];
    float tmp1 = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            vx[k] = x4[i];
            tmp1 += sycl::dot(vx[k], vx[k]);
        }
    }

    const auto sg = item_ct1.get_sub_group();
    const int warp_id = (int) sg.get_group_linear_id();
    const int lane_id = (int) sg.get_local_linear_id();
    const int n_warps = block_size / WARP_SIZE;
    tmp1 = warp_reduce_sum(tmp1, item_ct1);
    if (lane_id == 0) {
        s_sum[warp_id] = tmp1;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float w1 = 0.0f;
    for (int idx = lane_id; idx < n_warps; idx += WARP_SIZE) {
        w1 += s_sum[idx];
    }
    w1 = warp_reduce_sum(w1, item_ct1);
    const float scale1 = sycl::rsqrt(w1 / (float) ncols + eps1);

    sycl::float4 vr[2];
    float tmp2 = 0.0f;
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            vr[k] = ri4[i] + (scale1 * vx[k]) * pw4[i];
            tmp2 += sycl::dot(vr[k], vr[k]);
        }
    }

    tmp2 = warp_reduce_sum(tmp2, item_ct1);
    if (lane_id == 0) {
        s_sum[n_warps + warp_id] = tmp2;
    }
    item_ct1.barrier(sycl::access::fence_space::local_space);
    float w2 = 0.0f;
    for (int idx = lane_id; idx < n_warps; idx += WARP_SIZE) {
        w2 += s_sum[n_warps + idx];
    }
    w2 = warp_reduce_sum(w2, item_ct1);
    const float scale2 = sycl::rsqrt(w2 / (float) ncols + eps2);

#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int i = tid + k * block_size;
        if (i < n4) {
            const sycl::float4 u = (scale2 * vr[k]) * nw4[i];
            ro4[i] = vr[k];
            no4[i] = u;
            if constexpr (Q8_MODE == 1) {
                rms_norm_write_q8_1_float4<false>(u, q8_out, row, ncols, kx_padded, i, item_ct1);
            } else if constexpr (Q8_MODE == 2) {
                rms_norm_write_q8_1_float4<true>(u, q8_out, row, ncols, kx_padded, i, item_ct1);
            }
        }
    }
}

template <int Q8_MODE = 0>
static void post_norm_add_pre_norm_mul_f32_sycl(
        const float * x, const float * post_w, const float * res_in,
        float * res_out, const float * pre_w, float * norm_out,
        const int ncols, const int nrows, const float eps1, const float eps2,
        queue_ptr stream, int device, void * q8_out = nullptr, const int kx_padded = 0) {
    const int work_group_size = ggml_sycl_info().max_work_group_sizes[device];
    GGML_ASSERT(work_group_size % (WARP_SIZE * WARP_SIZE) == 0);
    const sycl::range<3> global_dims(1, 1, nrows);
    const sycl::range<3> block_dims(1, 1, work_group_size);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(work_group_size / WARP_SIZE), cgh);
        cgh.parallel_for(sycl::nd_range<3>(global_dims * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             post_norm_add_pre_norm_mul_f32<Q8_MODE>(
                                 x, post_w, res_in, res_out, pre_w, norm_out,
                                 ncols, eps1, eps2, item_ct1, get_pointer(s_sum),
                                 work_group_size, q8_out, kx_padded);
                         });
    });
}

bool ggml_sycl_op_post_norm_add_pre_norm_fused(
        ggml_backend_sycl_context & ctx,
        ggml_tensor * rms1, ggml_tensor * mul1, ggml_tensor * add,
        ggml_tensor * rms2, ggml_tensor * mul2,
        const ggml_sycl_q8_1_emit_spec * q8_spec, bool * q8_emitted) {
    const ggml_tensor * x      = rms1->src[0];
    const ggml_tensor * post_w = (mul1->src[0] == rms1) ? mul1->src[1] : mul1->src[0];
    const ggml_tensor * res_in = (add->src[0] == mul1)  ? add->src[1]  : add->src[0];
    const ggml_tensor * pre_w  = (mul2->src[0] == rms2) ? mul2->src[1] : mul2->src[0];
    const int64_t ncols = add->ne[0];
    const int     wg    = ggml_sycl_info().max_work_group_sizes[ctx.device];
    if (add->ne[2] != 1 || add->ne[3] != 1 || ncols < 1024 || ncols % 4 != 0 || ncols > 8 * (int64_t) wg ||
        post_w->ne[0] != ncols || post_w->ne[1] != 1 || post_w->ne[2] != 1 || post_w->ne[3] != 1 ||
        pre_w->ne[0]  != ncols || pre_w->ne[1]  != 1 || pre_w->ne[2]  != 1 || pre_w->ne[3]  != 1) {
        return false;
    }
    for (const ggml_tensor * t : { x, post_w, res_in, (const ggml_tensor *) add, pre_w, (const ggml_tensor *) mul2 }) {
        if (!t || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || (uintptr_t) t->data % 16 != 0) {
            return false;
        }
    }
    if (!ggml_are_same_shape(x, res_in) || !ggml_are_same_shape(x, add) || !ggml_are_same_shape(x, mul2)) {
        return false;
    }
    auto ov = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ap = (const char *) a->data;
        const char * bp = (const char *) b->data;
        return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
    };
    if (ov(add, mul2) || ov(add, post_w) || ov(add, pre_w) || ov(mul2, post_w) || ov(mul2, pre_w)) {
        return false;
    }
    float eps1 = 0.0f, eps2 = 0.0f;
    memcpy(&eps1, rms1->op_params, sizeof(float));
    memcpy(&eps2, rms2->op_params, sizeof(float));
    if (!(eps1 >= 0.0f) || !(eps2 >= 0.0f)) {
        return false;
    }
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    if (q8_emitted) {
        *q8_emitted = false;
    }
    if (q8_spec != nullptr && q8_spec->buf != nullptr && (q8_spec->slot_idx == 0 || q8_spec->slot_idx == 1) &&
        ncols == q8_spec->kx && add->ne[1] == q8_spec->nrows &&
        ncols % 64 == 0 && (ncols / 4) % WARP_SIZE == 0 && (q8_spec->kx_padded % QK8_1) == 0) {
        if (q8_spec->slot_idx == 1) {
            post_norm_add_pre_norm_mul_f32_sycl<2>(
                (const float *) x->data, (const float *) post_w->data, (const float *) res_in->data,
                (float *) add->data, (const float *) pre_w->data, (float *) mul2->data,
                (int) ncols, (int) add->ne[1], eps1, eps2, ctx.stream(), ctx.device,
                q8_spec->buf, (int) q8_spec->kx_padded);
        } else {
            post_norm_add_pre_norm_mul_f32_sycl<1>(
                (const float *) x->data, (const float *) post_w->data, (const float *) res_in->data,
                (float *) add->data, (const float *) pre_w->data, (float *) mul2->data,
                (int) ncols, (int) add->ne[1], eps1, eps2, ctx.stream(), ctx.device,
                q8_spec->buf, (int) q8_spec->kx_padded);
        }
        if (q8_emitted) {
            *q8_emitted = true;
        }
        return true;
    }
    post_norm_add_pre_norm_mul_f32_sycl<0>(
        (const float *) x->data, (const float *) post_w->data, (const float *) res_in->data,
        (float *) add->data, (const float *) pre_w->data, (float *) mul2->data,
        (int) ncols, (int) add->ne[1], eps1, eps2, ctx.stream(), ctx.device);
    return true;
}
