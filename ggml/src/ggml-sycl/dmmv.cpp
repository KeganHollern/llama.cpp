#include "convert.hpp"
#include "dmmv.hpp"
#include "dequantize.hpp"
#include "presets.hpp"

#if defined(__INTEL_LLVM_COMPILER)
    #if __has_include(<sycl/ext/oneapi/bfloat16.hpp>)
        #include <sycl/ext/oneapi/bfloat16.hpp>
        #define GGML_SYCL_DMMV_HAS_BF16
    #endif
    #include <sycl/ext/intel/esimd.hpp>
    #if __has_include(<sycl/ext/intel/experimental/maximum_registers_properties.hpp>)
        #include <sycl/ext/intel/experimental/maximum_registers_properties.hpp>
        #define GGML_SYCL_DMMV_HAS_MAX_REGS 1
    #endif
    #include "esimd.hpp"

namespace {
template <int GRF, int DIMS, typename F>
struct dmmv_esimd_kernel_mr {
    F body;
    void operator()(sycl::nd_item<DIMS> it) const SYCL_ESIMD_KERNEL { body(it); }
#ifdef GGML_SYCL_DMMV_HAS_MAX_REGS
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::maximum_registers<GRF>
        };
    }
#endif
};

template <int GRF, int DIMS, typename F>
static sycl::event dmmv_launch_esimd_mr(dpct::queue_ptr q, const sycl::nd_range<DIMS> & ndr, const F & body) {
    return q->parallel_for(ndr, dmmv_esimd_kernel_mr<GRF, DIMS, F>{ body });
}
} // namespace
#endif

static void convert_f16(const void * vx, const int64_t ib, const int iqs, dfloat2 & v){
    const sycl::half *x = (const sycl::half *)vx;

    // automatic half -> float type cast if dfloat == float
    v.x() = x[ib + iqs + 0];
    v.y() = x[ib + iqs + 1];
}

// BF16 GEMV reads F32 activations directly via convert_mul_mat_vec_bf16_f32_sycl.

static void convert_f32(const void * vx, const int64_t ib, const int iqs, dfloat2 & v){
    const float * x = (const float *) vx;

    // automatic half -> float type cast if dfloat == float
    v.x() = x[ib + iqs + 0];
    v.y() = x[ib + iqs + 1];
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void dequantize_mul_mat_vec(const void * __restrict__ vx, const dfloat * __restrict__ y, float * __restrict__ dst, const int ncols, const int nrows,
                                   const sycl::nd_item<3> &item_ct1) {
    // qk = quantized weights per x block
    // qr = number of quantized weights per data value in x block
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int tid = item_ct1.get_local_id(2);

    const int iter_stride = 2*GGML_SYCL_DMMV_X;
    const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter
    const int y_offset = qr == 1 ? 1 : qk/2;

// partial sum for each thread
#ifdef GGML_SYCL_F16
    sycl::half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics
#else
    float tmp = 0.0f;
#endif // GGML_SYCL_F16

    for (int i = 0; i < ncols; i += iter_stride) {
        const int col = i + vals_per_iter*tid;
        if (col >= ncols) {
            continue;
        }
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel(vx, ib, iqs + j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    // sum up partial sums and write back result
    const int mask_start = ncols > GGML_SYCL_DMMV_X ? WARP_SIZE >> 1 : WARP_SIZE >> 2;
    for (int mask = mask_start; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
#ifdef GGML_SYCL_F16
        dst[row] = tmp.x() + tmp.y();
#else
        dst[row] = tmp;
#endif // GGML_SYCL_F16
    }
}

template <int qk, int qr, int qbytes, dequantize_kernel_t_reorder dequantize_kernel_reorder>
static void dequantize_mul_mat_vec_reorder(const void * __restrict__ vx, const dfloat * __restrict__ y, float * __restrict__ dst, const int ncols, const int nrows,
                                   const sycl::nd_item<3> &item_ct1) {
    // qk = quantized weights per x block
    // qr = number of quantized weights per data value in x block
    // qbytes = bytes of the quants region per block (not qk/qr for bit-packed types)
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int tid = item_ct1.get_local_id(2);


    const int ncols_left = ncols % (qk*WARP_SIZE);
    const int ncols_align = ncols - ncols_left;
    const int iter_stride = 8*2*GGML_SYCL_DMMV_X;
    const int vals_per_iter = iter_stride / WARP_SIZE; // num quantized vals per thread and i iter //64/16=4, 512/16/2= 16
    const int y_offset = qr == 1 ? 1 : qk/2;

// partial sum for each thread
#ifdef GGML_SYCL_F16
    sycl::half2 tmp = {0.0f, 0.0f}; // two sums for f16 to take advantage of half2 intrinsics
#else
    float tmp = 0.0f;
#endif // GGML_SYCL_F16
    const char *d_ptr = (const char*)vx + (size_t) ncols * nrows / qk * qbytes;
    int i=0;
    for (i = 0; i < ncols_align; i += iter_stride) {
        const int col = i + vals_per_iter*tid;
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel_reorder((const void *)d_ptr, ib, (const void *)vx, ib * (qk/qr) +iqs+j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    for (; i < ncols; i += iter_stride) {
        if (tid>=ncols_left/qk) continue;
        const int col = i + vals_per_iter*tid;
        const int ib = (row*ncols + col)/qk; // x block index
        const int iqs = (col%qk)/qr; // x quant index
        const int iybs = col - col%qk; // y block start index

// processing >2 values per i iter is faster for fast GPUs
#pragma unroll
        for (int j = 0; j < vals_per_iter; j += 2) {
            // process 2 vals per j iter

            // dequantize
            // for qr = 2 the iqs needs to increase by 1 per j iter because 2 weights per data val
            dfloat2 v;
            dequantize_kernel_reorder((const void *)d_ptr, ib, (const void *)vx, ib * (qk/qr) +iqs+j/qr, v);

            // matrix multiplication
            // for qr = 2 the y index needs to increase by 1 per j iter because of y_offset = qk/2
#ifdef GGML_SYCL_F16
            dfloat2 t1{y[iybs + iqs + j / qr + 0],
                        y[iybs + iqs + j / qr + y_offset]};

            tmp += v * t1;
#else
            tmp += v.x() * y[iybs + iqs + j / qr + 0];
            tmp += v.y() * y[iybs + iqs + j / qr + y_offset];
#endif // GGML_SYCL_F16
        }
    }

    // sum up partial sums and write back result
    const int mask_start = ncols > GGML_SYCL_DMMV_X ? WARP_SIZE >> 1 : WARP_SIZE >> 2;
    for (int mask = mask_start; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
#ifdef GGML_SYCL_F16
        dst[row] = tmp.x() + tmp.y();
#else
        dst[row] = tmp;
#endif // GGML_SYCL_F16
    }
}

static void convert_mul_mat_vec_f16_sycl(const void *vx, const dfloat *y,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec<1, 1, convert_f16>(vx, y, dst, ncols,
                                                          nrows, item_ct1);
            });
    }
}

#ifdef GGML_SYCL_DMMV_HAS_BF16
template <bool VEC4>
static void mul_mat_vec_bf16_f32(const void * __restrict__ vx, const float * __restrict__ y,
                                 float * __restrict__ dst, const int ncols, const int nrows,
                                 const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const int        lane  = item_ct1.get_local_id(2);
    const uint16_t * x_row = (const uint16_t *) vx + (size_t) row * ncols;
    float            tmp   = 0.0f;

    if constexpr (VEC4) {
        const int            nvec = ncols / 4;
        const sycl::uint2 *  xv   = (const sycl::uint2 *) x_row;
        const sycl::float4 * yv   = (const sycl::float4 *) y;
        for (int i = lane; i < nvec; i += WARP_SIZE) {
            const sycl::uint2  w  = xv[i];
            const sycl::float4 a  = yv[i];
            const float        w0 = sycl::bit_cast<float>((w.x() & 0xffffu) << 16);
            const float        w1 = sycl::bit_cast<float>(w.x() & 0xffff0000u);
            const float        w2 = sycl::bit_cast<float>((w.y() & 0xffffu) << 16);
            const float        w3 = sycl::bit_cast<float>(w.y() & 0xffff0000u);
            tmp += w0 * a.x() + w1 * a.y() + w2 * a.z() + w3 * a.w();
        }
    } else {
        for (int i = lane; i < ncols; i += WARP_SIZE) {
            const float w = sycl::bit_cast<float>((uint32_t) x_row[i] << 16);
            tmp += w * y[i];
        }
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (lane == 0) {
        dst[row] = tmp;
    }
}

static void convert_mul_mat_vec_bf16_f32_sycl(const void * vx, const float * y,
                                              float * dst, const int ncols,
                                              const int nrows,
                                              dpct::queue_ptr stream) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    const bool           vec4_ok = (ncols % 4 == 0) && (((uintptr_t) vx % 8) == 0) && (((uintptr_t) y % 16) == 0);
    if (vec4_ok) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_bf16_f32<true>(vx, y, dst, ncols, nrows, item_ct1);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_bf16_f32<false>(vx, y, dst, ncols, nrows, item_ct1);
            });
    }
}
#endif

static void dequantize_mul_mat_vec_q2_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q2_K * x = (const block_q2_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 16/K_QUANTS_PER_ITERATION;

    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15 or 0...14 in steps of 2

    uint32_t aux[4];
    const uint8_t * d = (const uint8_t *)aux;
    const uint8_t * m = (const uint8_t *)(aux + 2);

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int s_offset = 8*im;
            const int y_offset = 128*im + l0;

            const float   * y = yy + i * QK_K + y_offset;
            const uint8_t * q = x[i].qs + q_offset;

            const uint32_t * a = (const uint32_t *)(x[i].scales + s_offset);
            aux[0] = a[0] & 0x0f0f0f0f;
            aux[1] = a[1] & 0x0f0f0f0f;
            aux[2] = (a[0] >> 4) & 0x0f0f0f0f;
            aux[3] = (a[1] >> 4) & 0x0f0f0f0f;

            float sum1 = 0, sum2 = 0;
            for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
                sum1 += y[l+ 0] * d[0] * ((q[l+ 0] >> 0) & 3)
                      + y[l+32] * d[2] * ((q[l+ 0] >> 2) & 3)
                      + y[l+64] * d[4] * ((q[l+ 0] >> 4) & 3)
                      + y[l+96] * d[6] * ((q[l+ 0] >> 6) & 3)
                      + y[l+16] * d[1] * ((q[l+16] >> 0) & 3)
                      + y[l+48] * d[3] * ((q[l+16] >> 2) & 3)
                      + y[l+80] * d[5] * ((q[l+16] >> 4) & 3)
                      +y[l+112] * d[7] * ((q[l+16] >> 6) & 3);
                sum2 += y[l+ 0] * m[0] + y[l+32] * m[2] + y[l+64] * m[4] + y[ l+96] * m[6]
                      + y[l+16] * m[1] + y[l+48] * m[3] + y[l+80] * m[5] + y[l+112] * m[7];

            }
            tmp += dall * sum1 - dmin * sum2;
        }

    }
#else
    const int tid = item_ct1.get_local_id(2) /
                    (2 * K_QUANTS_PER_ITERATION); // 0...15 or 0...7
    const int ix = item_ct1.get_local_id(2) %
                   (2 * K_QUANTS_PER_ITERATION); // 0....1 or 0...3
    const int offset = tid * K_QUANTS_PER_ITERATION;

    uint32_t uaux[2];
    const uint8_t * d = (const uint8_t *)uaux;


    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y = yy + i * QK_K + offset;
        const uint8_t * q = x[i].qs + offset;
        const uint32_t * s = (const uint32_t *)x[i].scales;

        uaux[0] = s[0] & 0x0f0f0f0f;
        uaux[1] = (s[0] >> 4) & 0x0f0f0f0f;

        const sycl::float2 dall =
            x[i].dm.convert<float, sycl::rounding_mode::automatic>();

        float sum1 = 0, sum2 = 0;
        for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
            const uint8_t ql = q[l];
            sum1 += y[l+ 0] * d[0] * ((ql >> 0) & 3)
                  + y[l+16] * d[1] * ((ql >> 2) & 3)
                  + y[l+32] * d[2] * ((ql >> 4) & 3)
                  + y[l+48] * d[3] * ((ql >> 6) & 3);
            sum2 += y[l+0] * d[4] + y[l+16] * d[5] + y[l+32] * d[6] + y[l+48] * d[7];
        }
        tmp += dall.x() * sum1 - dall.y() * sum2;
    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q2_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * (QK_K/4)] [scales: nb * (QK_K/16)] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * scales_base = qs_base + (size_t)nb * (QK_K / 4);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * (QK_K / 16));

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 16/K_QUANTS_PER_ITERATION;

    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15 or 0...14 in steps of 2

    uint32_t aux[4];
    const uint8_t * d = (const uint8_t *)aux;
    const uint8_t * m = (const uint8_t *)(aux + 2);

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int s_offset = 8*im;
            const int y_offset = 128*im + l0;

            const float   * y = yy + i * QK_K + y_offset;
            const uint8_t * q = qs_base + bi * (QK_K / 4) + q_offset;

            const uint32_t * a = (const uint32_t *)(scales_base + bi * (QK_K / 16) + s_offset);
            aux[0] = a[0] & 0x0f0f0f0f;
            aux[1] = a[1] & 0x0f0f0f0f;
            aux[2] = (a[0] >> 4) & 0x0f0f0f0f;
            aux[3] = (a[1] >> 4) & 0x0f0f0f0f;

            float sum1 = 0, sum2 = 0;
            for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
                sum1 += y[l+ 0] * d[0] * ((q[l+ 0] >> 0) & 3)
                      + y[l+32] * d[2] * ((q[l+ 0] >> 2) & 3)
                      + y[l+64] * d[4] * ((q[l+ 0] >> 4) & 3)
                      + y[l+96] * d[6] * ((q[l+ 0] >> 6) & 3)
                      + y[l+16] * d[1] * ((q[l+16] >> 0) & 3)
                      + y[l+48] * d[3] * ((q[l+16] >> 2) & 3)
                      + y[l+80] * d[5] * ((q[l+16] >> 4) & 3)
                      +y[l+112] * d[7] * ((q[l+16] >> 6) & 3);
                sum2 += y[l+ 0] * m[0] + y[l+32] * m[2] + y[l+64] * m[4] + y[ l+96] * m[6]
                      + y[l+16] * m[1] + y[l+48] * m[3] + y[l+80] * m[5] + y[l+112] * m[7];

            }
            tmp += dall * sum1 - dmin * sum2;
        }
    }
#else
    GGML_UNUSED(vx);
    GGML_UNUSED(yy);
    GGML_UNUSED(ncols);
    GGML_UNUSED(item_ct1);
    GGML_ABORT("Q2_K reorder DMMV not supported for QK_K != 256");
#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q3_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q3_K * x = (const block_q3_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256

    const uint16_t kmask1 = 0x0303;
    const uint16_t kmask2 = 0x0f0f;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int n  = K_QUANTS_PER_ITERATION;               // iterations in the inner loop
    const int step = 16/K_QUANTS_PER_ITERATION;
    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = n*in;                                 // 0...15 or 0...14 in steps of 2

    uint16_t utmp[4];
    const int8_t * s = (const int8_t *)utmp;

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const uint8_t * h = x[i].hmask + l0;
        const float d = x[i].d;

        for (int im = 0; im < 2; ++im) {
            const int q_offset =  32*im + l0;
            const int y_offset = 128*im + l0;
            const uint16_t s_shift = 4*im;
            const uint8_t m = 1 << (4*im);

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * q = x[i].qs + q_offset;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            utmp[0] = ((a[0] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 0)) & kmask1) << 4);
            utmp[1] = ((a[1] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 0)) & kmask1) << 4);
            utmp[2] = ((a[2] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 2)) & kmask1) << 4);
            utmp[3] = ((a[3] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 2)) & kmask1) << 4);

            float sum = 0;
            for (int l = 0; l < n; ++l) {
                sum += y[l+ 0] * (s[0] - 32) * (((q[l] >> 0) & 3) - (h[l] & (m << 0) ? 0 : 4))
                     + y[l+32] * (s[2] - 32) * (((q[l] >> 2) & 3) - (h[l] & (m << 1) ? 0 : 4))
                     + y[l+64] * (s[4] - 32) * (((q[l] >> 4) & 3) - (h[l] & (m << 2) ? 0 : 4))
                     + y[l+96] * (s[6] - 32) * (((q[l] >> 6) & 3) - (h[l] & (m << 3) ? 0 : 4));
                sum += y[l+16] * (s[1] - 32) * (((q[l+16] >> 0) & 3) - (h[l+16] & (m << 0) ? 0 : 4))
                     + y[l+48] * (s[3] - 32) * (((q[l+16] >> 2) & 3) - (h[l+16] & (m << 1) ? 0 : 4))
                     + y[l+80] * (s[5] - 32) * (((q[l+16] >> 4) & 3) - (h[l+16] & (m << 2) ? 0 : 4))
                    + y[l+112] * (s[7] - 32) * (((q[l+16] >> 6) & 3) - (h[l+16] & (m << 3) ? 0 : 4));
            }
            tmp += d * sum;
        }

    }
#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15 or 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0....1 or 0...3
    const int offset = tid * K_QUANTS_PER_ITERATION;         // 0...15 or 0...14
    const int in = offset/8;                                 // 0 or 1
    const int im = offset%8;                                 // 0...7

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y = yy + i * QK_K + offset;
        const uint8_t * q = x[i].qs + offset;
        const uint8_t * s = x[i].scales;

        const float dall = (float)x[i].d;

        float sum = 0;
        for (int l = 0; l < K_QUANTS_PER_ITERATION; ++l) {
            const uint8_t hl = x[i].hmask[im+l] >> in;
            const uint8_t ql = q[l];
            sum += y[l+ 0] * dall * ((s[0] & 0xF) - 8) * ((int8_t)((ql >> 0) & 3) - ((hl >> 0) & 1 ? 0 : 4))
                 + y[l+16] * dall * ((s[0] >>  4) - 8) * ((int8_t)((ql >> 2) & 3) - ((hl >> 2) & 1 ? 0 : 4))
                 + y[l+32] * dall * ((s[1] & 0xF) - 8) * ((int8_t)((ql >> 4) & 3) - ((hl >> 4) & 1 ? 0 : 4))
                 + y[l+48] * dall * ((s[1] >>  4) - 8) * ((int8_t)((ql >> 6) & 3) - ((hl >> 6) & 1 ? 0 : 4));
        }
        tmp += sum;
    }
#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q3_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * (QK_K/4)] [hmask: nb * (QK_K/8)] [scales: nb * 12] [d: nb * sizeof(half)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t   * qs_base     = (const uint8_t *)vx;
    const uint8_t   * hmask_base  = qs_base + (size_t)nb * (QK_K / 4);
    const uint8_t   * scales_base = hmask_base + (size_t)nb * (QK_K / 8);
    const sycl::half * d_base     = (const sycl::half *)(scales_base + (size_t)nb * 12);

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256

    const uint16_t kmask1 = 0x0303;
    const uint16_t kmask2 = 0x0f0f;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int n  = K_QUANTS_PER_ITERATION;               // iterations in the inner loop
    const int step = 16/K_QUANTS_PER_ITERATION;
    const int in = tid % step;                           // 0...15 or 0...7

    const int l0 = n*in;                                 // 0...15 or 0...14 in steps of 2

    uint16_t utmp[4];
    const int8_t * s = (const int8_t *)utmp;

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const uint8_t * h  = hmask_base + bi * (QK_K / 8) + l0;

        const float d = d_base[bi];

        for (int im = 0; im < 2; ++im) {
            const int q_offset =  32*im + l0;
            const int y_offset = 128*im + l0;
            const uint16_t s_shift = 4*im;
            const uint8_t m = 1 << (4*im);

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * q  = qs_base + bi * (QK_K / 4) + q_offset;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * 12);
            utmp[0] = ((a[0] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 0)) & kmask1) << 4);
            utmp[1] = ((a[1] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 0)) & kmask1) << 4);
            utmp[2] = ((a[2] >> s_shift) & kmask2) | (((a[4] >> (s_shift + 2)) & kmask1) << 4);
            utmp[3] = ((a[3] >> s_shift) & kmask2) | (((a[5] >> (s_shift + 2)) & kmask1) << 4);

            float sum = 0;
            for (int l = 0; l < n; ++l) {
                sum += y[l+ 0] * (s[0] - 32) * (((q[l] >> 0) & 3) - (h[l] & (m << 0) ? 0 : 4))
                     + y[l+32] * (s[2] - 32) * (((q[l] >> 2) & 3) - (h[l] & (m << 1) ? 0 : 4))
                     + y[l+64] * (s[4] - 32) * (((q[l] >> 4) & 3) - (h[l] & (m << 2) ? 0 : 4))
                     + y[l+96] * (s[6] - 32) * (((q[l] >> 6) & 3) - (h[l] & (m << 3) ? 0 : 4));
                sum += y[l+16] * (s[1] - 32) * (((q[l+16] >> 0) & 3) - (h[l+16] & (m << 0) ? 0 : 4))
                     + y[l+48] * (s[3] - 32) * (((q[l+16] >> 2) & 3) - (h[l+16] & (m << 1) ? 0 : 4))
                     + y[l+80] * (s[5] - 32) * (((q[l+16] >> 4) & 3) - (h[l+16] & (m << 2) ? 0 : 4))
                    + y[l+112] * (s[7] - 32) * (((q[l+16] >> 6) & 3) - (h[l+16] & (m << 3) ? 0 : 4));
            }
            tmp += d * sum;
        }
    }
#else
    GGML_UNUSED(vx);
    GGML_UNUSED(yy);
    GGML_UNUSED(ncols);
    GGML_UNUSED(item_ct1);
    GGML_ABORT("Q3_K reorder DMMV not supported for QK_K != 256");
#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q4_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q4_K * x = (const block_q4_K *)vx + ib0;

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 8/K_QUANTS_PER_ITERATION;           // 8 or 4

    const int il_base = tid/step;                        // 0 or 1 (was 0...3)
    const int ir  = tid - step*il_base;                  // 0...7 or 0...3
    const int n   = 2 * K_QUANTS_PER_ITERATION;          // 2 or 4

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

#if K_QUANTS_PER_ITERATION == 2
    uint32_t q32[4];
    const uint8_t * q4 = (const uint8_t *)q32;
#else
    uint16_t q16[4];
    const uint8_t * q4 = (const uint8_t *)q16;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const float   * y1 = yy + i*QK_K + y_offset;
            const float   * y2 = y1 + 128;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

#if K_QUANTS_PER_ITERATION == 2
            const uint32_t * q1 = (const uint32_t *)(x[i].qs + q_offset);
            const uint32_t * q2 = q1 + 16;

            q32[0] = q1[0] & 0x0f0f0f0f;
            q32[1] = q1[0] & 0xf0f0f0f0;
            q32[2] = q2[0] & 0x0f0f0f0f;
            q32[3] = q2[0] & 0xf0f0f0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 4; ++l) {
                s.x() += y1[l] * q4[l + 0]; s.y() += y1[l + 32] * q4[l + 4];
                s.z() += y2[l] * q4[l + 8]; s.w() += y2[l + 32] * q4[l + 12];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f / 16.f +
                           s.z() * sc[4] + s.w() * sc[5] * 1.f / 16.f) -
                   dmin * smin;
#else
            const uint16_t * q1 = (const uint16_t *)(x[i].qs + q_offset);
            const uint16_t * q2 = q1 + 32;

            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[0] & 0xf0f0;
            q16[2] = q2[0] & 0x0f0f;
            q16[3] = q2[0] & 0xf0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 2; ++l) {
                s.x() += y1[l] * q4[l+0]; s.y() += y1[l+32] * q4[l+2];
                s.z() += y2[l] * q4[l+4]; s.w() += y2[l+32] * q4[l+6];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f/16.f + s.z() * sc[4] + s.w() * sc[5] * 1.f/16.f) - dmin * smin;
#endif
        }

    }
#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);

    const int step = tid * K_QUANTS_PER_ITERATION;

    uint16_t aux16[2];
    const uint8_t * s = (const uint8_t *)aux16;

    float tmp = 0;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const uint8_t * q = x[i].qs + step;
        const float   * y = yy + i*QK_K + step;
        const uint16_t * a = (const uint16_t *)x[i].scales;
        aux16[0] = a[0] & 0x0f0f;
        aux16[1] = (a[0] >> 4) & 0x0f0f;
        const float d = (float)x[i].dm[0];
        const float m = (float)x[i].dm[1];
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * (d * s[0] * (q[j+ 0] & 0xF) - m * s[2])
                 + y[j+16] * (d * s[0] * (q[j+16] & 0xF) - m * s[2])
                 + y[j+32] * (d * s[1] * (q[j+ 0] >>  4) - m * s[3])
                 + y[j+48] * (d * s[1] * (q[j+16] >>  4) - m * s[3]);
        }
        tmp += sum;
    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q4_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * QK_K/2] [scales: nb * K_SCALE_SIZE] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * scales_base = qs_base + (size_t)nb * (QK_K / 2);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * K_SCALE_SIZE);

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0,1

    const int step = 8/K_QUANTS_PER_ITERATION;           // 8 or 4

    const int il_base = tid/step;                        // 0 or 1 (was 0...3)
    const int ir  = tid - step*il_base;                  // 0...7 or 0...3
    const int n   = 2 * K_QUANTS_PER_ITERATION;          // 2 or 4

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

#if K_QUANTS_PER_ITERATION == 2
    uint32_t q32[4];
    const uint8_t * q4 = (const uint8_t *)q32;
#else
    uint16_t q16[4];
    const uint8_t * q4 = (const uint8_t *)q16;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const float   * y1 = yy + i*QK_K + y_offset;
            const float   * y2 = y1 + 128;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

#if K_QUANTS_PER_ITERATION == 2
            const uint32_t * q1 = (const uint32_t *)(qs_base + bi * (QK_K / 2) + q_offset);
            const uint32_t * q2 = q1 + 16;

            q32[0] = q1[0] & 0x0f0f0f0f;
            q32[1] = q1[0] & 0xf0f0f0f0;
            q32[2] = q2[0] & 0x0f0f0f0f;
            q32[3] = q2[0] & 0xf0f0f0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 4; ++l) {
                s.x() += y1[l] * q4[l + 0]; s.y() += y1[l + 32] * q4[l + 4];
                s.z() += y2[l] * q4[l + 8]; s.w() += y2[l + 32] * q4[l + 12];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f / 16.f +
                           s.z() * sc[4] + s.w() * sc[5] * 1.f / 16.f) -
                   dmin * smin;
#else
            const uint16_t * q1 = (const uint16_t *)(qs_base + bi * (QK_K / 2) + q_offset);
            const uint16_t * q2 = q1 + 32;

            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[0] & 0xf0f0;
            q16[2] = q2[0] & 0x0f0f;
            q16[3] = q2[0] & 0xf0f0;

            sycl::float4 s = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            for (int l = 0; l < 2; ++l) {
                s.x() += y1[l] * q4[l+0]; s.y() += y1[l+32] * q4[l+2];
                s.z() += y2[l] * q4[l+4]; s.w() += y2[l+32] * q4[l+6];
                smin += y1[l] * sc[2] + y1[l+32] * sc[3] + y2[l] * sc[6] + y2[l+32] * sc[7];
            }
            tmp += dall * (s.x() * sc[0] + s.y() * sc[1] * 1.f/16.f + s.z() * sc[4] + s.w() * sc[5] * 1.f/16.f) - dmin * smin;
#endif
        }

    }
#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);

    const int step = tid * K_QUANTS_PER_ITERATION;

    uint16_t aux16[2];
    const uint8_t * s = (const uint8_t *)aux16;

    float tmp = 0;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const uint8_t * q = qs_base + bi * (QK_K / 2) + step;
        const float   * y = yy + i*QK_K + step;
        const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
        aux16[0] = a[0] & 0x0f0f;
        aux16[1] = (a[0] >> 4) & 0x0f0f;
        const sycl::half2 dm_val = dm_base[bi];
        const float d = (float)dm_val[0];
        const float m = (float)dm_val[1];
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * (d * s[0] * (q[j+ 0] & 0xF) - m * s[2])
                 + y[j+16] * (d * s[0] * (q[j+16] & 0xF) - m * s[2])
                 + y[j+32] * (d * s[1] * (q[j+ 0] >>  4) - m * s[3])
                 + y[j+48] * (d * s[1] * (q[j+16] >>  4) - m * s[3]);
        }
        tmp += sum;
    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q5_k(const void *__restrict__ vx,
                                        const float *__restrict__ yy,
                                        float *__restrict__ dst,
                                        const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q5_K * x = (const block_q5_K *)vx + ib0;

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid = item_ct1.get_local_id(2) / 2; // 0...7
    const int ix = item_ct1.get_local_id(2) % 2;

    const int il_base = tid/4;     // 0 or 1 (was 0...3)
    const int ir  = tid - 4*il_base;// 0...3
    const int n   = 2;

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

    uint16_t q16[8];
    const uint8_t * q4 = (const uint8_t *)q16;

    for (int i = ix; i < num_blocks_per_row; i += 2) {

        const uint8_t * qh  = x[i].qh + l0;
        const float dall = x[i].dm[0];
        const float dmin = x[i].dm[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const uint8_t hm1  = 1 << (2*im);
            const uint8_t hm2  = hm1 << 4;

            const uint8_t * ql1 = x[i].qs + q_offset;
            const float   * y1  = yy + i*QK_K + y_offset;
            const float   * y2  = y1 + 128;

            const uint16_t * a = (const uint16_t *)x[i].scales;
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

            sycl::float4 sum = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            const uint16_t * q1 = (const uint16_t *)ql1;
            const uint16_t * q2 = q1 + 32;
            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[8] & 0x0f0f;
            q16[2] = (q1[0] >> 4) & 0x0f0f;
            q16[3] = (q1[8] >> 4) & 0x0f0f;
            q16[4] = q2[0] & 0x0f0f;
            q16[5] = q2[8] & 0x0f0f;
            q16[6] = (q2[0] >> 4) & 0x0f0f;
            q16[7] = (q2[8] >> 4) & 0x0f0f;
            for (int l = 0; l < n; ++l) {
                sum.x() +=
                    y1[l + 0] * (q4[l + 0] + (qh[l + 0] & (hm1 << 0) ? 16 : 0)) +
                    y1[l + 16] * (q4[l + 2] + (qh[l + 16] & (hm1 << 0) ? 16 : 0));
                sum.y() +=
                    y1[l + 32] * (q4[l + 4] + (qh[l + 0] & (hm1 << 1) ? 16 : 0)) +
                    y1[l + 48] * (q4[l + 6] + (qh[l + 16] & (hm1 << 1) ? 16 : 0));
                sum.z() +=
                    y2[l + 0] * (q4[l + 8] + (qh[l + 0] & (hm2 << 0) ? 16 : 0)) +
                    y2[l + 16] * (q4[l + 10] + (qh[l + 16] & (hm2 << 0) ? 16 : 0));
                sum.w() +=
                    y2[l + 32] * (q4[l + 12] + (qh[l + 0] & (hm2 << 1) ? 16 : 0)) +
                    y2[l + 48] * (q4[l + 14] + (qh[l + 16] & (hm2 << 1) ? 16 : 0));
                smin += (y1[l] + y1[l+16]) * sc[2] + (y1[l+32] + y1[l+48]) * sc[3]
                      + (y2[l] + y2[l+16]) * sc[6] + (y2[l+32] + y2[l+48]) * sc[7];
            }
            tmp += dall * (sum.x() * sc[0] + sum.y() * sc[1] + sum.z() * sc[4] +
                           sum.w() * sc[5]) -
                   dmin * smin;
        }
    }

#else
    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...15
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);
    const int step = tid * K_QUANTS_PER_ITERATION;
    const int im = step/8;
    const int in = step%8;

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const uint8_t * q = x[i].qs + step;
        const int8_t  * s = x[i].scales;
        const float   * y = yy + i*QK_K + step;
        const float     d = x[i].d;
        float sum = 0.f;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            const uint8_t h = x[i].qh[in+j] >> im;
            sum += y[j+ 0] * d * s[0] * ((q[j+ 0] & 0xF) - ((h >> 0) & 1 ? 0 : 16))
                 + y[j+16] * d * s[1] * ((q[j+16] & 0xF) - ((h >> 2) & 1 ? 0 : 16))
                 + y[j+32] * d * s[2] * ((q[j+ 0] >>  4) - ((h >> 4) & 1 ? 0 : 16))
                 + y[j+48] * d * s[3] * ((q[j+16] >>  4) - ((h >> 6) & 1 ? 0 : 16));
        }
        tmp += sum;
    }
#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q5_k_reorder(const void *__restrict__ vx,
                                                const float *__restrict__ yy,
                                                float *__restrict__ dst,
                                                const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;
    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [qs: nb * QK_K/2] [qh: nb * QK_K/8] [scales: nb * K_SCALE_SIZE] [dm: nb * sizeof(half2)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t     * qs_base     = (const uint8_t *)vx;
    const uint8_t     * qh_base     = qs_base + (size_t)nb * (QK_K / 2);
    const uint8_t     * scales_base = qh_base + (size_t)nb * (QK_K / 8);
    const sycl::half2 * dm_base     = (const sycl::half2 *)(scales_base + (size_t)nb * K_SCALE_SIZE);

    float tmp = 0; // partial sum for thread in warp

#if QK_K == 256
    const uint16_t kmask1 = 0x3f3f;
    const uint16_t kmask2 = 0x0f0f;
    const uint16_t kmask3 = 0xc0c0;

    const int tid = item_ct1.get_local_id(2) / 2; // 0...15
    const int ix = item_ct1.get_local_id(2) % 2;

    const int il_base = tid/4;      // 0...3
    const int ir  = tid - 4*il_base;// 0...3
    const int n   = 2;

    const int in = il_base%2;

    const int l0 = n*(2*ir + in);

    uint16_t aux[4];
    const uint8_t * sc = (const uint8_t *)aux;

    uint16_t q16[8];
    const uint8_t * q4 = (const uint8_t *)q16;

    for (int i = ix; i < num_blocks_per_row; i += 2) {
        const int bi = ib0 + i;

        const uint8_t * qh  = qh_base + bi * (QK_K / 8) + l0;
        const sycl::half2 dm_val = dm_base[bi];
        const float dall = dm_val[0];
        const float dmin = dm_val[1];

        for (int im = 0; im < 2; ++im) {
            const int q_offset = 32*im + l0;
            const int y_offset = 64*im + l0;

            const uint8_t hm1  = 1 << (2*im);
            const uint8_t hm2  = hm1 << 4;

            const uint8_t * ql1 = qs_base + bi * (QK_K / 2) + q_offset;
            const float   * y1  = yy + i*QK_K + y_offset;
            const float   * y2  = y1 + 128;

            const uint16_t * a = (const uint16_t *)(scales_base + bi * K_SCALE_SIZE);
            aux[0] = a[im+0] & kmask1;
            aux[1] = a[im+2] & kmask1;
            aux[2] = ((a[im+4] >> 0) & kmask2) | ((a[im+0] & kmask3) >> 2);
            aux[3] = ((a[im+4] >> 4) & kmask2) | ((a[im+2] & kmask3) >> 2);

            sycl::float4 sum = {0.f, 0.f, 0.f, 0.f};
            float smin = 0;
            const uint16_t * q1 = (const uint16_t *)ql1;
            const uint16_t * q2 = q1 + 32;
            q16[0] = q1[0] & 0x0f0f;
            q16[1] = q1[8] & 0x0f0f;
            q16[2] = (q1[0] >> 4) & 0x0f0f;
            q16[3] = (q1[8] >> 4) & 0x0f0f;
            q16[4] = q2[0] & 0x0f0f;
            q16[5] = q2[8] & 0x0f0f;
            q16[6] = (q2[0] >> 4) & 0x0f0f;
            q16[7] = (q2[8] >> 4) & 0x0f0f;
            for (int l = 0; l < n; ++l) {
                sum.x() +=
                    y1[l + 0] * (q4[l + 0] + (qh[l + 0] & (hm1 << 0) ? 16 : 0)) +
                    y1[l + 16] * (q4[l + 2] + (qh[l + 16] & (hm1 << 0) ? 16 : 0));
                sum.y() +=
                    y1[l + 32] * (q4[l + 4] + (qh[l + 0] & (hm1 << 1) ? 16 : 0)) +
                    y1[l + 48] * (q4[l + 6] + (qh[l + 16] & (hm1 << 1) ? 16 : 0));
                sum.z() +=
                    y2[l + 0] * (q4[l + 8] + (qh[l + 0] & (hm2 << 0) ? 16 : 0)) +
                    y2[l + 16] * (q4[l + 10] + (qh[l + 16] & (hm2 << 0) ? 16 : 0));
                sum.w() +=
                    y2[l + 32] * (q4[l + 12] + (qh[l + 0] & (hm2 << 1) ? 16 : 0)) +
                    y2[l + 48] * (q4[l + 14] + (qh[l + 16] & (hm2 << 1) ? 16 : 0));
                smin += (y1[l] + y1[l+16]) * sc[2] + (y1[l+32] + y1[l+48]) * sc[3]
                      + (y2[l] + y2[l+16]) * sc[6] + (y2[l+32] + y2[l+48]) * sc[7];
            }
            tmp += dall * (sum.x() * sc[0] + sum.y() * sc[1] + sum.z() * sc[4] +
                           sum.w() * sc[5]) -
                   dmin * smin;
        }
    }
#else
    // The reordered Q5_K layout is only produced for QK_K == 256.
#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q6_k(const void * __restrict__ vx, const float * __restrict__ yy, float * __restrict__ dst, const int ncols, int nrows,
                                        const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    const block_q6_K * x = (const block_q6_K *)vx + ib0;

#if QK_K == 256

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0, 1

    const int step = 16/K_QUANTS_PER_ITERATION;          // 16 or 8

    const int in = tid % step;                           // 0...15 or 0...7

#if K_QUANTS_PER_ITERATION == 1
    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15
    const int is = 0;
#else
    const int l0 = 4 * in;                               // 0, 4, 8, ..., 28
    const int is = in / 4;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {

        const float d = x[i].d;

        for (int im = 0; im < 2; ++im) {
            const int ql_offset = 64*im + l0;
            const int qh_offset = 32*im + l0;
            const int s_offset  =  8*im + is;
            const int y_offset = 128*im + l0;

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * ql = x[i].ql + ql_offset;
            const uint8_t * qh = x[i].qh + qh_offset;
            const int8_t  * s  = x[i].scales + s_offset;

#if K_QUANTS_PER_ITERATION == 1
            float sum = y[ 0] * s[0] * d * ((int8_t)((ql[ 0] & 0xF) | ((qh[ 0] & 0x03) << 4)) - 32)
                      + y[16] * s[1] * d * ((int8_t)((ql[16] & 0xF) | ((qh[16] & 0x03) << 4)) - 32)
                      + y[32] * s[2] * d * ((int8_t)((ql[32] & 0xF) | ((qh[ 0] & 0x0c) << 2)) - 32)
                      + y[48] * s[3] * d * ((int8_t)((ql[48] & 0xF) | ((qh[16] & 0x0c) << 2)) - 32)
                      + y[64] * s[4] * d * ((int8_t)((ql[ 0]  >> 4) | ((qh[ 0] & 0x30) >> 0)) - 32)
                      + y[80] * s[5] * d * ((int8_t)((ql[16]  >> 4) | ((qh[16] & 0x30) >> 0)) - 32)
                      + y[96] * s[6] * d * ((int8_t)((ql[32]  >> 4) | ((qh[ 0] & 0xc0) >> 2)) - 32)
                      +y[112] * s[7] * d * ((int8_t)((ql[48]  >> 4) | ((qh[16] & 0xc0) >> 2)) - 32);
            tmp += sum;
#else
            float sum = 0;
            for (int l = 0; l < 4; ++l) {
                sum += y[l+ 0] * s[0] * d * ((int8_t)((ql[l+ 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32)
                     + y[l+32] * s[2] * d * ((int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
                     + y[l+64] * s[4] * d * ((int8_t)((ql[l+ 0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32)
                     + y[l+96] * s[6] * d * ((int8_t)((ql[l+32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            tmp += sum;
#endif
        }

    }

#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0...3

    const int step = tid * K_QUANTS_PER_ITERATION;

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {

        const float   * y  = yy + i * QK_K + step;
        const uint8_t * ql = x[i].ql + step;
        const uint8_t * qh = x[i].qh + step;
        const int8_t  * s  = x[i].scales;

        const float d = x[i+0].d;

        float sum = 0;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * s[0] * d * ((int8_t)((ql[j+ 0] & 0xF) | ((qh[j] & 0x03) << 4)) - 32)
                 + y[j+16] * s[1] * d * ((int8_t)((ql[j+16] & 0xF) | ((qh[j] & 0x0c) << 2)) - 32)
                 + y[j+32] * s[2] * d * ((int8_t)((ql[j+ 0] >>  4) | ((qh[j] & 0x30) >> 0)) - 32)
                 + y[j+48] * s[3] * d * ((int8_t)((ql[j+16] >>  4) | ((qh[j] & 0xc0) >> 2)) - 32);
        }
        tmp += sum;

    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

static void dequantize_mul_mat_vec_q6_k_reorder(const void * __restrict__ vx, const float * __restrict__ yy, float * __restrict__ dst, const int ncols, int nrows,
                                                const sycl::nd_item<3> &item_ct1) {

    static_assert(16%K_QUANTS_PER_ITERATION == 0, "16 must be divisible by K_QUANTS_PER_ITERATION");

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);
    if (row >= nrows) return;

    const int num_blocks_per_row = ncols / QK_K;
    const int ib0 = row*num_blocks_per_row;

    // SOA base pointers for the reordered layout:
    //   [ql: nb * QK_K/2] [qh: nb * QK_K/4] [scales: nb * QK_K/16] [d: nb * sizeof(half)]
    const int nb = nrows * num_blocks_per_row;
    const uint8_t   * ql_base     = (const uint8_t *)vx;
    const uint8_t   * qh_base     = ql_base + (size_t)nb * (QK_K / 2);
    const int8_t    * scales_base = (const int8_t *)(qh_base + (size_t)nb * (QK_K / 4));
    const sycl::half * d_base     = (const sycl::half *)((const uint8_t *)scales_base + (size_t)nb * (QK_K / 16));

#if QK_K == 256

    const int tid =
        item_ct1.get_local_id(2) / K_QUANTS_PER_ITERATION; // 0...7 or 0...15
    const int ix =
        item_ct1.get_local_id(2) % K_QUANTS_PER_ITERATION; // 0 or 0, 1

    const int step = 16/K_QUANTS_PER_ITERATION;          // 16 or 8

    const int in = tid % step;                           // 0...15 or 0...7

#if K_QUANTS_PER_ITERATION == 1
    const int l0 = K_QUANTS_PER_ITERATION*in;            // 0...15
    const int is = 0;
#else
    const int l0 = 4 * in;                               // 0, 4, 8, ..., 28
    const int is = in / 4;
#endif

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const float d = d_base[bi];

        for (int im = 0; im < 2; ++im) {
            const int ql_offset = 64*im + l0;
            const int qh_offset = 32*im + l0;
            const int s_offset  =  8*im + is;
            const int y_offset = 128*im + l0;

            const float   * y  = yy + i * QK_K + y_offset;
            const uint8_t * ql = ql_base + bi * (QK_K / 2) + ql_offset;
            const uint8_t * qh = qh_base + bi * (QK_K / 4) + qh_offset;
            const int8_t  * s  = scales_base + bi * (QK_K / 16) + s_offset;

#if K_QUANTS_PER_ITERATION == 1
            float sum = y[ 0] * s[0] * d * ((int8_t)((ql[ 0] & 0xF) | ((qh[ 0] & 0x03) << 4)) - 32)
                      + y[16] * s[1] * d * ((int8_t)((ql[16] & 0xF) | ((qh[16] & 0x03) << 4)) - 32)
                      + y[32] * s[2] * d * ((int8_t)((ql[32] & 0xF) | ((qh[ 0] & 0x0c) << 2)) - 32)
                      + y[48] * s[3] * d * ((int8_t)((ql[48] & 0xF) | ((qh[16] & 0x0c) << 2)) - 32)
                      + y[64] * s[4] * d * ((int8_t)((ql[ 0]  >> 4) | ((qh[ 0] & 0x30) >> 0)) - 32)
                      + y[80] * s[5] * d * ((int8_t)((ql[16]  >> 4) | ((qh[16] & 0x30) >> 0)) - 32)
                      + y[96] * s[6] * d * ((int8_t)((ql[32]  >> 4) | ((qh[ 0] & 0xc0) >> 2)) - 32)
                      +y[112] * s[7] * d * ((int8_t)((ql[48]  >> 4) | ((qh[16] & 0xc0) >> 2)) - 32);
            tmp += sum;
#else
            float sum = 0;
            for (int l = 0; l < 4; ++l) {
                sum += y[l+ 0] * s[0] * d * ((int8_t)((ql[l+ 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32)
                     + y[l+32] * s[2] * d * ((int8_t)((ql[l+32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32)
                     + y[l+64] * s[4] * d * ((int8_t)((ql[l+ 0]  >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32)
                     + y[l+96] * s[6] * d * ((int8_t)((ql[l+32]  >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32);
            }
            tmp += sum;
#endif
        }

    }

#else

    const int tid = item_ct1.get_local_id(2)/(2*K_QUANTS_PER_ITERATION);  // 0...7
    const int ix  = item_ct1.get_local_id(2)%(2*K_QUANTS_PER_ITERATION);  // 0...3

    const int step = tid * K_QUANTS_PER_ITERATION;

    float tmp = 0; // partial sum for thread in warp

    for (int i = ix; i < num_blocks_per_row; i += 2*K_QUANTS_PER_ITERATION) {
        const int bi = ib0 + i;

        const float   * y  = yy + i * QK_K + step;
        const uint8_t * ql = ql_base + bi * (QK_K / 2) + step;
        const uint8_t * qh = qh_base + bi * (QK_K / 4) + step;
        const int8_t  * s  = scales_base + bi * (QK_K / 16);

        const float d = d_base[bi];

        float sum = 0;
        for (int j = 0; j < K_QUANTS_PER_ITERATION; ++j) {
            sum += y[j+ 0] * s[0] * d * ((int8_t)((ql[j+ 0] & 0xF) | ((qh[j] & 0x03) << 4)) - 32)
                 + y[j+16] * s[1] * d * ((int8_t)((ql[j+16] & 0xF) | ((qh[j] & 0x0c) << 2)) - 32)
                 + y[j+32] * s[2] * d * ((int8_t)((ql[j+ 0] >>  4) | ((qh[j] & 0x30) >> 0)) - 32)
                 + y[j+48] * s[3] * d * ((int8_t)((ql[j+16] >>  4) | ((qh[j] & 0xc0) >> 2)) - 32);
        }
        tmp += sum;

    }

#endif

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (tid == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qr, dequantize_kernel_t dequantize_kernel>
static void launch_dequantize_mul_mat_vec(const void *vx, const dfloat *y, float *dst,
                                          const int ncols, const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    // the number of rows may exceed maximum grid size in the y or z dimensions, use the x dimension instead
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec<qk, qr, dequantize_kernel>(
                    vx, y, dst, ncols, nrows, item_ct1);
            });
    }
}

template <int qk, int qr, int qbytes, dequantize_kernel_t_reorder dequantize_kernel>
static void launch_dequantize_mul_mat_vec_reorder(const void *vx, const dfloat *y, float *dst,
                                                  const int ncols, const int nrows,
                                                  dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % GGML_SYCL_DMMV_X == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    // the number of rows may exceed maximum grid size in the y or z dimensions, use the x dimension instead
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                dequantize_mul_mat_vec_reorder<qk, qr, qbytes, dequantize_kernel>(
                    vx, y, dst, ncols, nrows, item_ct1);
            });
    }
}

template <int ny, auto kernel>
static void launch_dequantize_mul_mat_vec_k(const void *vx, const float *y, float *dst,
                                            const int ncols, const int nrows,
                                            dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + ny - 1) / ny;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, ny, WARP_SIZE);
    stream->parallel_for(
        sycl::nd_range<3>(block_nums * block_dims, block_dims),
        [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            kernel(vx, y, dst, ncols, nrows, item_ct1);
        });
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
using ggml_sycl_esimd::GGML_SYCL_DMMV_ESIMD_WG_SIZE;

// policies for dequantize_mul_mat_vec_reorder_esimd: row mapping and what to do with the two sums
// plain mat-vec: a work-group owns two consecutive rows of one matrix
struct esimd_dmmv_row_pair_policy {
    const void * vx;
    float *      dst;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        dst[row_a(g)] = sum_a;
        if (has_b(g, nrows)) {
            dst[row_b(g)] = sum_b;
        }
    }
};

// fused gate+up+GLU: a work-group owns one row of both matrices; a is the gate, b the up
struct esimd_dmmv_glu_policy {
    const void * vgate;
    const void * vup;
    float *      dst;
    ggml_glu_op  glu_op;

    ESIMD_INLINE const void * w_a() const { return vgate; }
    ESIMD_INLINE const void * w_b() const { return vup; }

    ESIMD_INLINE int  row_a(int g) const { return g; }
    ESIMD_INLINE int  row_b(int g) const { return g; }
    ESIMD_INLINE bool has_b(int, int) const { return true; } // up always contributes

    ESIMD_INLINE void epilogue(int g, int, float gate, float up) const {
        using namespace sycl::ext::intel::esimd;

        // SwiGLU: silu(gate)*up = gate*sigmoid(gate)*up. GEGLU's tanh form reduces
        // to the same shape via tanh(y) = 2*sigmoid(2y) - 1, so only the sigmoid
        // argument differs. sigmoid via exp2 (width-1 simd is a degenerate case for
        // the EM pipe, so broadcast to 16 lanes); lane 0 holds the result.
        const float GELU_COEF_A    = 0.044715f;
        const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        const float NEG_LOG2E      = -1.44269504088896341f;

        const float arg = (glu_op == GGML_GLU_OP_GEGLU) ?
            2.0f * SQRT_2_OVER_PI * gate * (1.0f + GELU_COEF_A * gate * gate) :
            gate;

        simd<float, 16> t = arg * NEG_LOG2E;
        simd<float, 16> e = exp2(t);
        dst[g] = gate / (1.0f + e[0]) * up;
    }
};

// generic reordered dequantize-matvec: each work-group owns a pair of rows chosen by the policy
// and updates one 32-wide accumulator per row
template <ggml_type T, typename Policy>
ESIMD_INLINE void dequantize_mul_mat_vec_reorder_esimd(
        const Policy & policy, const float * y,
        const int ncols, const int nrows,
        sycl::local_accessor<float, 1> lmem,
        const sycl::nd_item<1> & it) {
    using namespace sycl::ext::intel::esimd;
    using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

    const int    num_blocks_per_row = ncols / QK_K;
    const size_t nb = (size_t) nrows * num_blocks_per_row;
    const auto   pa = traits::make_ptrs(policy.w_a(), nb);
    const auto   pb = traits::make_ptrs(policy.w_b(), nb);

    const int  tid   = it.get_local_id(0);
    const int  g     = it.get_group(0);
    const int  row_a = policy.row_a(g);
    const int  row_b = policy.row_b(g);
    const bool has_b = policy.has_b(g, nrows);

    // one 32-wide accumulator per row (small footprint, no spill)
    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    for (int ib = tid; ib < num_blocks_per_row; ib += GGML_SYCL_DMMV_ESIMD_WG_SIZE) {
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_K);

        const size_t bi_a = (size_t) row_a * num_blocks_per_row + ib;
        const size_t bi_b = (size_t) row_b * num_blocks_per_row + ib;

        traits::mac_pair(pa, bi_a, pb, bi_b, has_b, y_vec, acc_a, acc_b);
    }

    lmem[tid * 2 + 0] = reduce<float>(acc_a, std::plus<>{});
    lmem[tid * 2 + 1] = reduce<float>(acc_b, std::plus<>{});
    it.barrier(sycl::access::fence_space::local_space);

    if (tid == 0) {
        float sum_a = 0.0f;
        float sum_b = 0.0f;
        for (int p = 0; p < GGML_SYCL_DMMV_ESIMD_WG_SIZE; ++p) {
            sum_a += lmem[p * 2 + 0];
            sum_b += lmem[p * 2 + 1];
        }

        policy.epilogue(g, nrows, sum_a, sum_b);
    }
}

static void dequantize_mul_mat_vec_q2_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q2_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q3_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q3_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q4_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q4_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q5_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q5_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

static void dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t)workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<GGML_TYPE_Q6_K>(
                    esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, lmem, it);
            });
    });
}

// Q8_0 SOA reorder layout: [qs: nb*QK8_0] [d: nb*sizeof(half)].
// Process eight blocks per stripe and process remaining blocks one at a time.
template <int NBLK>
ESIMD_INLINE void q8_0_mac_stripe(
        const int8_t * qs_a, const int8_t * qs_b,
        const sycl::half * d_a, const sycl::half * d_b, bool has_b,
        sycl::ext::intel::esimd::simd<float, 32 * NBLK> & y_vec,
        sycl::ext::intel::esimd::simd<float, 32> & acc_a,
        sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
    using namespace sycl::ext::intel::esimd;

    simd<int8_t, 32 * NBLK> qa = block_load<int8_t, 32 * NBLK>(qs_a);
    simd<int8_t, 32 * NBLK> qb = 0;
    // Scale rows can be only 2-byte aligned when nblk_row is odd.
    simd<sycl::half, NBLK>  da = block_load<sycl::half, NBLK>(d_a, element_aligned_tag{});
    simd<sycl::half, NBLK>  db = 0;
    if (has_b) {
        qb = block_load<int8_t, 32 * NBLK>(qs_b);
        db = block_load<sycl::half, NBLK>(d_b, element_aligned_tag{});
    }

    simd<float, NBLK> da_f = convert<float>(da);
    simd<float, NBLK> db_f = convert<float>(db);

#pragma unroll
    for (int s = 0; s < NBLK; ++s) {
        simd<float, 32>  y_s  = y_vec.template select<32, 1>(s * 32);
        simd<int8_t, 32> qa_s = qa.template select<32, 1>(s * 32);
        simd<int8_t, 32> qb_s = qb.template select<32, 1>(s * 32);
        const float sa = da_f[s];
        const float sb = db_f[s];
        acc_a += y_s * (convert<float>(qa_s) * sa);
        acc_b += y_s * (convert<float>(qb_s) * sb);
    }
}

template <int WG, typename Policy>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_reorder_esimd(
        const Policy & policy, const float * y,
        const int ncols, const int nrows,
        sycl::local_accessor<float, 1> lmem,
        const sycl::nd_item<1> & it) {
    using namespace sycl::ext::intel::esimd;

    constexpr int STRIPE = 8;

    const int          nblk_row = ncols / QK8_0;
    const size_t       nb       = (size_t) nrows * nblk_row;
    const int8_t *     qs_a     = (const int8_t *) policy.w_a();
    const int8_t *     qs_b     = (const int8_t *) policy.w_b();
    const sycl::half * d_a      = (const sycl::half *) (qs_a + nb * QK8_0);
    const sycl::half * d_b      = (const sycl::half *) (qs_b + nb * QK8_0);

    const int  tid   = it.get_local_id(0);
    const int  g     = it.get_group(0);
    const bool has_b = policy.has_b(g, nrows);

    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    // Each thread processes one contiguous stripe.
    int ib = 0;
    for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
        const int b = ib + tid * STRIPE;
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<STRIPE>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                                d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    // Distribute remaining blocks across the work-group.
    if (ib + WG * 4 <= nblk_row) {
        const int b = ib + tid * 4;
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<4>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 4;
    }
    if (ib + WG * 2 <= nblk_row) {
        const int b = ib + tid * 2;
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<2>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 2;
    }
    for (int b = ib + tid; b < nblk_row; b += WG) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<1>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    if constexpr (WG == 1) {
        policy.epilogue(g, nrows, reduce<float>(acc_a, std::plus<>{}), reduce<float>(acc_b, std::plus<>{}));
    } else {
        lmem[tid * 2 + 0] = reduce<float>(acc_a, std::plus<>{});
        lmem[tid * 2 + 1] = reduce<float>(acc_b, std::plus<>{});
        it.barrier(sycl::access::fence_space::local_space);

        if (tid == 0) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sum_a += lmem[p * 2 + 0];
                sum_b += lmem[p * 2 + 1];
            }

            policy.epilogue(g, nrows, sum_a, sum_b);
        }
    }
}

template <int WG, typename Policy>
static void q8_0_esimd_launch(const Policy & policy, const float * y, const int ncols, const int nrows,
                              const int workgroups, dpct::queue_ptr stream) {
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_q8_0_reorder_esimd<WG>(policy, y, ncols, nrows, lmem, it);
            });
    });
}

// Scale the work-group with the number of blocks per row.
template <typename Policy>
static void q8_0_esimd_launch_scaled(const Policy & policy, const float * y, const int ncols, const int nrows,
                                     const int workgroups, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);

    const int nblk_row = ncols / QK8_0;
    if (nblk_row >= 64) {
        q8_0_esimd_launch<8>(policy, y, ncols, nrows, workgroups, stream);
    } else if (nblk_row >= 32) {
        q8_0_esimd_launch<4>(policy, y, ncols, nrows, workgroups, stream);
    } else if (nblk_row >= 16) {
        q8_0_esimd_launch<2>(policy, y, ncols, nrows, workgroups, stream);
    } else {
        q8_0_esimd_launch<1>(policy, y, ncols, nrows, workgroups, stream);
    }
}

static void dequantize_mul_mat_vec_q8_0_sycl_reorder_esimd(const void *vx, const float *y,
                                                           float *dst, const int ncols,
                                                           const int nrows,
                                                           dpct::queue_ptr stream) {
    q8_0_esimd_launch_scaled(esimd_dmmv_row_pair_policy{ vx, dst }, y, ncols, nrows, (nrows + 1) / 2, stream);
}

// ESIMD MoE Q8_0 policies: group(0) = row pair or output row g, group(1) = expert slot
struct esimd_moe_q8_0_row_pair_policy {
    const void *         vx_base;
    size_t               expert_weight_stride;
    int                  nrows;
    ggml_sycl_scale_args scale;

    ESIMD_INLINE const void * w_a(int i02) const { return (const char *) vx_base + (size_t) i02 * expert_weight_stride; }
    ESIMD_INLINE const void * w_b(int i02) const { return (const char *) vx_base + (size_t) i02 * expert_weight_stride; }
    ESIMD_INLINE int          row_a(int g) const { return g * 2; }
    ESIMD_INLINE int          row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool         has_b(int g) const { return row_b(g) < nrows; }

    ESIMD_INLINE void zero_slot(int g, float * dst) const {
        dst[row_a(g)] = 0.0f;
        if (has_b(g)) {
            dst[row_b(g)] = 0.0f;
        }
    }

    ESIMD_INLINE void epilogue(int g, int i02, float * dst, float sum_a, float sum_b) const {
        if (scale.data) {
            sum_a *= scale.load(row_a(g), i02);
            if (has_b(g)) {
                sum_b *= scale.load(row_b(g), i02);
            }
        }
        dst[row_a(g)] = sum_a;
        if (has_b(g)) {
            dst[row_b(g)] = sum_b;
        }
    }
};

struct esimd_moe_q8_0_glu_policy {
    const void * vgate_base;
    const void * vup_base;
    size_t       expert_weight_stride;
    int          n_ff;
    ggml_glu_op  glu_op;
    bool         split_gate_up;
    bool         swapped;

    ESIMD_INLINE const void * w_a(int i02) const { return (const char *) vgate_base + (size_t) i02 * expert_weight_stride; }
    ESIMD_INLINE const void * w_b(int i02) const { return (const char *) vup_base + (size_t) i02 * expert_weight_stride; }
    ESIMD_INLINE int          row_a(int g) const { return (split_gate_up && swapped) ? (g + n_ff) : g; }
    ESIMD_INLINE int          row_b(int g) const { return split_gate_up ? (swapped ? g : (g + n_ff)) : g; }
    ESIMD_INLINE bool         has_b(int)   const { return true; }

    ESIMD_INLINE void zero_slot(int g, float * dst) const {
        dst[g] = 0.0f;
    }

    ESIMD_INLINE void epilogue(int g, int, float * dst, float gate, float up) const {
        using namespace sycl::ext::intel::esimd;
        const float GELU_COEF_A    = 0.044715f;
        const float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
        const float NEG_LOG2E      = -1.44269504088896341f;

        const float arg = (glu_op == GGML_GLU_OP_GEGLU) ?
            2.0f * SQRT_2_OVER_PI * gate * (1.0f + GELU_COEF_A * gate * gate) :
            gate;

        simd<float, 16> t = arg * NEG_LOG2E;
        simd<float, 16> e = exp2(t);
        dst[g] = gate / (1.0f + e[0]) * up;
    }
};

template <int WG, typename Policy, int Dims>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_id_reorder_esimd_kernel(
        const Policy & policy, const float * y_base, const int32_t * ids_dev, float * dst_base,
        const int ncols, const int nrows_weight, const int slot, const int tok,
        const size_t ids_token_stride, const size_t dst_row_stride, const size_t dst_token_stride,
        const size_t src1_row_stride, const size_t src1_token_stride,
        sycl::local_accessor<float, 1> lmem, const sycl::nd_item<Dims> & it) {
    using namespace sycl::ext::intel::esimd;
    constexpr int STRIPE = 8;

    const int     tid      = it.get_local_id(0);
    const int     g        = it.get_group(0);
    const int32_t i02      = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
    float *       dst_slot = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);

    if (i02 < 0) {
        if (tid == 0) {
            policy.zero_slot(g, dst_slot);
        }
        return;
    }

    const int          nblk_row = ncols / QK8_0;
    const size_t       nb       = (size_t) nrows_weight * nblk_row;
    const int8_t *     qs_a     = (const int8_t *) policy.w_a(i02);
    const int8_t *     qs_b     = (const int8_t *) policy.w_b(i02);
    const sycl::half * d_a      = (const sycl::half *) (qs_a + nb * QK8_0);
    const sycl::half * d_b      = (const sycl::half *) (qs_b + nb * QK8_0);
    const float *      y        = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

    const bool   has_b  = policy.has_b(g);
    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    int ib = 0;
    for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
        const int b = ib + tid * STRIPE;
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<STRIPE>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                                d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    if (ib + WG * 4 <= nblk_row) {
        const int b = ib + tid * 4;
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<4>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 4;
    }
    if (ib + WG * 2 <= nblk_row) {
        const int b = ib + tid * 2;
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<2>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 2;
    }
    for (int b = ib + tid; b < nblk_row; b += WG) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<1>(qs_a + (base_a + b) * QK8_0, qs_b + (base_b + b) * QK8_0,
                           d_a + base_a + b, d_b + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    if constexpr (WG == 1) {
        policy.epilogue(g, i02, dst_slot, reduce<float>(acc_a, std::plus<>{}), reduce<float>(acc_b, std::plus<>{}));
    } else {
        lmem[tid * 2 + 0] = reduce<float>(acc_a, std::plus<>{});
        lmem[tid * 2 + 1] = reduce<float>(acc_b, std::plus<>{});
        it.barrier(sycl::access::fence_space::local_space);

        if (tid == 0) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sum_a += lmem[p * 2 + 0];
                sum_b += lmem[p * 2 + 1];
            }
            policy.epilogue(g, i02, dst_slot, sum_a, sum_b);
        }
    }
}

template <int WG, typename Policy>
static void q8_0_esimd_id_launch(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                 float * dst_base, const int ncols, const int nrows_weight,
                                 const int workgroups, const int n_experts_used, const int n_tokens,
                                 const size_t ids_token_stride, const size_t dst_row_stride,
                                 const size_t dst_token_stride, const size_t src1_row_stride,
                                 const size_t src1_token_stride, dpct::queue_ptr stream) {
    if (n_tokens == 1) {
        stream->submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG * 2), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t) workgroups * WG, (size_t) n_experts_used),
                                  sycl::range<2>(WG, 1)),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_q8_0_id_reorder_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                        (int) it.get_group(1), 0, 0, dst_row_stride, 0, src1_row_stride, 0, lmem, it);
                });
        });
    } else {
        stream->submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG * 2), h);
            h.parallel_for(
                sycl::nd_range<3>(sycl::range<3>((size_t) workgroups * WG, (size_t) n_experts_used, (size_t) n_tokens),
                                  sycl::range<3>(WG, 1, 1)),
                [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_q8_0_id_reorder_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                        (int) it.get_group(1), (int) it.get_group(2),
                        ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, lmem, it);
                });
        });
    }
}

// Barrier-free multi-row ESIMD MoE Q8_0 kernel: each thread in a 16-thread work-group
// owns an independent output row-pair (or gate+up row), eliminating SLM and barriers for small K.
template <int WG, typename Policy, int Dims>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_id_narrow_esimd_kernel(
        const Policy & policy, const float * y_base, const int32_t * ids_dev, float * dst_base,
        const int ncols, const int nrows_weight, const int n_row_tasks, const int slot, const int tok,
        const size_t ids_token_stride, const size_t dst_row_stride, const size_t dst_token_stride,
        const size_t src1_row_stride, const size_t src1_token_stride, const sycl::nd_item<Dims> & it) {
    using namespace sycl::ext::intel::esimd;
    const int g = (int) it.get_global_id(0);
    if (g >= n_row_tasks) {
        return;
    }
    const int32_t i02      = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
    float *       dst_slot = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);
    if (i02 < 0) {
        policy.zero_slot(g, dst_slot);
        return;
    }

    const int          nblk_row = ncols / QK8_0;
    const size_t       nb       = (size_t) nrows_weight * nblk_row;
    const int8_t *     qs_a     = (const int8_t *) policy.w_a(i02);
    const int8_t *     qs_b     = (const int8_t *) policy.w_b(i02);
    const sycl::half * d_a      = (const sycl::half *) (qs_a + nb * QK8_0);
    const sycl::half * d_b      = (const sycl::half *) (qs_b + nb * QK8_0);
    const float *      y        = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

    const bool   has_b  = policy.has_b(g);
    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    int ib = 0;
    for (; ib + 8 <= nblk_row; ib += 8) {
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK8_0);
        q8_0_mac_stripe<8>(qs_a + (base_a + ib) * QK8_0, qs_b + (base_b + ib) * QK8_0,
                           d_a + base_a + ib, d_b + base_b + ib, has_b, y_vec, acc_a, acc_b);
    }
    if (ib + 4 <= nblk_row) {
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) ib * QK8_0);
        q8_0_mac_stripe<4>(qs_a + (base_a + ib) * QK8_0, qs_b + (base_b + ib) * QK8_0,
                           d_a + base_a + ib, d_b + base_b + ib, has_b, y_vec, acc_a, acc_b);
        ib += 4;
    }
    if (ib + 2 <= nblk_row) {
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) ib * QK8_0);
        q8_0_mac_stripe<2>(qs_a + (base_a + ib) * QK8_0, qs_b + (base_b + ib) * QK8_0,
                           d_a + base_a + ib, d_b + base_b + ib, has_b, y_vec, acc_a, acc_b);
        ib += 2;
    }
    if (ib < nblk_row) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) ib * QK8_0);
        q8_0_mac_stripe<1>(qs_a + (base_a + ib) * QK8_0, qs_b + (base_b + ib) * QK8_0,
                           d_a + base_a + ib, d_b + base_b + ib, has_b, y_vec, acc_a, acc_b);
    }

    policy.epilogue(g, i02, dst_slot, reduce<float>(acc_a, std::plus<>{}), reduce<float>(acc_b, std::plus<>{}));
}

template <int WG, typename Policy>
static void q8_0_esimd_id_launch_narrow(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                        float * dst_base, const int ncols, const int nrows_weight,
                                        const int n_row_tasks, const int n_experts_used, const int n_tokens,
                                        const size_t ids_token_stride, const size_t dst_row_stride,
                                        const size_t dst_token_stride, const size_t src1_row_stride,
                                        const size_t src1_token_stride, dpct::queue_ptr stream) {
    const size_t n_groups = ((size_t) n_row_tasks + WG - 1) / WG;
    if (n_tokens == 1) {
        stream->submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_groups * WG, (size_t) n_experts_used), sycl::range<2>(WG, 1)),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_q8_0_id_narrow_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight, n_row_tasks,
                        (int) it.get_group(1), 0, 0, dst_row_stride, 0, src1_row_stride, 0, it);
                });
        });
    } else {
        stream->submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(n_groups * WG, (size_t) n_experts_used, (size_t) n_tokens),
                                  sycl::range<3>(WG, 1, 1)),
                [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_q8_0_id_narrow_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight, n_row_tasks,
                        (int) it.get_group(1), (int) it.get_group(2),
                        ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, it);
                });
        });
    }
}

template <typename Policy>
static void q8_0_esimd_id_launch_scaled(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                        float * dst_base, const int ncols, const int nrows_weight,
                                        const int workgroups, const int n_experts_used, const int n_tokens,
                                        const size_t ids_token_stride, const size_t dst_row_stride,
                                        const size_t dst_token_stride, const size_t src1_row_stride,
                                        const size_t src1_token_stride, dpct::queue_ptr stream) {
    const int nblk_row = ncols / QK8_0;
    if (nblk_row <= 32 || (n_tokens > 1 && nblk_row <= 128)) {
        q8_0_esimd_id_launch_narrow<16>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                        workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                        dst_token_stride, src1_row_stride, src1_token_stride, stream);
        return;
    }
    if (nblk_row >= 64) {
        q8_0_esimd_id_launch<8>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else if (nblk_row >= 32) {
        q8_0_esimd_id_launch<4>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else if (nblk_row >= 16) {
        q8_0_esimd_id_launch<2>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else {
        q8_0_esimd_id_launch<1>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                dst_token_stride, src1_row_stride, src1_token_stride, stream);
    }
}

// ESIMD fused gate+up+GLU on reordered K-quant SOA weights: one output row (gate
// and up) per work-group, two independent 32-wide accumulators per super-block.
// Reuses the DMMV kernels' dequant+MAC primitive (esimd_reorder_q_traits<T>::mac_pair).
template <ggml_type T>
static void dequantize_mul_mat_vec_glu_reorder_esimd(const void * vx, const void * vgate,
                                                     const float * y, float * dst,
                                                     const int ncols, const int nrows,
                                                     const ggml_glu_op glu_op,
                                                     dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int workgroups = nrows; // one output row (gate+up) per work-group
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * GGML_SYCL_DMMV_ESIMD_WG_SIZE), sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_reorder_esimd<T>(
                    esimd_dmmv_glu_policy{ vgate, vx, dst, glu_op }, y, ncols, nrows, lmem, it);
            });
    });
}

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_reorder_esimd(
    const void * vx_base, const float * y_base, const int32_t * ids_dev,
    float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
    size_t expert_weight_stride, size_t ids_token_stride,
    size_t dst_row_stride, size_t dst_token_stride,
    size_t src1_row_stride, size_t src1_token_stride,
    dpct::queue_ptr stream, ggml_sycl_scale_args scale) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (ncols <= 0 || nrows <= 0 || n_experts_used <= 0 || n_tokens <= 0 || ncols % QK8_0 != 0) {
        return false;
    }
    if ((expert_weight_stride % 16) != 0 || ((uintptr_t) vx_base % 16) != 0 ||
        ((uintptr_t) y_base % 16) != 0 || (src1_row_stride % 16) != 0 || (src1_token_stride % 16) != 0) {
        return false;
    }
    q8_0_esimd_id_launch_scaled(
        esimd_moe_q8_0_row_pair_policy{ vx_base, expert_weight_stride, nrows, scale },
        y_base, ids_dev, dst_base, ncols, nrows, (nrows + 1) / 2, n_experts_used, n_tokens,
        ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
    return true;
#else
    GGML_UNUSED(vx_base); GGML_UNUSED(y_base); GGML_UNUSED(ids_dev); GGML_UNUSED(dst_base);
    GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(n_experts_used); GGML_UNUSED(n_tokens);
    GGML_UNUSED(expert_weight_stride); GGML_UNUSED(ids_token_stride); GGML_UNUSED(dst_row_stride);
    GGML_UNUSED(dst_token_stride); GGML_UNUSED(src1_row_stride); GGML_UNUSED(src1_token_stride);
    GGML_UNUSED(stream); GGML_UNUSED(scale);
    return false;
#endif
}

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_glu_reorder_esimd(
    enum ggml_glu_op glu_op, const void * vgate_base, const void * vup_base,
    const float * y_base, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows_weight, int n_ff, bool split_gate_up, bool swapped,
    int n_experts_used, int n_tokens, size_t expert_weight_stride, size_t ids_token_stride,
    size_t dst_row_stride, size_t dst_token_stride,
    size_t src1_row_stride, size_t src1_token_stride, dpct::queue_ptr stream) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if ((glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) ||
        ncols <= 0 || n_ff <= 0 || n_experts_used <= 0 || n_tokens <= 0 || ncols % QK8_0 != 0) {
        return false;
    }
    if ((expert_weight_stride % 16) != 0 || ((uintptr_t) vgate_base % 16) != 0 ||
        ((uintptr_t) vup_base % 16) != 0 || ((uintptr_t) y_base % 16) != 0 ||
        (src1_row_stride % 16) != 0 || (src1_token_stride % 16) != 0) {
        return false;
    }
    q8_0_esimd_id_launch_scaled(
        esimd_moe_q8_0_glu_policy{ vgate_base, vup_base, expert_weight_stride, n_ff, glu_op, split_gate_up, swapped },
        y_base, ids_dev, dst_base, ncols, nrows_weight, n_ff, n_experts_used, n_tokens,
        ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
    return true;
#else
    GGML_UNUSED(glu_op); GGML_UNUSED(vgate_base); GGML_UNUSED(vup_base); GGML_UNUSED(y_base);
    GGML_UNUSED(ids_dev); GGML_UNUSED(dst_base); GGML_UNUSED(ncols); GGML_UNUSED(nrows_weight);
    GGML_UNUSED(n_ff); GGML_UNUSED(split_gate_up); GGML_UNUSED(swapped);
    GGML_UNUSED(n_experts_used); GGML_UNUSED(n_tokens); GGML_UNUSED(expert_weight_stride);
    GGML_UNUSED(ids_token_stride); GGML_UNUSED(dst_row_stride); GGML_UNUSED(dst_token_stride);
    GGML_UNUSED(src1_row_stride); GGML_UNUSED(src1_token_stride); GGML_UNUSED(stream);
    return false;
#endif
}

struct esimd_dmmv_hc_scale_silu_policy {
    const void * vx;
    float *      scale_dst;
    float *      silu_dst;
    int          view_col_off;
    int          view_ne0;
    float        scale;
    bool         write_scale;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE void emit(int r, float s) const {
        using namespace sycl::ext::intel::esimd;
        constexpr float NEG_LOG2E = -1.44269504088896340736f;
        const float v = s * scale;
        if (write_scale) {
            scale_dst[r] = v;
        }
        if (r >= view_col_off && r < view_col_off + view_ne0) {
            simd<float, 16> t = v * NEG_LOG2E;
            simd<float, 16> e = exp2(t);
            silu_dst[r - view_col_off] = v / (1.0f + e[0]);
        }
    }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        emit(row_a(g), sum_a);
        if (has_b(g, nrows)) {
            emit(row_b(g), sum_b);
        }
    }
};

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_hc_scale_silu_reorder_esimd(
        const void * vx, const float * y, float * scale_dst, float * silu_dst,
        int ncols, int nrows, int view_col_off, int view_ne0, float scale, bool write_scale,
        dpct::queue_ptr stream) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 || nrows <= 0 ||
        ((uintptr_t) vx % 16) != 0 || ((uintptr_t) y % 16) != 0) {
        return false;
    }
    q8_0_esimd_launch_scaled(
        esimd_dmmv_hc_scale_silu_policy{ vx, scale_dst, silu_dst, view_col_off, view_ne0, scale, write_scale },
        y, ncols, nrows, (nrows + 1) / 2, stream);
    return true;
}

ESIMD_INLINE float esimd_relu_scale_tanh_scale_sqr(float x, float s0, float s1) {
    using namespace sycl::ext::intel::esimd;
    if (x <= 0.0f) {
        return 0.0f;
    }
    const float z = x * s0;
    float th;
    if (z < 0.0625f) {
        const float z2 = z * z;
        th = z * (1.0f - z2 * (0.3333333333333333f - z2 * (0.13333333333333333f - z2 * 0.05396825396825397f)));
    } else if (z >= 10.0f) {
        th = 1.0f;
    } else {
        constexpr float NEG_2_LOG2E = -2.88539008177792681472f;
        simd<float, 16> tv = z * NEG_2_LOG2E;
        simd<float, 16> ev = exp2(tv);
        const float e = ev[0];
        th = (1.0f - e) / (1.0f + e);
    }
    const float t = s1 * th;
    return t * t;
}

struct esimd_dmmv_q8_0_relu_clamp_sqr_policy {
    const void * vx;
    float *      dst;
    float        s0;
    float        s1;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        dst[row_a(g)] = esimd_relu_scale_tanh_scale_sqr(sum_a, s0, s1);
        if (has_b(g, nrows)) {
            dst[row_b(g)] = esimd_relu_scale_tanh_scale_sqr(sum_b, s0, s1);
        }
    }
};

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_relu_clamp_sqr_reorder_esimd(
        const void * vx, const float * y, float * dst,
        int ncols, int nrows, float act_s0, float act_s1,
        dpct::queue_ptr stream) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 || nrows <= 0 ||
        act_s0 <= 0.0f || act_s1 <= 0.0f ||
        ((uintptr_t) vx % 16) != 0 || ((uintptr_t) y % 16) != 0) {
        return false;
    }
    q8_0_esimd_launch_scaled(
        esimd_dmmv_q8_0_relu_clamp_sqr_policy{ vx, dst, act_s0, act_s1 },
        y, ncols, nrows, (nrows + 1) / 2, stream);
    return true;
}

struct esimd_dmmv_q8_0_sigmoid_policy {
    const void * vx;
    float *      dst;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE float eval_sig(float v) const {
        using namespace sycl::ext::intel::esimd;
        constexpr float NEG_LOG2E = -1.44269504088896340736f;
        simd<float, 16> tv = v * NEG_LOG2E;
        simd<float, 16> ev = exp2(tv);
        return 1.0f / (1.0f + ev[0]);
    }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        dst[row_a(g)] = eval_sig(sum_a);
        if (has_b(g, nrows)) {
            dst[row_b(g)] = eval_sig(sum_b);
        }
    }
};

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_sigmoid_reorder_esimd(
        const void * vx, const float * y, float * dst,
        int ncols, int nrows, dpct::queue_ptr stream) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 || nrows <= 0 ||
        ((uintptr_t) vx % 16) != 0 || ((uintptr_t) y % 16) != 0) {
        return false;
    }
    q8_0_esimd_launch_scaled(
        esimd_dmmv_q8_0_sigmoid_policy{ vx, dst },
        y, ncols, nrows, (nrows + 1) / 2, stream);
    return true;
}

struct esimd_dmmv_q8_0_add_policy {
    const void *  vx;
    const float * add_src;
    float *       dst;

    ESIMD_INLINE const void * w_a() const { return vx; }
    ESIMD_INLINE const void * w_b() const { return vx; }

    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return row_b(g) < nrows; }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        const int ra = row_a(g);
        dst[ra] = sum_a + add_src[ra];
        if (has_b(g, nrows)) {
            const int rb = row_b(g);
            dst[rb] = sum_b + add_src[rb];
        }
    }
};

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_add_reorder_esimd(
        const void * vx, const float * y, const float * add_src, float * dst,
        int ncols, int nrows, dpct::queue_ptr stream) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 || nrows <= 0 ||
        !add_src || ((uintptr_t) vx % 16) != 0 || ((uintptr_t) y % 16) != 0) {
        return false;
    }
    q8_0_esimd_launch_scaled(
        esimd_dmmv_q8_0_add_policy{ vx, add_src, dst },
        y, ncols, nrows, (nrows + 1) / 2, stream);
    return true;
}

template <int WG>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_qkv_concat3_reorder_esimd_kernel(
        const void * vx0, const void * vx1, const void * vx2,
        const float * y, float * dst,
        const int ncols, const int r0, const int r1, const int r2,
        sycl::local_accessor<float, 1> lmem, const sycl::nd_item<1> & it) {
    using namespace sycl::ext::intel::esimd;
    constexpr int STRIPE = 8;

    const int nblk_row = ncols / QK8_0;
    const int tid      = (int) it.get_local_id(0);
    const int g        = (int) it.get_group(0);
    const int row_a    = g * 2;
    const int r01      = r0 + r1;
    const int total_r  = r01 + r2;

    const int8_t * qs_ptr;
    int            local_r;
    int            mat_rows;
    if (row_a < r0) {
        qs_ptr   = (const int8_t *) vx0;
        local_r  = row_a;
        mat_rows = r0;
    } else if (row_a < r01) {
        qs_ptr   = (const int8_t *) vx1;
        local_r  = row_a - r0;
        mat_rows = r1;
    } else {
        qs_ptr   = (const int8_t *) vx2;
        local_r  = row_a - r01;
        mat_rows = r2;
    }

    const size_t       nb     = (size_t) mat_rows * nblk_row;
    const sycl::half * ds_ptr = (const sycl::half *) (qs_ptr + nb * QK8_0);
    const bool         has_b  = (row_a + 1) < total_r;
    const size_t       base_a = (size_t) local_r * nblk_row;
    const size_t       base_b = (size_t) (local_r + 1) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    int ib = 0;
    for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
        const int b = ib + tid * STRIPE;
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<STRIPE>(qs_ptr + (base_a + b) * QK8_0, qs_ptr + (base_b + b) * QK8_0,
                                ds_ptr + base_a + b, ds_ptr + base_b + b, has_b, y_vec, acc_a, acc_b);
    }
    if (ib + WG * 4 <= nblk_row) {
        const int b = ib + tid * 4;
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<4>(qs_ptr + (base_a + b) * QK8_0, qs_ptr + (base_b + b) * QK8_0,
                           ds_ptr + base_a + b, ds_ptr + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 4;
    }
    if (ib + WG * 2 <= nblk_row) {
        const int b = ib + tid * 2;
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<2>(qs_ptr + (base_a + b) * QK8_0, qs_ptr + (base_b + b) * QK8_0,
                           ds_ptr + base_a + b, ds_ptr + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 2;
    }
    for (int b = ib + tid; b < nblk_row; b += WG) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0);
        q8_0_mac_stripe<1>(qs_ptr + (base_a + b) * QK8_0, qs_ptr + (base_b + b) * QK8_0,
                           ds_ptr + base_a + b, ds_ptr + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    const float local_a = reduce<float>(acc_a, std::plus<>{});
    const float local_b = has_b ? reduce<float>(acc_b, std::plus<>{}) : 0.0f;

    if constexpr (WG == 1) {
        dst[row_a] = local_a;
        if (has_b) {
            dst[row_a + 1] = local_b;
        }
    } else {
        lmem[tid * 2 + 0] = local_a;
        lmem[tid * 2 + 1] = local_b;
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            float sa = 0.0f;
            float sb = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sa += lmem[p * 2 + 0];
                sb += lmem[p * 2 + 1];
            }
            dst[row_a] = sa;
            if (has_b) {
                dst[row_a + 1] = sb;
            }
        }
    }
}

template <int WG>
static void q8_0_qkv_concat3_launch(
        const void * vx0, const void * vx1, const void * vx2,
        const float * y, float * dst,
        int ncols, int r0, int r1, int r2, dpct::queue_ptr stream) {
    const int workgroups = (r0 + r1 + r2 + 1) / 2;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG > 1 ? WG * 2 : 1), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) workgroups * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_q8_0_qkv_concat3_reorder_esimd_kernel<WG>(
                    vx0, vx1, vx2, y, dst, ncols, r0, r1, r2, lmem, it);
            });
    });
}

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_qkv_concat3_reorder_esimd(
        const void * vx0, const void * vx1, const void * vx2,
        const float * y, float * dst,
        int ncols, int r0, int r1, int r2, dpct::queue_ptr stream) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 ||
        r0 <= 0 || r1 <= 0 || r2 <= 0 || (r0 & 1) != 0 || (r1 & 1) != 0 ||
        ((uintptr_t) vx0 % 16) != 0 || ((uintptr_t) vx1 % 16) != 0 ||
        ((uintptr_t) vx2 % 16) != 0 || ((uintptr_t) y % 16) != 0) {
        return false;
    }
    const int nblk_row = ncols / QK8_0;
    if (nblk_row >= 64) {
        q8_0_qkv_concat3_launch<8>(vx0, vx1, vx2, y, dst, ncols, r0, r1, r2, stream);
    } else if (nblk_row >= 32) {
        q8_0_qkv_concat3_launch<4>(vx0, vx1, vx2, y, dst, ncols, r0, r1, r2, stream);
    } else if (nblk_row >= 16) {
        q8_0_qkv_concat3_launch<2>(vx0, vx1, vx2, y, dst, ncols, r0, r1, r2, stream);
    } else {
        q8_0_qkv_concat3_launch<1>(vx0, vx1, vx2, y, dst, ncols, r0, r1, r2, stream);
    }
    return true;
}


// Reordered MXFP4 SOA layout per expert slice: [qs: nb * 16 bytes][e: nb bytes].
// Decodes 32 E2M1 nibbles (folded * 0.5f) via exact FP16 bit construction in a single 32-wide vector.
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 32> mxfp4_decode_32(
        sycl::ext::intel::esimd::simd<uint8_t, 16> q) {
    using namespace sycl::ext::intel::esimd;
    simd<uint16_t, 32> n;
    n.select<16, 1>(0)  = convert<uint16_t>(q & uint8_t(0x0F));
    n.select<16, 1>(16) = convert<uint16_t>(q >> 4);
    simd<uint16_t, 32> mag  = n & uint16_t(7);
    simd<uint16_t, 32> sign = (n & uint16_t(8)) << 12;
    simd<uint16_t, 32> u    = (mag << 9) + uint16_t(0x3800);
    u.merge(uint16_t(0x3800), mag == uint16_t(1));
    u.merge(uint16_t(0),      mag == uint16_t(0));
    u |= sign;
    simd<sycl::half, 32> h = u.bit_cast_view<sycl::half>();
    return convert<float>(h);
}

ESIMD_INLINE float mxfp4_e8m0_scalar(uint8_t eb) {
    const uint32_t bits = (eb == 0) ? 0x00400000u : ((uint32_t) eb << 23);
    return sycl::bit_cast<float>(bits);
}

template <int NBLK>
ESIMD_INLINE void mxfp4_mac_stripe(
        const uint8_t * qs_a, const uint8_t * qs_b,
        const uint8_t * e_a, const uint8_t * e_b, bool has_b,
        sycl::ext::intel::esimd::simd<float, 32 * NBLK> & y_vec,
        sycl::ext::intel::esimd::simd<float, 32> & acc_a,
        sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
    using namespace sycl::ext::intel::esimd;

    simd<uint8_t, 16 * NBLK> qa = block_load<uint8_t, 16 * NBLK>(qs_a);
    simd<uint8_t, 16 * NBLK> qb = 0;
    if (has_b) {
        qb = block_load<uint8_t, 16 * NBLK>(qs_b);
    }

    if constexpr (NBLK >= 4) {
        simd<uint8_t, NBLK> ea_v = block_load<uint8_t, NBLK>(e_a, element_aligned_tag{});
        simd<uint32_t, NBLK> eau = convert<uint32_t>(ea_v) << 23;
        eau.merge(0x00400000u, ea_v == uint8_t(0));
        simd<float, NBLK> da_f = eau.template bit_cast_view<float>();

        simd<float, NBLK> db_f = 0.0f;
        if (has_b) {
            simd<uint8_t, NBLK> eb_v = block_load<uint8_t, NBLK>(e_b, element_aligned_tag{});
            simd<uint32_t, NBLK> ebu = convert<uint32_t>(eb_v) << 23;
            ebu.merge(0x00400000u, eb_v == uint8_t(0));
            db_f = ebu.template bit_cast_view<float>();
        }

#pragma unroll
        for (int s = 0; s < NBLK; ++s) {
            simd<float, 32> y_s = y_vec.template select<32, 1>(s * 32);
            simd<float, 32> wa  = mxfp4_decode_32(qa.template select<16, 1>(s * 16));
            const float sa = da_f[s];
            acc_a += y_s * (wa * sa);
            if (has_b) {
                simd<float, 32> wb = mxfp4_decode_32(qb.template select<16, 1>(s * 16));
                const float sb = db_f[s];
                acc_b += y_s * (wb * sb);
            }
        }
    } else {
#pragma unroll
        for (int s = 0; s < NBLK; ++s) {
            simd<float, 32> y_s = y_vec.template select<32, 1>(s * 32);
            simd<float, 32> wa  = mxfp4_decode_32(qa.template select<16, 1>(s * 16));
            acc_a += y_s * (wa * mxfp4_e8m0_scalar(e_a[s]));
            if (has_b) {
                simd<float, 32> wb = mxfp4_decode_32(qb.template select<16, 1>(s * 16));
                acc_b += y_s * (wb * mxfp4_e8m0_scalar(e_b[s]));
            }
        }
    }
}

template <int NBLK>
ESIMD_INLINE void mxfp4_mac_stripe4(
        const uint8_t * qs0, const uint8_t * qs1, const uint8_t * qs2, const uint8_t * qs3,
        const uint8_t * e0,  const uint8_t * e1,  const uint8_t * e2,  const uint8_t * e3,
        sycl::ext::intel::esimd::simd<float, 32 * NBLK> & y_vec,
        sycl::ext::intel::esimd::simd<float, 32> & acc0,
        sycl::ext::intel::esimd::simd<float, 32> & acc1,
        sycl::ext::intel::esimd::simd<float, 32> & acc2,
        sycl::ext::intel::esimd::simd<float, 32> & acc3) {
    using namespace sycl::ext::intel::esimd;
    const properties w_props{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<8> };

    simd<uint32_t, 4 * NBLK> w0 = block_load<uint32_t, 4 * NBLK>(reinterpret_cast<const uint32_t *>(qs0), w_props);
    simd<uint32_t, 4 * NBLK> w1 = block_load<uint32_t, 4 * NBLK>(reinterpret_cast<const uint32_t *>(qs1), w_props);
    simd<uint32_t, 4 * NBLK> w2 = block_load<uint32_t, 4 * NBLK>(reinterpret_cast<const uint32_t *>(qs2), w_props);
    simd<uint32_t, 4 * NBLK> w3 = block_load<uint32_t, 4 * NBLK>(reinterpret_cast<const uint32_t *>(qs3), w_props);
    simd<uint8_t, 16 * NBLK> q0 = w0.template bit_cast_view<uint8_t>();
    simd<uint8_t, 16 * NBLK> q1 = w1.template bit_cast_view<uint8_t>();
    simd<uint8_t, 16 * NBLK> q2 = w2.template bit_cast_view<uint8_t>();
    simd<uint8_t, 16 * NBLK> q3 = w3.template bit_cast_view<uint8_t>();

    if constexpr (NBLK >= 4) {
        auto load_e = [&](const uint8_t * ep) SYCL_ESIMD_FUNCTION {
            simd<uint8_t, NBLK> ev = block_load<uint8_t, NBLK>(ep, element_aligned_tag{});
            simd<uint32_t, NBLK> eu = convert<uint32_t>(ev) << 23;
            eu.merge(0x00400000u, ev == uint8_t(0));
            return eu.template bit_cast_view<float>();
        };
        simd<float, NBLK> d0 = load_e(e0);
        simd<float, NBLK> d1 = load_e(e1);
        simd<float, NBLK> d2 = load_e(e2);
        simd<float, NBLK> d3 = load_e(e3);
#pragma unroll
        for (int s = 0; s < NBLK; ++s) {
            simd<float, 32> y_s = y_vec.template select<32, 1>(s * 32);
            const float s0 = d0[s], s1 = d1[s], s2 = d2[s], s3 = d3[s];
            acc0 += y_s * (mxfp4_decode_32(q0.template select<16, 1>(s * 16)) * s0);
            acc1 += y_s * (mxfp4_decode_32(q1.template select<16, 1>(s * 16)) * s1);
            acc2 += y_s * (mxfp4_decode_32(q2.template select<16, 1>(s * 16)) * s2);
            acc3 += y_s * (mxfp4_decode_32(q3.template select<16, 1>(s * 16)) * s3);
        }
    } else {
#pragma unroll
        for (int s = 0; s < NBLK; ++s) {
            simd<float, 32> y_s = y_vec.template select<32, 1>(s * 32);
            acc0 += y_s * (mxfp4_decode_32(q0.template select<16, 1>(s * 16)) * mxfp4_e8m0_scalar(e0[s]));
            acc1 += y_s * (mxfp4_decode_32(q1.template select<16, 1>(s * 16)) * mxfp4_e8m0_scalar(e1[s]));
            acc2 += y_s * (mxfp4_decode_32(q2.template select<16, 1>(s * 16)) * mxfp4_e8m0_scalar(e2[s]));
            acc3 += y_s * (mxfp4_decode_32(q3.template select<16, 1>(s * 16)) * mxfp4_e8m0_scalar(e3[s]));
        }
    }
}

template <bool ACT_RELU_CLAMP_SQR>
struct esimd_moe_mxfp4_row_pair_policy {
    const void *         vx_base;
    size_t               expert_weight_stride;
    int                  nrows;
    ggml_sycl_scale_args scale;
    float                act_s0;
    float                act_s1;

    ESIMD_INLINE const void * w_a(int i02) const { return (const char *) vx_base + (size_t) i02 * expert_weight_stride; }
    ESIMD_INLINE int  row_a(int g) const { return g * 2; }
    ESIMD_INLINE int  row_b(int g) const { return g * 2 + 1; }
    ESIMD_INLINE bool has_b(int g) const { return row_b(g) < nrows; }

    ESIMD_INLINE void zero_slot(int g, float * dst_slot) const {
        dst_slot[row_a(g)] = 0.0f;
        if (has_b(g)) {
            dst_slot[row_b(g)] = 0.0f;
        }
    }

    ESIMD_INLINE void epilogue(int g, int i02, float * dst_slot, float sum_a, float sum_b) const {
        const int ra = row_a(g);
        if (scale.data) {
            sum_a *= scale.load(ra, i02);
        }
        if constexpr (ACT_RELU_CLAMP_SQR) {
            sum_a = esimd_relu_scale_tanh_scale_sqr(sum_a, act_s0, act_s1);
        }
        dst_slot[ra] = sum_a;
        if (has_b(g)) {
            const int rb = row_b(g);
            if (scale.data) {
                sum_b *= scale.load(rb, i02);
            }
            if constexpr (ACT_RELU_CLAMP_SQR) {
                sum_b = esimd_relu_scale_tanh_scale_sqr(sum_b, act_s0, act_s1);
            }
            dst_slot[rb] = sum_b;
        }
    }
};

template <int WG, typename Policy, int Dims>
ESIMD_INLINE void dequantize_mul_mat_vec_mxfp4_id_reorder_esimd_kernel(
        const Policy & policy, const float * y_base, const int32_t * ids_dev, float * dst_base,
        const int ncols, const int nrows_weight, const int slot, const int tok,
        const size_t ids_token_stride, const size_t dst_row_stride, const size_t dst_token_stride,
        const size_t src1_row_stride, const size_t src1_token_stride,
        sycl::local_accessor<float, 1> lmem, const sycl::nd_item<Dims> & it) {
    using namespace sycl::ext::intel::esimd;
    constexpr int STRIPE = 8;

    const int     g        = (int) it.get_group(0);
    const int     tid      = (int) it.get_local_id(0);
    const int32_t i02      = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
    float *       dst_slot = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);
    if (i02 < 0) {
        if (tid == 0) {
            policy.zero_slot(g, dst_slot);
        }
        return;
    }

    const int       nblk_row = ncols / QK_MXFP4;
    const size_t    nb       = (size_t) nrows_weight * nblk_row;
    const uint8_t * qs       = (const uint8_t *) policy.w_a(i02);
    const uint8_t * es       = qs + nb * (QK_MXFP4 / 2);
    const float *   y        = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

    const bool   has_b  = policy.has_b(g);
    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    int ib = 0;
    for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
        const int b = ib + tid * STRIPE;
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK_MXFP4);
        mxfp4_mac_stripe<STRIPE>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                                 es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
    }
    if (ib + WG * 4 <= nblk_row) {
        const int b = ib + tid * 4;
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK_MXFP4);
        mxfp4_mac_stripe<4>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                            es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 4;
    }
    if (ib + WG * 2 <= nblk_row) {
        const int b = ib + tid * 2;
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK_MXFP4);
        mxfp4_mac_stripe<2>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                            es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
        ib += WG * 2;
    }
    for (int b = ib + tid; b < nblk_row; b += WG) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK_MXFP4);
        mxfp4_mac_stripe<1>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                            es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
    }

    const float local_a = reduce<float>(acc_a, std::plus<>{});
    const float local_b = has_b ? reduce<float>(acc_b, std::plus<>{}) : 0.0f;

    if constexpr (WG == 1) {
        policy.epilogue(g, i02, dst_slot, local_a, local_b);
    } else {
        lmem[tid * 2 + 0] = local_a;
        lmem[tid * 2 + 1] = local_b;
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sum_a += lmem[p * 2 + 0];
                sum_b += lmem[p * 2 + 1];
            }
            policy.epilogue(g, i02, dst_slot, sum_a, sum_b);
        }
    }
}

template <int WG, typename Policy>
static void mxfp4_esimd_id_launch(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                  float * dst_base, const int ncols, const int nrows_weight,
                                  const int workgroups, const int n_experts_used, const int n_tokens,
                                  const size_t ids_token_stride, const size_t dst_row_stride,
                                  const size_t dst_token_stride, const size_t src1_row_stride,
                                  const size_t src1_token_stride, dpct::queue_ptr stream) {
    if (n_tokens == 1) {
        stream->submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG > 1 ? WG * 2 : 1), h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t) workgroups * WG, (size_t) n_experts_used), sycl::range<2>(WG, 1)),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_mxfp4_id_reorder_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                        (int) it.get_group(1), 0, 0, dst_row_stride, 0, src1_row_stride, 0, lmem, it);
                });
        });
    } else {
        stream->submit([&](sycl::handler & h) {
            sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG > 1 ? WG * 2 : 1), h);
            h.parallel_for(
                sycl::nd_range<3>(sycl::range<3>((size_t) workgroups * WG, (size_t) n_experts_used, (size_t) n_tokens),
                                  sycl::range<3>(WG, 1, 1)),
                [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_mxfp4_id_reorder_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                        (int) it.get_group(1), (int) it.get_group(2),
                        ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, lmem, it);
                });
        });
    }
}

template <int WG, typename Policy, int Dims>
ESIMD_INLINE void dequantize_mul_mat_vec_mxfp4_id_narrow_esimd_kernel(
        const Policy & policy, const float * y_base, const int32_t * ids_dev, float * dst_base,
        const int ncols, const int nrows_weight, const int n_row_tasks, const int slot, const int tok,
        const size_t ids_token_stride, const size_t dst_row_stride, const size_t dst_token_stride,
        const size_t src1_row_stride, const size_t src1_token_stride, const sycl::nd_item<Dims> & it) {
    using namespace sycl::ext::intel::esimd;
    const int g = (int) it.get_global_id(0);
    if (g >= n_row_tasks) {
        return;
    }
    const int32_t i02      = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
    float *       dst_slot = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);
    if (i02 < 0) {
        policy.zero_slot(g, dst_slot);
        return;
    }

    const int       nblk_row = ncols / QK_MXFP4;
    const size_t    nb       = (size_t) nrows_weight * nblk_row;
    const uint8_t * qs       = (const uint8_t *) policy.w_a(i02);
    const uint8_t * es       = qs + nb * (QK_MXFP4 / 2);
    const float *   y        = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

    const bool   has_b  = policy.has_b(g);
    const size_t base_a = (size_t) policy.row_a(g) * nblk_row;
    const size_t base_b = (size_t) policy.row_b(g) * nblk_row;

    simd<float, 32> acc_a = 0.0f;
    simd<float, 32> acc_b = 0.0f;

    int ib = 0;
    for (; ib + 8 <= nblk_row; ib += 8) {
        simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_MXFP4);
        mxfp4_mac_stripe<8>(qs + (base_a + ib) * (QK_MXFP4 / 2), qs + (base_b + ib) * (QK_MXFP4 / 2),
                            es + base_a + ib, es + base_b + ib, has_b, y_vec, acc_a, acc_b);
    }
    if (ib + 4 <= nblk_row) {
        simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) ib * QK_MXFP4);
        mxfp4_mac_stripe<4>(qs + (base_a + ib) * (QK_MXFP4 / 2), qs + (base_b + ib) * (QK_MXFP4 / 2),
                            es + base_a + ib, es + base_b + ib, has_b, y_vec, acc_a, acc_b);
        ib += 4;
    }
    if (ib + 2 <= nblk_row) {
        simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) ib * QK_MXFP4);
        mxfp4_mac_stripe<2>(qs + (base_a + ib) * (QK_MXFP4 / 2), qs + (base_b + ib) * (QK_MXFP4 / 2),
                            es + base_a + ib, es + base_b + ib, has_b, y_vec, acc_a, acc_b);
        ib += 2;
    }
    if (ib < nblk_row) {
        simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) ib * QK_MXFP4);
        mxfp4_mac_stripe<1>(qs + (base_a + ib) * (QK_MXFP4 / 2), qs + (base_b + ib) * (QK_MXFP4 / 2),
                            es + base_a + ib, es + base_b + ib, has_b, y_vec, acc_a, acc_b);
    }

    policy.epilogue(g, i02, dst_slot, reduce<float>(acc_a, std::plus<>{}), has_b ? reduce<float>(acc_b, std::plus<>{}) : 0.0f);
}

template <int WG, typename Policy>
static void mxfp4_esimd_id_launch_narrow(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                         float * dst_base, const int ncols, const int nrows_weight,
                                         const int n_row_tasks, const int n_experts_used, const int n_tokens,
                                         const size_t ids_token_stride, const size_t dst_row_stride,
                                         const size_t dst_token_stride, const size_t src1_row_stride,
                                         const size_t src1_token_stride, dpct::queue_ptr stream) {
    const size_t n_groups = ((size_t) n_row_tasks + WG - 1) / WG;
    if (n_tokens == 1) {
        stream->submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_groups * WG, (size_t) n_experts_used), sycl::range<2>(WG, 1)),
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_mxfp4_id_narrow_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight, n_row_tasks,
                        (int) it.get_group(1), 0, 0, dst_row_stride, 0, src1_row_stride, 0, it);
                });
        });
    } else {
        stream->submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(n_groups * WG, (size_t) n_experts_used, (size_t) n_tokens),
                                  sycl::range<3>(WG, 1, 1)),
                [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                    dequantize_mul_mat_vec_mxfp4_id_narrow_esimd_kernel<WG>(
                        policy, y_base, ids_dev, dst_base, ncols, nrows_weight, n_row_tasks,
                        (int) it.get_group(1), (int) it.get_group(2),
                        ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, it);
                });
        });
    }
}

template <bool ACT_RELU_CLAMP_SQR>
static void mxfp4_esimd_id_launch_narrow_row4(
        const esimd_moe_mxfp4_row_pair_policy<ACT_RELU_CLAMP_SQR> & policy,
        const float * y_base, const int32_t * ids_dev, float * dst_base,
        int ncols, int nrows_weight, int n_experts_used, int n_tokens,
        size_t ids_token_stride, size_t dst_row_stride, size_t dst_token_stride,
        size_t src1_row_stride, size_t src1_token_stride, dpct::queue_ptr stream) {
    constexpr int WG_QUADS = 16;
    const int    n_quads  = nrows_weight / 4;
    const size_t n_groups = ((size_t) n_quads + WG_QUADS - 1) / WG_QUADS;
    const sycl::nd_range<3> ndr(
        sycl::range<3>(n_groups * WG_QUADS, (size_t) n_experts_used, (size_t) n_tokens),
        sycl::range<3>(WG_QUADS, 1, 1));
    dmmv_launch_esimd_mr<256>(stream, ndr, [=](sycl::nd_item<3> it) SYCL_ESIMD_FUNCTION {
        using namespace sycl::ext::intel::esimd;
        const int qg = (int) it.get_global_id(0);
        if (qg >= n_quads) return;
        const int slot = (int) it.get_group(1);
        const int tok  = (int) it.get_group(2);
        const int32_t i02 = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
        float * dst_slot  = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);
        const int r0 = qg * 4;
        if (i02 < 0) {
            dst_slot[r0] = 0.0f; dst_slot[r0 + 1] = 0.0f; dst_slot[r0 + 2] = 0.0f; dst_slot[r0 + 3] = 0.0f;
            return;
        }
        const int       nblk_row = ncols / QK_MXFP4;
        const size_t    nb       = (size_t) nrows_weight * nblk_row;
        const uint8_t * qs       = (const uint8_t *) policy.w_a(i02);
        const uint8_t * es       = qs + nb * (QK_MXFP4 / 2);
        const float *   y        = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

        const size_t b0 = (size_t) (r0 + 0) * nblk_row;
        const size_t b1 = (size_t) (r0 + 1) * nblk_row;
        const size_t b2 = (size_t) (r0 + 2) * nblk_row;
        const size_t b3 = (size_t) (r0 + 3) * nblk_row;

        simd<float, 32> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        int ib = 0;
        for (; ib + 8 <= nblk_row; ib += 8) {
            simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) ib * QK_MXFP4);
            mxfp4_mac_stripe4<8>(
                qs + (b0 + ib) * (QK_MXFP4 / 2), qs + (b1 + ib) * (QK_MXFP4 / 2),
                qs + (b2 + ib) * (QK_MXFP4 / 2), qs + (b3 + ib) * (QK_MXFP4 / 2),
                es + b0 + ib, es + b1 + ib, es + b2 + ib, es + b3 + ib,
                y_vec, acc0, acc1, acc2, acc3);
        }
        if (ib + 4 <= nblk_row) {
            simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) ib * QK_MXFP4);
            mxfp4_mac_stripe4<4>(
                qs + (b0 + ib) * (QK_MXFP4 / 2), qs + (b1 + ib) * (QK_MXFP4 / 2),
                qs + (b2 + ib) * (QK_MXFP4 / 2), qs + (b3 + ib) * (QK_MXFP4 / 2),
                es + b0 + ib, es + b1 + ib, es + b2 + ib, es + b3 + ib,
                y_vec, acc0, acc1, acc2, acc3);
            ib += 4;
        }
        for (; ib < nblk_row; ++ib) {
            simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) ib * QK_MXFP4);
            mxfp4_mac_stripe4<1>(
                qs + (b0 + ib) * (QK_MXFP4 / 2), qs + (b1 + ib) * (QK_MXFP4 / 2),
                qs + (b2 + ib) * (QK_MXFP4 / 2), qs + (b3 + ib) * (QK_MXFP4 / 2),
                es + b0 + ib, es + b1 + ib, es + b2 + ib, es + b3 + ib,
                y_vec, acc0, acc1, acc2, acc3);
        }

        auto finish = [&](int row, float val) SYCL_ESIMD_FUNCTION {
            if (policy.scale.data) val *= policy.scale.load(row, i02);
            if constexpr (ACT_RELU_CLAMP_SQR) val = esimd_relu_scale_tanh_scale_sqr(val, policy.act_s0, policy.act_s1);
            dst_slot[row] = val;
        };
        finish(r0 + 0, reduce<float>(acc0, std::plus<>{}));
        finish(r0 + 1, reduce<float>(acc1, std::plus<>{}));
        finish(r0 + 2, reduce<float>(acc2, std::plus<>{}));
        finish(r0 + 3, reduce<float>(acc3, std::plus<>{}));
    });
}

template <typename Policy>
static void mxfp4_esimd_id_launch_scaled(const Policy & policy, const float * y_base, const int32_t * ids_dev,
                                         float * dst_base, const int ncols, const int nrows_weight,
                                         const int workgroups, const int n_experts_used, const int n_tokens,
                                         const size_t ids_token_stride, const size_t dst_row_stride,
                                         const size_t dst_token_stride, const size_t src1_row_stride,
                                         const size_t src1_token_stride, dpct::queue_ptr stream) {
    const int nblk_row = ncols / QK_MXFP4;
    if (nblk_row <= 32 || (n_tokens > 1 && nblk_row <= 128)) {
        mxfp4_esimd_id_launch_narrow<16>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                         workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                         dst_token_stride, src1_row_stride, src1_token_stride, stream);
        return;
    }
    if (nblk_row >= 64) {
        mxfp4_esimd_id_launch<8>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                 workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                 dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else if (nblk_row >= 32) {
        mxfp4_esimd_id_launch<4>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                 workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                 dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else if (nblk_row >= 16) {
        mxfp4_esimd_id_launch<2>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                 workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                 dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else {
        mxfp4_esimd_id_launch<1>(policy, y_base, ids_dev, dst_base, ncols, nrows_weight,
                                 workgroups, n_experts_used, n_tokens, ids_token_stride, dst_row_stride,
                                 dst_token_stride, src1_row_stride, src1_token_stride, stream);
    }
}

bool ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_reorder_esimd(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        float * dst_base, int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t dst_row_stride, size_t dst_token_stride,
        size_t src1_row_stride, size_t src1_token_stride,
        dpct::queue_ptr stream, ggml_sycl_scale_args scale,
        float act_s0, float act_s1) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK_MXFP4) != 0 ||
        nrows <= 0 || n_experts_used <= 0 || n_tokens <= 0 ||
        (expert_weight_stride % 16) != 0 || ((uintptr_t) vx_base % 16) != 0 ||
        ((uintptr_t) y_base % 16) != 0 || (src1_row_stride % 16) != 0 || (src1_token_stride % 16) != 0) {
        return false;
    }
    static const int use_row4 = ggml_sycl_get_env("GGML_SYCL_MXFP4_ROW4", 1);
    const int nblk_row = ncols / QK_MXFP4;
    if (use_row4 && (nblk_row <= 32 || (n_tokens > 1 && nblk_row <= 128)) && (nrows % 4) == 0 && nrows >= 64) {
        if (act_s0 > 0.0f && act_s1 > 0.0f) {
            mxfp4_esimd_id_launch_narrow_row4<true>(
                esimd_moe_mxfp4_row_pair_policy<true>{ vx_base, expert_weight_stride, nrows, scale, act_s0, act_s1 },
                y_base, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
        } else {
            mxfp4_esimd_id_launch_narrow_row4<false>(
                esimd_moe_mxfp4_row_pair_policy<false>{ vx_base, expert_weight_stride, nrows, scale, 0.0f, 0.0f },
                y_base, ids_dev, dst_base, ncols, nrows, n_experts_used, n_tokens,
                ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
        }
        return true;
    }
    if (act_s0 > 0.0f && act_s1 > 0.0f) {
        mxfp4_esimd_id_launch_scaled(
            esimd_moe_mxfp4_row_pair_policy<true>{ vx_base, expert_weight_stride, nrows, scale, act_s0, act_s1 },
            y_base, ids_dev, dst_base, ncols, nrows, (nrows + 1) / 2, n_experts_used, n_tokens,
            ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
    } else {
        mxfp4_esimd_id_launch_scaled(
            esimd_moe_mxfp4_row_pair_policy<false>{ vx_base, expert_weight_stride, nrows, scale, 0.0f, 0.0f },
            y_base, ids_dev, dst_base, ncols, nrows, (nrows + 1) / 2, n_experts_used, n_tokens,
            ids_token_stride, dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride, stream);
    }
    return true;
}

template <int WG>
ESIMD_INLINE void dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd_kernel(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        const int ncols, const int nrows, const int n_experts_used,
        const int g, const int tok, const int tid,
        const size_t expert_weight_stride, const size_t ids_token_stride,
        const size_t weights_row_stride, const size_t weights_token_stride,
        const size_t dst_token_stride, const size_t src1_row_stride, const size_t src1_token_stride,
        const ggml_sycl_scale_args scale,
        sycl::local_accessor<float, 1> lmem, const sycl::nd_item<2> & it) {
    using namespace sycl::ext::intel::esimd;
    constexpr int STRIPE = 8;

    const int    row_a    = g * 2;
    const int    row_b    = g * 2 + 1;
    const bool   has_b    = row_b < nrows;
    const int    nblk_row = ncols / QK_MXFP4;
    const size_t nb       = (size_t) nrows * nblk_row;
    const size_t base_a   = (size_t) row_a * nblk_row;
    const size_t base_b   = (size_t) row_b * nblk_row;

    float tot_a = 0.0f;
    float tot_b = 0.0f;

    for (int slot = 0; slot < n_experts_used; ++slot) {
        const int32_t i02 = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
        if (i02 < 0) {
            continue;
        }
        const float ws = weights_base
            ? *(const float *) ((const char *) weights_base + (size_t) tok * weights_token_stride + (size_t) slot * weights_row_stride)
            : 1.0f;
        if (ws == 0.0f) {
            continue;
        }

        const uint8_t * qs = (const uint8_t *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
        const uint8_t * es = qs + nb * (QK_MXFP4 / 2);
        const float *   y  = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

        simd<float, 32> acc_a = 0.0f;
        simd<float, 32> acc_b = 0.0f;

        int ib = 0;
        for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
            const int b = ib + tid * STRIPE;
            simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK_MXFP4);
            mxfp4_mac_stripe<STRIPE>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                                     es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
        }
        if (ib + WG * 4 <= nblk_row) {
            const int b = ib + tid * 4;
            simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK_MXFP4);
            mxfp4_mac_stripe<4>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                                es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
            ib += WG * 4;
        }
        if (ib + WG * 2 <= nblk_row) {
            const int b = ib + tid * 2;
            simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK_MXFP4);
            mxfp4_mac_stripe<2>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                                es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
            ib += WG * 2;
        }
        for (int b = ib + tid; b < nblk_row; b += WG) {
            simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK_MXFP4);
            mxfp4_mac_stripe<1>(qs + (base_a + b) * (QK_MXFP4 / 2), qs + (base_b + b) * (QK_MXFP4 / 2),
                                es + base_a + b, es + base_b + b, has_b, y_vec, acc_a, acc_b);
        }

        float sa = reduce<float>(acc_a, std::plus<>{});
        float sb = has_b ? reduce<float>(acc_b, std::plus<>{}) : 0.0f;
        if (scale.data) {
            sa *= scale.load(row_a, i02);
            if (has_b) {
                sb *= scale.load(row_b, i02);
            }
        }
        tot_a += ws * sa;
        if (has_b) {
            tot_b += ws * sb;
        }
    }

    float * dst_tok = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride);
    if constexpr (WG == 1) {
        dst_tok[row_a] = tot_a;
        if (has_b) {
            dst_tok[row_b] = tot_b;
        }
    } else {
        lmem[tid * 2 + 0] = tot_a;
        lmem[tid * 2 + 1] = tot_b;
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sum_a += lmem[p * 2 + 0];
                sum_b += lmem[p * 2 + 1];
            }
            dst_tok[row_a] = sum_a;
            if (has_b) {
                dst_tok[row_b] = sum_b;
            }
        }
    }
}

template <int WG>
static void mxfp4_esimd_id_wsum_launch(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        ggml_sycl_scale_args scale, dpct::queue_ptr stream) {
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG > 1 ? WG * 2 : 1), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) workgroups * WG, (size_t) n_tokens), sycl::range<2>(WG, 1)),
            [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd_kernel<WG>(
                    vx_base, y_base, ids_dev, weights_base, dst_base,
                    ncols, nrows, n_experts_used,
                    (int) it.get_group(0), (int) it.get_group(1), (int) it.get_local_id(0),
                    expert_weight_stride, ids_token_stride,
                    weights_row_stride, weights_token_stride,
                    dst_token_stride, src1_row_stride, src1_token_stride,
                    scale, lmem, it);
            });
    });
}

template <int WG_ROWS>
static void mxfp4_esimd_id_wsum_launch_narrow(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        ggml_sycl_scale_args scale, dpct::queue_ptr stream) {
    const int    n_row_pairs = (nrows + 1) / 2;
    const size_t n_groups    = ((size_t) n_row_pairs + WG_ROWS - 1) / WG_ROWS;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_groups * WG_ROWS, (size_t) n_tokens), sycl::range<2>(WG_ROWS, 1)),
            [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                const int g = (int) it.get_global_id(0);
                if (g >= n_row_pairs) {
                    return;
                }
                dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd_kernel<1>(
                    vx_base, y_base, ids_dev, weights_base, dst_base,
                    ncols, nrows, n_experts_used,
                    g, (int) it.get_group(1), 0,
                    expert_weight_stride, ids_token_stride,
                    weights_row_stride, weights_token_stride,
                    dst_token_stride, src1_row_stride, src1_token_stride,
                    scale, lmem, it);
            });
    });
}

template <int WG>
static void mxfp4_esimd_id_wsum_launch_row4(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        ggml_sycl_scale_args scale, dpct::queue_ptr stream) {
    const int n_quads = nrows / 4;
    const sycl::nd_range<2> ndr(
        sycl::range<2>((size_t) n_quads * WG, (size_t) n_tokens),
        sycl::range<2>(WG, 1));
    dmmv_launch_esimd_mr<256>(stream, ndr, [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        using namespace sycl::ext::intel::esimd;
        constexpr int STRIPE = 8;
        slm_init<WG * 4 * sizeof(float)>();

        const int qg  = (int) it.get_group(0);
        const int tok = (int) it.get_group(1);
        const int tid = (int) it.get_local_id(0);
        const int r0  = qg * 4;
        const int nblk_row = ncols / QK_MXFP4;
        const size_t nb = (size_t) nrows * nblk_row;
        const size_t b0 = (size_t) (r0 + 0) * nblk_row;
        const size_t b1 = (size_t) (r0 + 1) * nblk_row;
        const size_t b2 = (size_t) (r0 + 2) * nblk_row;
        const size_t b3 = (size_t) (r0 + 3) * nblk_row;

        float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;
        for (int slot = 0; slot < n_experts_used; ++slot) {
            const int32_t i02 = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
            if (i02 < 0) continue;
            const float ws = weights_base
                ? *(const float *) ((const char *) weights_base + (size_t) tok * weights_token_stride + (size_t) slot * weights_row_stride)
                : 1.0f;
            if (ws == 0.0f) continue;

            const uint8_t * qs = (const uint8_t *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
            const uint8_t * es = qs + nb * (QK_MXFP4 / 2);
            const float *   y  = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

            simd<float, 32> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            int ib = 0;
            for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
                const int b = ib + tid * STRIPE;
                simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK_MXFP4);
                mxfp4_mac_stripe4<STRIPE>(
                    qs + (b0 + b) * (QK_MXFP4 / 2), qs + (b1 + b) * (QK_MXFP4 / 2),
                    qs + (b2 + b) * (QK_MXFP4 / 2), qs + (b3 + b) * (QK_MXFP4 / 2),
                    es + b0 + b, es + b1 + b, es + b2 + b, es + b3 + b,
                    y_vec, acc0, acc1, acc2, acc3);
            }
            if (ib + WG * 4 <= nblk_row) {
                const int b = ib + tid * 4;
                simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK_MXFP4);
                mxfp4_mac_stripe4<4>(
                    qs + (b0 + b) * (QK_MXFP4 / 2), qs + (b1 + b) * (QK_MXFP4 / 2),
                    qs + (b2 + b) * (QK_MXFP4 / 2), qs + (b3 + b) * (QK_MXFP4 / 2),
                    es + b0 + b, es + b1 + b, es + b2 + b, es + b3 + b,
                    y_vec, acc0, acc1, acc2, acc3);
                ib += WG * 4;
            }
            for (int b = ib + tid; b < nblk_row; b += WG) {
                simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK_MXFP4);
                mxfp4_mac_stripe4<1>(
                    qs + (b0 + b) * (QK_MXFP4 / 2), qs + (b1 + b) * (QK_MXFP4 / 2),
                    qs + (b2 + b) * (QK_MXFP4 / 2), qs + (b3 + b) * (QK_MXFP4 / 2),
                    es + b0 + b, es + b1 + b, es + b2 + b, es + b3 + b,
                    y_vec, acc0, acc1, acc2, acc3);
            }
            float s0 = reduce<float>(acc0, std::plus<>{});
            float s1 = reduce<float>(acc1, std::plus<>{});
            float s2 = reduce<float>(acc2, std::plus<>{});
            float s3 = reduce<float>(acc3, std::plus<>{});
            if (scale.data) {
                s0 *= scale.load(r0 + 0, i02);
                s1 *= scale.load(r0 + 1, i02);
                s2 *= scale.load(r0 + 2, i02);
                s3 *= scale.load(r0 + 3, i02);
            }
            tot0 += ws * s0; tot1 += ws * s1; tot2 += ws * s2; tot3 += ws * s3;
        }
        simd<float, 4> my_t;
        my_t[0] = tot0; my_t[1] = tot1; my_t[2] = tot2; my_t[3] = tot3;
        slm_block_store<float, 4>((uint32_t) (tid * 4 * sizeof(float)), my_t);
        barrier();
        if (tid == 0) {
            simd<float, 4> sum = slm_block_load<float, 4>(0);
            for (int p = 1; p < WG; ++p) {
                sum += slm_block_load<float, 4>((uint32_t) (p * 4 * sizeof(float)));
            }
            float * dst_tok = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride);
            block_store<float, 4>(dst_tok + r0, sum);
        }
    });
}

bool ggml_sycl_dequantize_mul_mat_vec_mxfp4_id_wsum_reorder_esimd(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        dpct::queue_ptr stream, ggml_sycl_scale_args scale) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK_MXFP4) != 0 ||
        nrows <= 0 || n_experts_used <= 0 || n_tokens <= 0 ||
        (expert_weight_stride % 16) != 0 || ((uintptr_t) vx_base % 16) != 0 ||
        ((uintptr_t) y_base % 16) != 0 || (src1_row_stride % 16) != 0 || (src1_token_stride % 16) != 0) {
        return false;
    }
    static const int use_row4 = ggml_sycl_get_env("GGML_SYCL_MXFP4_ROW4", 1);
    const int nblk_row = ncols / QK_MXFP4;
    if (use_row4 && nblk_row >= 64 && (nrows % 4) == 0 && ((uintptr_t) dst_base % 16) == 0 && (dst_token_stride % 16) == 0) {
        mxfp4_esimd_id_wsum_launch_row4<8>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else if (nblk_row >= 64) {
        mxfp4_esimd_id_wsum_launch<8>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else if (nblk_row >= 32) {
        mxfp4_esimd_id_wsum_launch<4>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else if (nblk_row >= 16) {
        mxfp4_esimd_id_wsum_launch<2>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else {
        mxfp4_esimd_id_wsum_launch_narrow<16>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    }
    return true;
}


template <int WG>
ESIMD_INLINE void dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd_kernel(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        const int ncols, const int nrows, const int n_experts_used,
        const int g, const int tok, const int tid,
        const size_t expert_weight_stride, const size_t ids_token_stride,
        const size_t weights_row_stride, const size_t weights_token_stride,
        const size_t dst_token_stride, const size_t src1_row_stride, const size_t src1_token_stride,
        const ggml_sycl_scale_args scale,
        sycl::local_accessor<float, 1> lmem, const sycl::nd_item<2> & it) {
    using namespace sycl::ext::intel::esimd;
    constexpr int STRIPE = 8;

    const int    row_a    = g * 2;
    const int    row_b    = g * 2 + 1;
    const bool   has_b    = row_b < nrows;
    const int    nblk_row = ncols / QK8_0;
    const size_t nb       = (size_t) nrows * nblk_row;
    const size_t base_a   = (size_t) row_a * nblk_row;
    const size_t base_b   = (size_t) row_b * nblk_row;

    float tot_a = 0.0f;
    float tot_b = 0.0f;

    for (int slot = 0; slot < n_experts_used; ++slot) {
        const int32_t i02 = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
        if (i02 < 0) {
            continue;
        }
        const float ws = weights_base
            ? *(const float *) ((const char *) weights_base + (size_t) tok * weights_token_stride + (size_t) slot * weights_row_stride)
            : 1.0f;
        if (ws == 0.0f) {
            continue;
        }

        const int8_t *     qs = (const int8_t *) ((const char *) vx_base + (size_t) i02 * expert_weight_stride);
        const sycl::half * ds = (const sycl::half *) (qs + nb * QK8_0);
        const float *      y  = (const float *) ((const char *) y_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride);

        simd<float, 32> acc_a = 0.0f;
        simd<float, 32> acc_b = 0.0f;

        int ib = 0;
        for (; ib + WG * STRIPE <= nblk_row; ib += WG * STRIPE) {
            const int b = ib + tid * STRIPE;
            simd<float, 256> y_vec = block_load<float, 256>(y + (size_t) b * QK8_0);
            q8_0_mac_stripe<STRIPE>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                                    ds + base_a + b, ds + base_b + b, has_b, y_vec, acc_a, acc_b);
        }
        if (ib + WG * 4 <= nblk_row) {
            const int b = ib + tid * 4;
            simd<float, 128> y_vec = block_load<float, 128>(y + (size_t) b * QK8_0);
            q8_0_mac_stripe<4>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                               ds + base_a + b, ds + base_b + b, has_b, y_vec, acc_a, acc_b);
            ib += WG * 4;
        }
        if (ib + WG * 2 <= nblk_row) {
            const int b = ib + tid * 2;
            simd<float, 64> y_vec = block_load<float, 64>(y + (size_t) b * QK8_0);
            q8_0_mac_stripe<2>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                               ds + base_a + b, ds + base_b + b, has_b, y_vec, acc_a, acc_b);
            ib += WG * 2;
        }
        for (int b = ib + tid; b < nblk_row; b += WG) {
            simd<float, 32> y_vec = block_load<float, 32>(y + (size_t) b * QK8_0);
            q8_0_mac_stripe<1>(qs + (base_a + b) * QK8_0, qs + (base_b + b) * QK8_0,
                               ds + base_a + b, ds + base_b + b, has_b, y_vec, acc_a, acc_b);
        }

        float sa = reduce<float>(acc_a, std::plus<>{});
        float sb = has_b ? reduce<float>(acc_b, std::plus<>{}) : 0.0f;
        if (scale.data) {
            sa *= scale.load(row_a, i02);
            if (has_b) {
                sb *= scale.load(row_b, i02);
            }
        }
        tot_a += ws * sa;
        if (has_b) {
            tot_b += ws * sb;
        }
    }

    float * dst_tok = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride);
    if constexpr (WG == 1) {
        dst_tok[row_a] = tot_a;
        if (has_b) {
            dst_tok[row_b] = tot_b;
        }
    } else {
        lmem[tid * 2 + 0] = tot_a;
        lmem[tid * 2 + 1] = tot_b;
        it.barrier(sycl::access::fence_space::local_space);
        if (tid == 0) {
            float sum_a = 0.0f;
            float sum_b = 0.0f;
            for (int p = 0; p < WG; ++p) {
                sum_a += lmem[p * 2 + 0];
                sum_b += lmem[p * 2 + 1];
            }
            dst_tok[row_a] = sum_a;
            if (has_b) {
                dst_tok[row_b] = sum_b;
            }
        }
    }
}

template <int WG>
static void q8_0_esimd_id_wsum_launch(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        ggml_sycl_scale_args scale, dpct::queue_ptr stream) {
    const int workgroups = (nrows + 1) / 2;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(WG > 1 ? WG * 2 : 1), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) workgroups * WG, (size_t) n_tokens), sycl::range<2>(WG, 1)),
            [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd_kernel<WG>(
                    vx_base, y_base, ids_dev, weights_base, dst_base,
                    ncols, nrows, n_experts_used,
                    (int) it.get_group(0), (int) it.get_group(1), (int) it.get_local_id(0),
                    expert_weight_stride, ids_token_stride,
                    weights_row_stride, weights_token_stride,
                    dst_token_stride, src1_row_stride, src1_token_stride,
                    scale, lmem, it);
            });
    });
}

// Barrier-free WG_ROWS-packed ESIMD MoE Q8_0 weighted-sum launcher for small K (nblk_row < 16):
// Packs WG_ROWS independent row-pairs per work-group so threads share ids, routing weights,
// and activation vector y in L1 cache instead of launching single-thread work-groups.
template <int WG_ROWS>
static void q8_0_esimd_id_wsum_launch_narrow(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        ggml_sycl_scale_args scale, dpct::queue_ptr stream) {
    const int    n_row_pairs = (nrows + 1) / 2;
    const size_t n_groups    = ((size_t) n_row_pairs + WG_ROWS - 1) / WG_ROWS;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(1), h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_groups * WG_ROWS, (size_t) n_tokens), sycl::range<2>(WG_ROWS, 1)),
            [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                const int g = (int) it.get_global_id(0);
                if (g >= n_row_pairs) {
                    return;
                }
                dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd_kernel<1>(
                    vx_base, y_base, ids_dev, weights_base, dst_base,
                    ncols, nrows, n_experts_used,
                    g, (int) it.get_group(1), 0,
                    expert_weight_stride, ids_token_stride,
                    weights_row_stride, weights_token_stride,
                    dst_token_stride, src1_row_stride, src1_token_stride,
                    scale, lmem, it);
            });
    });
}

// A dense policy applied to one route of a MUL_MAT_ID: the work-groups of all routes form one 1-D grid, `per`
// groups a route, and the dense policy sees the group index within its route.
template <typename P> struct esimd_moe_route_policy {
    P   inner;
    int per;

    ESIMD_INLINE const void * w_a() const { return inner.w_a(); }
    ESIMD_INLINE const void * w_b() const { return inner.w_b(); }

    ESIMD_INLINE int  row_a(int g) const { return inner.row_a(g % per); }
    ESIMD_INLINE int  row_b(int g) const { return inner.row_b(g % per); }
    ESIMD_INLINE bool has_b(int g, int nrows) const { return inner.has_b(g % per, nrows); }

    ESIMD_INLINE void epilogue(int g, int nrows, float sum_a, float sum_b) const {
        inner.epilogue(g % per, nrows, sum_a, sum_b);
    }
};

// Routed-expert mat-vec on per-expert reordered K-quant slices, on the dense ESIMD kernel and its traits: each
// expert slice has the layout reorder_qw_<type> gives a dense weight of nrows rows, so the dense kernel runs on it
// unchanged. GLU: gate and up of one row per work-group, fused SwiGLU/GEGLU; otherwise a row pair per work-group.
// The activation is read as f32, so the q8_1 quantize of the sub-group path is skipped.
template <ggml_type T, bool GLU>
static void moe_reorder_esimd_launch(const void * vx_a, const void * vx_up, const float * y_base, const int32_t * ids_dev,
                                     float * dst_base, const int ncols, const int nrows, const int n_experts_used,
                                     const int n_tokens, const size_t expert_weight_stride, const size_t dst_row_stride,
                                     const size_t src1_row_stride, const size_t ids_token_stride,
                                     const size_t dst_token_stride, const size_t src1_token_stride,
                                     const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int    per    = GLU ? nrows : (nrows + 1) / 2;
    const size_t groups = (size_t) n_tokens * n_experts_used * per;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> lmem(sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE * 2), h);
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(groups * GGML_SYCL_DMMV_ESIMD_WG_SIZE),
                              sycl::range<1>(GGML_SYCL_DMMV_ESIMD_WG_SIZE)),
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                const int g     = it.get_group(0);
                const int route = g / per;
                const int token = route / n_experts_used;
                const int slot  = route - token * n_experts_used;
                const int i02   = *(const int32_t *) ((const char *) ids_dev + (size_t) token * ids_token_stride +
                                                     (size_t) slot * sizeof(int32_t));
                float * dst = (float *) ((char *) dst_base + (size_t) token * dst_token_stride +
                                         (size_t) slot * dst_row_stride);
                if (i02 < 0) {  // skipped slot (id -1): zero rows; the whole work-group leaves before the barrier
                    if (it.get_local_id(0) == 0) {
                        const int r = GLU ? g % per : 2 * (g % per);
                        dst[r] = 0.0f;
                        if (!GLU && r + 1 < nrows) {
                            dst[r + 1] = 0.0f;
                        }
                    }
                    return;
                }
                const float * y = (const float *) ((const char *) y_base + (size_t) token * src1_token_stride +
                                                   (size_t) slot * src1_row_stride);
                const char * wa = (const char *) vx_a + (size_t) i02 * expert_weight_stride;
                if constexpr (GLU) {
                    const char * wu = (const char *) vx_up + (size_t) i02 * expert_weight_stride;
                    dequantize_mul_mat_vec_reorder_esimd<T>(
                        esimd_moe_route_policy<esimd_dmmv_glu_policy>{ { wa, wu, dst, glu_op }, per },
                        y, ncols, nrows, lmem, it);
                } else {
                    dequantize_mul_mat_vec_reorder_esimd<T>(
                        esimd_moe_route_policy<esimd_dmmv_row_pair_policy>{ { wa, dst }, per },
                        y, ncols, nrows, lmem, it);
                }
            });
    });
}

bool ggml_sycl_dequantize_mul_mat_vec_q8_0_id_wsum_reorder_esimd(
        const void * vx_base, const float * y_base, const int32_t * ids_dev,
        const float * weights_base, float * dst_base,
        int ncols, int nrows, int n_experts_used, int n_tokens,
        size_t expert_weight_stride, size_t ids_token_stride,
        size_t weights_row_stride, size_t weights_token_stride,
        size_t dst_token_stride, size_t src1_row_stride, size_t src1_token_stride,
        dpct::queue_ptr stream, ggml_sycl_scale_args scale) {
    if (!g_ggml_sycl_enable_esimd || ncols <= 0 || (ncols % QK8_0) != 0 ||
        nrows <= 0 || n_experts_used <= 0 || n_tokens <= 0 ||
        (expert_weight_stride % 16) != 0 || ((uintptr_t) vx_base % 16) != 0 ||
        ((uintptr_t) y_base % 16) != 0 || (src1_row_stride % 16) != 0 || (src1_token_stride % 16) != 0) {
        return false;
    }
    const int nblk_row = ncols / QK8_0;
    if (nblk_row >= 64) {
        q8_0_esimd_id_wsum_launch<8>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else if (nblk_row >= 32) {
        q8_0_esimd_id_wsum_launch<4>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else if (nblk_row >= 16) {
        q8_0_esimd_id_wsum_launch<2>(vx_base, y_base, ids_dev, weights_base, dst_base,
            ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
            weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
    } else {
        static const int wsum_narrow = ggml_sycl_get_env("GGML_SYCL_MOE_WSUM_NARROW", 1);
        if (wsum_narrow) {
            q8_0_esimd_id_wsum_launch_narrow<16>(vx_base, y_base, ids_dev, weights_base, dst_base,
                ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
                weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
        } else {
            q8_0_esimd_id_wsum_launch<1>(vx_base, y_base, ids_dev, weights_base, dst_base,
                ncols, nrows, n_experts_used, n_tokens, expert_weight_stride, ids_token_stride,
                weights_row_stride, weights_token_stride, dst_token_stride, src1_row_stride, src1_token_stride, scale, stream);
        }
    }
    return true;
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_esimd(enum ggml_type src0_type, const void * vx_base, const float * y,
                                              const int32_t * ids_dev, float * dst_base, int ncols, int nrows,
                                              int n_experts_used, size_t expert_weight_stride, size_t dst_row_stride,
                                              size_t src1_row_stride, dpct::queue_ptr stream) {
    if (src0_type != GGML_TYPE_Q3_K || ncols % QK_K != 0) {
        return false;
    }
    // one token: the token strides are never applied
    moe_reorder_esimd_launch<GGML_TYPE_Q3_K, false>(vx_base, nullptr, y, ids_dev, dst_base, ncols, nrows,
        n_experts_used, 1, expert_weight_stride, dst_row_stride, src1_row_stride, 0, 0, 0, GGML_GLU_OP_SWIGLU, stream);
    return true;
}

bool ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(enum ggml_type src0_type, enum ggml_glu_op glu_op,
                                                        const void * vx, const void * vgate, const float * y,
                                                        float * dst, int ncols, int nrows, dpct::queue_ptr stream) {
    switch (src0_type) {
        case GGML_TYPE_Q2_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q2_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q3_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q3_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q4_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q4_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q5_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q5_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q6_K:
            dequantize_mul_mat_vec_glu_reorder_esimd<GGML_TYPE_Q6_K>(vx, vgate, y, dst, ncols, nrows, glu_op, stream);
            return true;
        case GGML_TYPE_Q8_0:
            q8_0_esimd_launch_scaled(esimd_dmmv_glu_policy{ vgate, vx, dst, glu_op }, y, ncols, nrows, nrows, stream);
            return true;
        default:
            return false;
    }
}

#endif // GGML_SYCL_DMMV_HAS_ESIMD


#if defined(GGML_SYCL_DMMV_HAS_ESIMD) && defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_HAS_BF16)
template <int RC, bool L2D>
ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::ext::oneapi::bfloat16, RC * 16> bf16_load_a_tile(
        const float * vy, unsigned vy_w, unsigned vy_h, int col0, int ncols_dst, int ncols, int kb) {
    using namespace sycl::ext::intel::esimd;
    using bf16 = sycl::ext::oneapi::bfloat16;
    simd<float, RC * 16> yf;
    if constexpr (L2D) {
        yf = load_2d<float, 16, RC, 1, false, false>(vy, vy_w, vy_h, vy_w, kb * 16, col0);
    } else {
#pragma unroll
        for (int c = 0; c < RC; ++c) {
            const int col = col0 + c;
            const int cc  = (col < ncols_dst) ? col : (ncols_dst - 1);
            yf.template select<16, 1>(c * 16) =
                block_load<float, 16>(vy + (size_t) cc * ncols + (size_t) kb * 16, element_aligned);
        }
    }
    simd<uint32_t, RC * 16> u = yf.template bit_cast_view<uint32_t>();
    u += 0x7FFFu + ((u >> 16) & 1u);
    simd<uint16_t, RC * 16> b16 = (u >> 16);
    return b16.template bit_cast_view<bf16>();
}

template <int RC>
ESIMD_INLINE void bf16_slm_store_tile(uint32_t off, sycl::ext::intel::esimd::simd<float, RC * 16> Cf) {
    using namespace sycl::ext::intel::esimd;
    if constexpr (RC == 1 || RC == 2 || RC == 4 || RC == 8) {
        slm_block_store<float, RC * 16>(off, Cf);
    } else {
#pragma unroll
        for (int c = 0; c < RC; ++c) {
            slm_block_store<float, 16>(off + (uint32_t) (c * 16 * sizeof(float)), Cf.template select<16, 1>(c * 16));
        }
    }
}

template <int RC>
ESIMD_INLINE void bf16_slm_acc_tile(uint32_t off, sycl::ext::intel::esimd::simd<float, RC * 16> & Cf) {
    using namespace sycl::ext::intel::esimd;
    if constexpr (RC == 1 || RC == 2 || RC == 4 || RC == 8) {
        Cf += slm_block_load<float, RC * 16>(off);
    } else {
#pragma unroll
        for (int c = 0; c < RC; ++c) {
            Cf.template select<16, 1>(c * 16) += slm_block_load<float, 16>(off + (uint32_t) (c * 16 * sizeof(float)));
        }
    }
}

template <int RC>
ESIMD_INLINE void bf16_store_c_tile(float * dst, sycl::ext::intel::esimd::simd<float, RC * 16> Cf,
                                    int col0, int ncols_dst, int row0, int nrows, int ldd) {
    using namespace sycl::ext::intel::esimd;
    constexpr int NT = 16;
    const bool aligned_blk = (row0 + NT <= nrows) && ((ldd % 4) == 0) && (((uintptr_t) dst % 16) == 0);
#pragma unroll
    for (int c = 0; c < RC; ++c) {
        const int col = col0 + c;
        if (col < ncols_dst) {
            simd<float, NT> col_v = Cf.template select<NT, 1>(c * NT);
            if (aligned_blk) {
                block_store<float, NT>(dst + (size_t) col * ldd + row0, col_v);
            } else {
                for (int r = 0; r < NT && row0 + r < nrows; ++r) {
                    dst[(size_t) col * ldd + row0 + r] = col_v[r];
                }
            }
        }
    }
}

// RC0 = first DPAS block width (1..8), RC1 = optional second DPAS block width (0..8).
// Exact column coverage (e.g. NC=9 -> RC0=8, RC1=1) avoids wasted loads/DPAS/SLM.
template <int RC0, int RC1, int KS, bool L2D, int RC2 = 0>
static void bf16_esimd_xmx_launch(const void * vx, const float * vy, float * dst,
                                  const int ncols, const int nrows, const int ncols_dst,
                                  const int ldd, const int ks, dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16    = sycl::ext::oneapi::bfloat16;

    constexpr int NT  = 16;
    constexpr int NC  = RC0 + RC1 + RC2;
    constexpr int GRF = (NC >= 6) ? 256 : 128;

    const int      n_tiles = (nrows + NT - 1) / NT;
    const int      n_k     = ncols / 16;
    const unsigned pitch   = (unsigned) ncols * 2u - 1u;
    const unsigned h       = (unsigned) nrows - 1u;
    const unsigned vy_w    = (unsigned) ncols * 4u - 1u;
    const unsigned vy_h    = (unsigned) ncols_dst - 1u;

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<GRF> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_tiles * ks), sycl::range<1>((size_t) ks)),
            props,
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                constexpr uint32_t slm_bytes = (KS > 1) ? (uint32_t) (KS * NC * NT * sizeof(float)) : 0u;
                if constexpr (slm_bytes > 0) {
                    slm_init<slm_bytes>();
                }
                const int tile = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int row0 = tile * NT;

                simd<float, RC0 * NT> C0 = 0.0f;
                simd<float, (RC1 > 0 ? RC1 : 1) * NT> C1 = 0.0f;
                simd<float, (RC2 > 0 ? RC2 : 1) * NT> C2 = 0.0f;

                for (int kb = lid; kb < n_k; kb += ks) {
                    simd<uint32_t, 128> bu;
                    if constexpr (L2D) {
                        bu = load_2d<uint32_t, 8, NT, 1, true, false>(
                            (const uint32_t *) vx, pitch, h, pitch, kb * 8, row0);
                    } else {
                        for (int n = 0; n < NT; ++n) {
                            const int r = (row0 + n < nrows) ? (row0 + n) : (nrows - 1);
                            bu.template select<8, NT>(n) = block_load<uint32_t, 8>(
                                (const uint32_t *) ((const uint16_t *) vx + (size_t) r * ncols + (size_t) kb * 16),
                                element_aligned);
                        }
                    }
                    simd<bf16, 256> B = bu.template bit_cast_view<bf16>();

                    simd<bf16, RC0 * 16> A0 = bf16_load_a_tile<RC0, L2D>(vy, vy_w, vy_h, 0, ncols_dst, ncols, kb);
                    C0 = xmx::dpas<8, RC0, float, float>(C0, B, A0);

                    if constexpr (RC1 > 0) {
                        simd<bf16, RC1 * 16> A1 = bf16_load_a_tile<RC1, L2D>(vy, vy_w, vy_h, RC0, ncols_dst, ncols, kb);
                        C1 = xmx::dpas<8, RC1, float, float>(C1, B, A1);
                    }
                    if constexpr (RC2 > 0) {
                        simd<bf16, RC2 * 16> A2 = bf16_load_a_tile<RC2, L2D>(vy, vy_w, vy_h, RC0 + RC1, ncols_dst, ncols, kb);
                        C2 = xmx::dpas<8, RC2, float, float>(C2, B, A2);
                    }
                }

                if constexpr (KS > 1) {
                    if (ks > 1) {
                        const uint32_t stride_b = (uint32_t) (NC * NT * sizeof(float));
                        const uint32_t base0    = (uint32_t) lid * stride_b;
                        bf16_slm_store_tile<RC0>(base0, C0);
                        if constexpr (RC1 > 0) {
                            bf16_slm_store_tile<RC1>(base0 + (uint32_t) (RC0 * NT * sizeof(float)), C1);
                        }
                        if constexpr (RC2 > 0) {
                            bf16_slm_store_tile<RC2>(base0 + (uint32_t) ((RC0 + RC1) * NT * sizeof(float)), C2);
                        }
                        barrier();
                        if (ks <= 4) {
                            if (lid != 0) {
                                return;
                            }
                            for (int p = 1; p < ks; ++p) {
                                const uint32_t bp = (uint32_t) p * stride_b;
                                bf16_slm_acc_tile<RC0>(bp, C0);
                                if constexpr (RC1 > 0) {
                                    bf16_slm_acc_tile<RC1>(bp + (uint32_t) (RC0 * NT * sizeof(float)), C1);
                                }
                                if constexpr (RC2 > 0) {
                                    bf16_slm_acc_tile<RC2>(bp + (uint32_t) ((RC0 + RC1) * NT * sizeof(float)), C2);
                                }
                            }
                        } else {
                            for (int s = ks >> 1; s > 0; s >>= 1) {
                                if (lid < s) {
                                    const uint32_t bp = (uint32_t) (lid + s) * stride_b;
                                    bf16_slm_acc_tile<RC0>(bp, C0);
                                    if constexpr (RC1 > 0) {
                                        bf16_slm_acc_tile<RC1>(bp + (uint32_t) (RC0 * NT * sizeof(float)), C1);
                                    }
                                    if constexpr (RC2 > 0) {
                                        bf16_slm_acc_tile<RC2>(bp + (uint32_t) ((RC0 + RC1) * NT * sizeof(float)), C2);
                                    }
                                    if (s > 1) {
                                        bf16_slm_store_tile<RC0>(base0, C0);
                                        if constexpr (RC1 > 0) {
                                            bf16_slm_store_tile<RC1>(base0 + (uint32_t) (RC0 * NT * sizeof(float)), C1);
                                        }
                                        if constexpr (RC2 > 0) {
                                            bf16_slm_store_tile<RC2>(base0 + (uint32_t) ((RC0 + RC1) * NT * sizeof(float)), C2);
                                        }
                                    }
                                }
                                if (s > 1) {
                                    barrier();
                                }
                            }
                            if (lid != 0) {
                                return;
                            }
                        }
                    }
                }

                bf16_store_c_tile<RC0>(dst, C0, 0, ncols_dst, row0, nrows, ldd);
                if constexpr (RC1 > 0) {
                    bf16_store_c_tile<RC1>(dst, C1, RC0, ncols_dst, row0, nrows, ldd);
                }
                if constexpr (RC2 > 0) {
                    bf16_store_c_tile<RC2>(dst, C2, RC0 + RC1, ncols_dst, row0, nrows, ldd);
                }
            });
    });
}

template <int RC0, int RC1, bool L2D, int RC2 = 0>
static void bf16_esimd_xmx_pick_ks(const void * vx, const float * vy, float * dst,
                                   const int ncols, const int nrows, const int ncols_dst,
                                   const int ldd, dpct::queue_ptr stream) {
    constexpr int NC = RC0 + RC1 + RC2;
    constexpr int KS_MAX = (NC <= 8) ? 32 : (NC <= 12 ? 16 : 8);
    const int n_tiles = (nrows + 15) / 16;
    const int n_k     = ncols / 16;
    int ks = 1;
    while (ks * 2 <= KS_MAX && ks * 2 <= n_k && n_tiles * ks < 1536) {
        ks *= 2;
    }
    if (ks == 1) {
        bf16_esimd_xmx_launch<RC0, RC1, 1, L2D, RC2>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, 1, stream);
    } else {
        bf16_esimd_xmx_launch<RC0, RC1, KS_MAX, L2D, RC2>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, ks, stream);
    }
}
#endif

bool ggml_sycl_mul_mat_bf16_esimd(
        const void * vx, const float * vy, float * dst,
        int ncols, int nrows, int ncols_dst, int ldd, dpct::queue_ptr stream) {
#if defined(GGML_SYCL_DMMV_HAS_ESIMD) && defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_HAS_BF16)
    static const int bf16_esimd = ggml_sycl_get_env("GGML_SYCL_BF16_ESIMD", 1);
    if (!bf16_esimd || !g_ggml_sycl_enable_esimd || !g_ggml_sycl_enable_xmx_esimd) {
        return false;
    }
    if (ncols < 16 || (ncols % 16) != 0 || nrows < 1 || ncols_dst < 1 || ncols_dst > 32) {
        return false;
    }
    if (ncols_dst > 24) {
        return ggml_sycl_mul_mat_bf16_esimd(vx, vy, dst, ncols, nrows, 16, ldd, stream) &&
               ggml_sycl_mul_mat_bf16_esimd(vx, vy + (size_t) 16 * ncols, dst + (size_t) 16 * ldd,
                                            ncols, nrows, ncols_dst - 16, ldd, stream);
    }
    const bool l2d = (((uintptr_t) vx % 64) == 0) && (((uintptr_t) vy % 64) == 0) &&
                     ((ncols * 2) >= 64) && (((ncols * 2) % 16) == 0);
    if (l2d) {
        if (ncols_dst > 16) {
            bf16_esimd_xmx_pick_ks<8, 8, true, 8>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
            return true;
        }
        switch (ncols_dst) {
            case 1:  bf16_esimd_xmx_pick_ks<1, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 2:  bf16_esimd_xmx_pick_ks<2, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 3:  bf16_esimd_xmx_pick_ks<3, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 4:  bf16_esimd_xmx_pick_ks<4, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 5:
            case 6:  bf16_esimd_xmx_pick_ks<6, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 7:
            case 8:  bf16_esimd_xmx_pick_ks<8, 0, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 9:  bf16_esimd_xmx_pick_ks<8, 1, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 10: bf16_esimd_xmx_pick_ks<8, 2, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            case 11:
            case 12: bf16_esimd_xmx_pick_ks<8, 4, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
            default: bf16_esimd_xmx_pick_ks<8, 8, true>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        }
    } else {
        if (ncols_dst == 1) {
            bf16_esimd_xmx_pick_ks<1, 0, false>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        } else if (ncols_dst <= 4) {
            bf16_esimd_xmx_pick_ks<4, 0, false>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        } else if (ncols_dst <= 8) {
            bf16_esimd_xmx_pick_ks<8, 0, false>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        } else if (ncols_dst <= 16) {
            bf16_esimd_xmx_pick_ks<8, 8, false>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        } else {
            bf16_esimd_xmx_pick_ks<8, 8, false, 8>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        }
    }
    return true;
#else
    GGML_UNUSED(vx); GGML_UNUSED(vy); GGML_UNUSED(dst);
    GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(ncols_dst); GGML_UNUSED(ldd); GGML_UNUSED(stream);
    return false;
#endif
}

#ifdef GGML_SYCL_DMMV_HAS_BF16
template <bool VEC4>
static void mul_mat_vec_bf16_glu_f32(
        const void * __restrict__ vgate, const void * __restrict__ vup,
        const float * __restrict__ y, float * __restrict__ dst,
        const int ncols, const int nrows, const int glu_op,
        const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const int        lane   = item_ct1.get_local_id(2);
    const uint16_t * xg_row = (const uint16_t *) vgate + (size_t) row * ncols;
    const uint16_t * xu_row = (const uint16_t *) vup   + (size_t) row * ncols;
    float            tmp_g  = 0.0f;
    float            tmp_u  = 0.0f;

    if constexpr (VEC4) {
        const int            nvec = ncols / 4;
        const sycl::uint2 *  xgv  = (const sycl::uint2 *) xg_row;
        const sycl::uint2 *  xuv  = (const sycl::uint2 *) xu_row;
        const sycl::float4 * yv   = (const sycl::float4 *) y;
        for (int i = lane; i < nvec; i += WARP_SIZE) {
            const sycl::float4 a  = yv[i];
            const sycl::uint2  wg = xgv[i];
            const sycl::uint2  wu = xuv[i];
            const float g0 = sycl::bit_cast<float>((wg.x() & 0xffffu) << 16);
            const float g1 = sycl::bit_cast<float>(wg.x() & 0xffff0000u);
            const float g2 = sycl::bit_cast<float>((wg.y() & 0xffffu) << 16);
            const float g3 = sycl::bit_cast<float>(wg.y() & 0xffff0000u);
            tmp_g += g0 * a.x() + g1 * a.y() + g2 * a.z() + g3 * a.w();
            const float u0 = sycl::bit_cast<float>((wu.x() & 0xffffu) << 16);
            const float u1 = sycl::bit_cast<float>(wu.x() & 0xffff0000u);
            const float u2 = sycl::bit_cast<float>((wu.y() & 0xffffu) << 16);
            const float u3 = sycl::bit_cast<float>(wu.y() & 0xffff0000u);
            tmp_u += u0 * a.x() + u1 * a.y() + u2 * a.z() + u3 * a.w();
        }
    } else {
        for (int i = lane; i < ncols; i += WARP_SIZE) {
            const float a  = y[i];
            const float wg = sycl::bit_cast<float>((uint32_t) xg_row[i] << 16);
            const float wu = sycl::bit_cast<float>((uint32_t) xu_row[i] << 16);
            tmp_g += wg * a;
            tmp_u += wu * a;
        }
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp_g += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp_g, mask);
        tmp_u += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp_u, mask);
    }

    if (lane == 0) {
        float act;
        if (glu_op == GGML_GLU_OP_SWIGLU) {
            act = tmp_g / (1.0f + sycl::exp(-tmp_g));
        } else {
            const float a = 0.79788456080286535587989211986876f * tmp_g * (1.0f + 0.044715f * tmp_g * tmp_g);
            act = 0.5f * tmp_g * (1.0f + sycl::tanh(a));
        }
        dst[row] = act * tmp_u;
    }
}

static void launch_mul_mat_vec_bf16_glu_f32(
        const void * vgate, const void * vup, const float * y, float * dst,
        const int ncols, const int nrows, const int glu_op, dpct::queue_ptr stream) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    const bool           vec4_ok = (ncols % 4 == 0) && (((uintptr_t) vgate % 8) == 0) &&
                                   (((uintptr_t) vup % 8) == 0) && (((uintptr_t) y % 16) == 0);
    if (vec4_ok) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_bf16_glu_f32<true>(vgate, vup, y, dst, ncols, nrows, glu_op, item_ct1);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_bf16_glu_f32<false>(vgate, vup, y, dst, ncols, nrows, glu_op, item_ct1);
            });
    }
}
#endif

#if defined(GGML_SYCL_DMMV_HAS_ESIMD) && defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_HAS_BF16)
template <int RC, int KS, bool L2D>
static void bf16_esimd_xmx_glu_launch(
        const void * vgate, const void * vup, const float * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int ldd,
        const int ks, const int glu_op, dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16    = sycl::ext::oneapi::bfloat16;

    constexpr int NT  = 16;
    constexpr int GRF = (RC >= 4) ? 256 : 128;

    const int      n_tiles = (nrows + NT - 1) / NT;
    const int      n_k     = ncols / 16;
    const unsigned pitch   = (unsigned) ncols * 2u - 1u;
    const unsigned h       = (unsigned) nrows - 1u;
    const unsigned vy_w    = (unsigned) ncols * 4u - 1u;
    const unsigned vy_h    = (unsigned) ncols_dst - 1u;

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<GRF> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_tiles * ks), sycl::range<1>((size_t) ks)),
            props,
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                constexpr uint32_t tile_bytes = (uint32_t) (RC * NT * sizeof(float));
                constexpr uint32_t slm_bytes  = (KS > 1) ? (uint32_t) (KS * 2u * tile_bytes) : 0u;
                if constexpr (slm_bytes > 0) {
                    slm_init<slm_bytes>();
                }
                const int tile = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int row0 = tile * NT;

                simd<float, RC * NT> Cg = 0.0f;
                simd<float, RC * NT> Cu = 0.0f;

                for (int kb = lid; kb < n_k; kb += ks) {
                    simd<bf16, RC * 16> A0 = bf16_load_a_tile<RC, L2D>(vy, vy_w, vy_h, 0, ncols_dst, ncols, kb);

                    simd<uint32_t, 128> bg_u;
                    if constexpr (L2D) {
                        bg_u = load_2d<uint32_t, 8, NT, 1, true, false>(
                            (const uint32_t *) vgate, pitch, h, pitch, kb * 8, row0);
                    } else {
                        for (int n = 0; n < NT; ++n) {
                            const int r = (row0 + n < nrows) ? (row0 + n) : (nrows - 1);
                            bg_u.template select<8, NT>(n) = block_load<uint32_t, 8>(
                                (const uint32_t *) ((const uint16_t *) vgate + (size_t) r * ncols + (size_t) kb * 16),
                                element_aligned);
                        }
                    }
                    simd<bf16, 256> Bg = bg_u.template bit_cast_view<bf16>();
                    Cg = xmx::dpas<8, RC, float, float>(Cg, Bg, A0);

                    simd<uint32_t, 128> bu_u;
                    if constexpr (L2D) {
                        bu_u = load_2d<uint32_t, 8, NT, 1, true, false>(
                            (const uint32_t *) vup, pitch, h, pitch, kb * 8, row0);
                    } else {
                        for (int n = 0; n < NT; ++n) {
                            const int r = (row0 + n < nrows) ? (row0 + n) : (nrows - 1);
                            bu_u.template select<8, NT>(n) = block_load<uint32_t, 8>(
                                (const uint32_t *) ((const uint16_t *) vup + (size_t) r * ncols + (size_t) kb * 16),
                                element_aligned);
                        }
                    }
                    simd<bf16, 256> Bu = bu_u.template bit_cast_view<bf16>();
                    Cu = xmx::dpas<8, RC, float, float>(Cu, Bu, A0);
                }

                if constexpr (KS > 1) {
                    if (ks > 1) {
                        const uint32_t stride_b = 2u * tile_bytes;
                        const uint32_t base0    = (uint32_t) lid * stride_b;
                        bf16_slm_store_tile<RC>(base0, Cg);
                        bf16_slm_store_tile<RC>(base0 + tile_bytes, Cu);
                        barrier();
                        if (ks <= 4) {
                            if (lid != 0) {
                                return;
                            }
                            for (int p = 1; p < ks; ++p) {
                                const uint32_t bp = (uint32_t) p * stride_b;
                                bf16_slm_acc_tile<RC>(bp, Cg);
                                bf16_slm_acc_tile<RC>(bp + tile_bytes, Cu);
                            }
                        } else {
                            for (int s = ks >> 1; s > 0; s >>= 1) {
                                if (lid < s) {
                                    const uint32_t bp = (uint32_t) (lid + s) * stride_b;
                                    bf16_slm_acc_tile<RC>(bp, Cg);
                                    bf16_slm_acc_tile<RC>(bp + tile_bytes, Cu);
                                    if (s > 1) {
                                        bf16_slm_store_tile<RC>(base0, Cg);
                                        bf16_slm_store_tile<RC>(base0 + tile_bytes, Cu);
                                    }
                                }
                                if (s > 1) {
                                    barrier();
                                }
                            }
                            if (lid != 0) {
                                return;
                            }
                        }
                    }
                }

                simd<float, RC * NT> out;
                if (glu_op == GGML_GLU_OP_SWIGLU) {
                    out = (Cg / (1.0f + sycl::ext::intel::esimd::exp(-Cg))) * Cu;
                } else {
                    simd<float, RC * NT> a = 0.79788456f * Cg * (1.0f + 0.044715f * Cg * Cg);
                    simd<float, RC * NT> t = 1.0f - 2.0f / (sycl::ext::intel::esimd::exp(2.0f * a) + 1.0f);
                    out = 0.5f * Cg * (1.0f + t) * Cu;
                }
                bf16_store_c_tile<RC>(dst, out, 0, ncols_dst, row0, nrows, ldd);
            });
    });
}

template <int RC, bool L2D>
static void bf16_esimd_xmx_glu_pick_ks(
        const void * vgate, const void * vup, const float * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int ldd,
        const int glu_op, dpct::queue_ptr stream) {
    constexpr int KS_MAX = (RC <= 4) ? 16 : 8;
    const int n_tiles = (nrows + 15) / 16;
    const int n_k     = ncols / 16;
    int ks = 1;
    while (ks * 2 <= KS_MAX && ks * 2 <= n_k && n_tiles * ks < 1024) {
        ks *= 2;
    }
    if (ks == 1) {
        bf16_esimd_xmx_glu_launch<RC, 1, L2D>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, 1, glu_op, stream);
    } else {
        bf16_esimd_xmx_glu_launch<RC, KS_MAX, L2D>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, ks, glu_op, stream);
    }
}

static void bf16_esimd_xmx_glu_dispatch_le8(
        const void * vgate, const void * vup, const float * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int ldd,
        const int glu_op, dpct::queue_ptr stream) {
    if (ncols_dst == 1) {
        launch_mul_mat_vec_bf16_glu_f32(vgate, vup, vy, dst, ncols, nrows, glu_op, stream);
        return;
    }
    const bool l2d = (((uintptr_t) vgate % 64) == 0) && (((uintptr_t) vup % 64) == 0) &&
                     (((uintptr_t) vy % 64) == 0) && ((ncols * 2) >= 64) && (((ncols * 2) % 16) == 0);
    if (l2d) {
        switch (ncols_dst) {
            case 2:  bf16_esimd_xmx_glu_pick_ks<2, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream); break;
            case 3:  bf16_esimd_xmx_glu_pick_ks<3, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream); break;
            case 4:  bf16_esimd_xmx_glu_pick_ks<4, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream); break;
            case 5:
            case 6:  bf16_esimd_xmx_glu_pick_ks<6, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream); break;
            default: bf16_esimd_xmx_glu_pick_ks<8, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream); break;
        }
    } else {
        if (ncols_dst <= 4) {
            bf16_esimd_xmx_glu_pick_ks<4, false>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream);
        } else {
            bf16_esimd_xmx_glu_pick_ks<8, false>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, glu_op, stream);
        }
    }
}
#endif

#if defined(GGML_SYCL_DMMV_HAS_ESIMD) && defined(GGML_SYCL_MMVQ_HAS_XMX) && defined(GGML_SYCL_HAS_BF16)
template <int N_BLK, int KS, bool L2D>
static void bf16_esimd_xmx_glu_wide_launch(
        const void * vgate, const void * vup, const float * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int ldd,
        const int ks, const int glu_op, dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16    = sycl::ext::oneapi::bfloat16;

    constexpr int NT  = 16;
    constexpr int RC  = 8;
    constexpr int NC  = N_BLK * RC;

    const int      n_tiles = (nrows + NT - 1) / NT;
    const int      n_k     = ncols / 16;
    const unsigned pitch   = (unsigned) ncols * 2u - 1u;
    const unsigned h       = (unsigned) nrows - 1u;
    const unsigned vy_w    = (unsigned) ncols * 4u - 1u;
    const unsigned vy_h    = (unsigned) ncols_dst - 1u;

    sycl::ext::oneapi::experimental::properties props{ sycl::ext::intel::experimental::grf_size<256> };
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_tiles * ks), sycl::range<1>((size_t) ks)),
            props,
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                constexpr uint32_t blk_bytes = (uint32_t) (RC * NT * sizeof(float));
                constexpr uint32_t slm_bytes = (KS > 1) ? (uint32_t) (KS * 2u * N_BLK * blk_bytes) : 0u;
                if constexpr (slm_bytes > 0) {
                    slm_init<slm_bytes>();
                }
                const int tile = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int row0 = tile * NT;

                simd<float, RC * NT> Cg0 = 0.0f, Cu0 = 0.0f;
                simd<float, RC * NT> Cg1 = 0.0f, Cu1 = 0.0f;
                simd<float, (N_BLK >= 3 ? RC : 1) * NT> Cg2 = 0.0f, Cu2 = 0.0f;

                for (int kb = lid; kb < n_k; kb += ks) {
                    simd<uint32_t, 128> bg_u, bu_u;
                    if constexpr (L2D) {
                        bg_u = load_2d<uint32_t, 8, NT, 1, true, false>((const uint32_t *) vgate, pitch, h, pitch, kb * 8, row0);
                        bu_u = load_2d<uint32_t, 8, NT, 1, true, false>((const uint32_t *) vup,   pitch, h, pitch, kb * 8, row0);
                    } else {
                        for (int n = 0; n < NT; ++n) {
                            const int r = (row0 + n < nrows) ? (row0 + n) : (nrows - 1);
                            bg_u.template select<8, NT>(n) = block_load<uint32_t, 8>(
                                (const uint32_t *) ((const uint16_t *) vgate + (size_t) r * ncols + (size_t) kb * 16), element_aligned);
                            bu_u.template select<8, NT>(n) = block_load<uint32_t, 8>(
                                (const uint32_t *) ((const uint16_t *) vup   + (size_t) r * ncols + (size_t) kb * 16), element_aligned);
                        }
                    }
                    simd<bf16, 256> Bg = bg_u.template bit_cast_view<bf16>();
                    simd<bf16, 256> Bu = bu_u.template bit_cast_view<bf16>();

                    {
                        simd<bf16, RC * 16> A = bf16_load_a_tile<RC, L2D>(vy, vy_w, vy_h, 0, ncols_dst, ncols, kb);
                        Cg0 = xmx::dpas<8, RC, float, float>(Cg0, Bg, A);
                        Cu0 = xmx::dpas<8, RC, float, float>(Cu0, Bu, A);
                    }
                    {
                        simd<bf16, RC * 16> A = bf16_load_a_tile<RC, L2D>(vy, vy_w, vy_h, RC, ncols_dst, ncols, kb);
                        Cg1 = xmx::dpas<8, RC, float, float>(Cg1, Bg, A);
                        Cu1 = xmx::dpas<8, RC, float, float>(Cu1, Bu, A);
                    }
                    if constexpr (N_BLK >= 3) {
                        simd<bf16, RC * 16> A = bf16_load_a_tile<RC, L2D>(vy, vy_w, vy_h, 2 * RC, ncols_dst, ncols, kb);
                        Cg2 = xmx::dpas<8, RC, float, float>(Cg2, Bg, A);
                        Cu2 = xmx::dpas<8, RC, float, float>(Cu2, Bu, A);
                    }
                }

                if constexpr (KS > 1) {
                    if (ks > 1) {
                        const uint32_t stride_b = (uint32_t) (2u * N_BLK * blk_bytes);
                        const uint32_t base0    = (uint32_t) lid * stride_b;
                        bf16_slm_store_tile<RC>(base0 + 0u * blk_bytes, Cg0);
                        bf16_slm_store_tile<RC>(base0 + 1u * blk_bytes, Cu0);
                        bf16_slm_store_tile<RC>(base0 + 2u * blk_bytes, Cg1);
                        bf16_slm_store_tile<RC>(base0 + 3u * blk_bytes, Cu1);
                        if constexpr (N_BLK >= 3) {
                            bf16_slm_store_tile<RC>(base0 + 4u * blk_bytes, Cg2);
                            bf16_slm_store_tile<RC>(base0 + 5u * blk_bytes, Cu2);
                        }
                        barrier();
                        for (int s = ks >> 1; s > 0; s >>= 1) {
                            if (lid < s) {
                                const uint32_t bp = (uint32_t) (lid + s) * stride_b;
                                bf16_slm_acc_tile<RC>(bp + 0u * blk_bytes, Cg0);
                                bf16_slm_acc_tile<RC>(bp + 1u * blk_bytes, Cu0);
                                bf16_slm_acc_tile<RC>(bp + 2u * blk_bytes, Cg1);
                                bf16_slm_acc_tile<RC>(bp + 3u * blk_bytes, Cu1);
                                if constexpr (N_BLK >= 3) {
                                    bf16_slm_acc_tile<RC>(bp + 4u * blk_bytes, Cg2);
                                    bf16_slm_acc_tile<RC>(bp + 5u * blk_bytes, Cu2);
                                }
                                if (s > 1) {
                                    bf16_slm_store_tile<RC>(base0 + 0u * blk_bytes, Cg0);
                                    bf16_slm_store_tile<RC>(base0 + 1u * blk_bytes, Cu0);
                                    bf16_slm_store_tile<RC>(base0 + 2u * blk_bytes, Cg1);
                                    bf16_slm_store_tile<RC>(base0 + 3u * blk_bytes, Cu1);
                                    if constexpr (N_BLK >= 3) {
                                        bf16_slm_store_tile<RC>(base0 + 4u * blk_bytes, Cg2);
                                        bf16_slm_store_tile<RC>(base0 + 5u * blk_bytes, Cu2);
                                    }
                                }
                            }
                            if (s > 1) {
                                barrier();
                            }
                        }
                        if (lid != 0) {
                            return;
                        }
                    }
                }

                auto apply_and_store = [&](const simd<float, RC * NT> & Cg, const simd<float, RC * NT> & Cu, int col0) [[intel::sycl_explicit_simd]] {
                    simd<float, RC * NT> out;
                    if (glu_op == GGML_GLU_OP_SWIGLU) {
                        out = (Cg / (1.0f + sycl::ext::intel::esimd::exp(-Cg))) * Cu;
                    } else {
                        simd<float, RC * NT> a = 0.79788456f * Cg * (1.0f + 0.044715f * Cg * Cg);
                        simd<float, RC * NT> t = 1.0f - 2.0f / (sycl::ext::intel::esimd::exp(2.0f * a) + 1.0f);
                        out = 0.5f * Cg * (1.0f + t) * Cu;
                    }
                    bf16_store_c_tile<RC>(dst, out, col0, ncols_dst, row0, nrows, ldd);
                };
                apply_and_store(Cg0, Cu0, 0);
                apply_and_store(Cg1, Cu1, RC);
                if constexpr (N_BLK >= 3) {
                    apply_and_store(Cg2, Cu2, 2 * RC);
                }
            });
    });
}

template <int N_BLK, bool L2D>
static void bf16_esimd_xmx_glu_wide_pick_ks(
        const void * vgate, const void * vup, const float * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst, const int ldd,
        const int glu_op, dpct::queue_ptr stream) {
    constexpr int KS_MAX = 8;
    const int n_tiles = (nrows + 15) / 16;
    const int n_k     = ncols / 16;
    int ks = 1;
    while (ks * 2 <= KS_MAX && ks * 2 <= n_k && n_tiles * ks < 1024) {
        ks *= 2;
    }
    if (ks == 1) {
        bf16_esimd_xmx_glu_wide_launch<N_BLK, 1, L2D>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, 1, glu_op, stream);
    } else {
        bf16_esimd_xmx_glu_wide_launch<N_BLK, KS_MAX, L2D>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, ks, glu_op, stream);
    }
}
#endif

bool ggml_sycl_mul_mat_bf16_glu(
        enum ggml_glu_op glu_op,
        const void * vgate, const void * vup, const float * vy, float * dst,
        int ncols, int nrows, int ncols_dst, int ldd, int device, dpct::queue_ptr stream) {
#if defined(GGML_SYCL_DMMV_HAS_BF16) && defined(GGML_SYCL_HAS_BF16)
    static const int fuse_bf16_glu = ggml_sycl_get_env("GGML_SYCL_FUSE_BF16_GLU", 1);
    if (!fuse_bf16_glu || (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) ||
        ncols < 16 || (ncols % 16) != 0 || nrows < 1 || ncols_dst < 1 || ncols_dst > 32) {
        return false;
    }
    if (ncols_dst == 1) {
        launch_mul_mat_vec_bf16_glu_f32(vgate, vup, vy, dst, ncols, nrows, (int) glu_op, stream);
        return true;
    }
#if defined(GGML_SYCL_DMMV_HAS_ESIMD) && defined(GGML_SYCL_MMVQ_HAS_XMX)
    static const int bf16_esimd = ggml_sycl_get_env("GGML_SYCL_BF16_ESIMD", 1);
    if (!bf16_esimd || !g_ggml_sycl_enable_esimd || !g_ggml_sycl_enable_xmx_esimd || !ggml_sycl_xmx_enabled(device)) {
        return false;
    }
    const bool l2d = (((uintptr_t) vgate % 64) == 0) && (((uintptr_t) vup % 64) == 0) &&
                     (((uintptr_t) vy % 64) == 0) && ((ncols * 2) >= 64) && (((ncols * 2) % 16) == 0);
    if (ncols_dst <= 8) {
        bf16_esimd_xmx_glu_dispatch_le8(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, (int) glu_op, stream);
    } else if (ncols_dst <= 16) {
        if (l2d) {
            bf16_esimd_xmx_glu_wide_pick_ks<2, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, (int) glu_op, stream);
        } else {
            bf16_esimd_xmx_glu_wide_pick_ks<2, false>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, (int) glu_op, stream);
        }
    } else if (ncols_dst <= 24) {
        if (l2d) {
            bf16_esimd_xmx_glu_wide_pick_ks<3, true>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, (int) glu_op, stream);
        } else {
            bf16_esimd_xmx_glu_wide_pick_ks<3, false>(vgate, vup, vy, dst, ncols, nrows, ncols_dst, ldd, (int) glu_op, stream);
        }
    } else {
        ggml_sycl_mul_mat_bf16_glu(glu_op, vgate, vup, vy, dst, ncols, nrows, 16, ldd, device, stream);
        ggml_sycl_mul_mat_bf16_glu(glu_op, vgate, vup, vy + (size_t) 16 * ncols, dst + (size_t) 16 * ldd,
                                   ncols, nrows, ncols_dst - 16, ldd, device, stream);
    }
    return true;
#else
    GGML_UNUSED(device);
    return false;
#endif
#else
    GGML_UNUSED(glu_op); GGML_UNUSED(vgate); GGML_UNUSED(vup); GGML_UNUSED(vy); GGML_UNUSED(dst);
    GGML_UNUSED(ncols); GGML_UNUSED(nrows); GGML_UNUSED(ncols_dst); GGML_UNUSED(ldd); GGML_UNUSED(device); GGML_UNUSED(stream);
    return false;
#endif
}

// Fused shared-expert gated residual add:
//   gate[t] = sigmoid(dot(w[0..K), cur[0..K, t]))
//   dst[0..D, t] = moe[0..D, t] + shexp[0..D, t] * gate[t]
void ggml_sycl_op_gated_shexp_add_fused(
        const float * w, const float * cur, const float * shexp, const float * moe, float * dst,
        int K, int D, int n_tokens, int device, dpct::queue_ptr stream) {
    const int k4     = K / 4;
    const int d4_len = D / 4;
    const int max_wg = std::min(256, ggml_sycl_info().max_work_group_sizes[device]);
    int wg = WARP_SIZE;
    while (wg * 2 <= max_wg && wg < std::max(k4, d4_len)) {
        wg *= 2;
    }
    const int nwarps = wg / WARP_SIZE;
    const sycl::range<3> global_dims(1, 1, (size_t) n_tokens);
    const sycl::range<3> block_dims(1, 1, (size_t) wg);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_sum(sycl::range<1>(nwarps), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(global_dims * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int it  = (int) item_ct1.get_group(2);
                const int tid = (int) item_ct1.get_local_id(2);

                const sycl::float4 * w4 = reinterpret_cast<const sycl::float4 *>(w);
                const sycl::float4 * c4 = reinterpret_cast<const sycl::float4 *>(cur + (size_t) it * K);

                float dot = 0.0f;
                for (int i = tid; i < k4; i += wg) {
                    dot += sycl::dot(w4[i], c4[i]);
                }

                dot = warp_reduce_sum(dot, item_ct1);
                if (wg > WARP_SIZE) {
                    const auto sub_group = item_ct1.get_sub_group();
                    if (sub_group.get_local_linear_id() == 0) {
                        s_sum[sub_group.get_group_linear_id()] = dot;
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                    const size_t nreduce = ceil_div((size_t) nwarps, (size_t) WARP_SIZE);
                    dot = 0.0f;
                    for (size_t i = 0; i < nreduce; ++i) {
                        const size_t idx = sub_group.get_local_linear_id() + i * WARP_SIZE;
                        if (idx < (size_t) nwarps) {
                            dot += s_sum[idx];
                        }
                    }
                    dot = warp_reduce_sum(dot, item_ct1);
                }

                const float gate = 1.0f / (1.0f + sycl::exp(-dot));

                const sycl::float4 * s4 = reinterpret_cast<const sycl::float4 *>(shexp + (size_t) it * D);
                const sycl::float4 * m4 = reinterpret_cast<const sycl::float4 *>(moe   + (size_t) it * D);
                sycl::float4 *       d4 = reinterpret_cast<sycl::float4 *>(dst   + (size_t) it * D);

                for (int i = tid; i < d4_len; i += wg) {
                    d4[i] = m4[i] + s4[i] * gate;
                }
            });
    });
}


// Direct vectorized F32 small-batch MUL_MAT (N = 1..16) bypassing oneMKL launch overhead
// on MoE router gates, shared-expert gates (e.g. [3072x1]), and small F32 projections.
template <int NC, int N_SG>
static void f32_small_mm_vec4_launch(const float * vx, const float * vy, float * dst,
                                     const int ncols, const int nrows, const int ncols_dst,
                                     const int ldd, dpct::queue_ptr stream) {
    const int nvec = ncols / 4;
    if constexpr (N_SG == 1) {
        constexpr int ROWS_PER_WG = 4;
        const int n_wg = (nrows + ROWS_PER_WG - 1) / ROWS_PER_WG;
        stream->parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_wg * ROWS_PER_WG, WARP_SIZE),
                              sycl::range<2>(ROWS_PER_WG, WARP_SIZE)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int row = (int) it.get_global_id(0);
                if (row >= nrows) {
                    return;
                }
                const int            lane = (int) it.get_local_id(1);
                const sycl::float4 * xv   = (const sycl::float4 *) (vx + (size_t) row * ncols);
                const sycl::float4 * yv   = (const sycl::float4 *) vy;

                float acc[NC];
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    acc[c] = 0.0f;
                }
                for (int i = lane; i < nvec; i += WARP_SIZE) {
                    const sycl::float4 w = xv[i];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int cc = (c < ncols_dst) ? c : 0;
                        const sycl::float4 a = yv[(size_t) cc * nvec + i];
                        acc[c] = sycl::fma(w.x(), a.x(),
                                 sycl::fma(w.y(), a.y(),
                                 sycl::fma(w.z(), a.z(),
                                 sycl::fma(w.w(), a.w(), acc[c]))));
                    }
                }
                auto sg = it.get_sub_group();
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                    if (lane == 0 && c < ncols_dst) {
                        dst[(size_t) c * ldd + row] = sum;
                    }
                }
            });
    } else {
        static_assert(N_SG <= WARP_SIZE, "N_SG must fit in one subgroup for final reduction");
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) N_SG * NC), cgh);
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>((size_t) nrows * N_SG, WARP_SIZE),
                                  sycl::range<2>(N_SG, WARP_SIZE)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    const int            row   = (int) it.get_group(0);
                    const int            sg_id = (int) it.get_local_id(0);
                    const int            lane  = (int) it.get_local_id(1);
                    const int            tid   = sg_id * WARP_SIZE + lane;
                    const sycl::float4 * xv    = (const sycl::float4 *) (vx + (size_t) row * ncols);
                    const sycl::float4 * yv    = (const sycl::float4 *) vy;

                    float acc[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        acc[c] = 0.0f;
                    }
                    for (int i = tid; i < nvec; i += N_SG * WARP_SIZE) {
                        const sycl::float4 w = xv[i];
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int cc = (c < ncols_dst) ? c : 0;
                            const sycl::float4 a = yv[(size_t) cc * nvec + i];
                            acc[c] = sycl::fma(w.x(), a.x(),
                                     sycl::fma(w.y(), a.y(),
                                     sycl::fma(w.z(), a.z(),
                                     sycl::fma(w.w(), a.w(), acc[c]))));
                        }
                    }
                    auto sg = it.get_sub_group();
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                        if (lane == 0) {
                            smem[sg_id * NC + c] = sum;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if (sg_id == 0) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const float v = (lane < N_SG) ? smem[lane * NC + c] : 0.0f;
                            const float total = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                            if (lane == 0 && c < ncols_dst) {
                                dst[(size_t) c * ldd + row] = total;
                            }
                        }
                    }
                });
        });
    }
}

template <int NC>
static void f32_small_mm_pick_nsg(const float * vx, const float * vy, float * dst,
                                  const int ncols, const int nrows, const int ncols_dst,
                                  const int ldd, dpct::queue_ptr stream) {
    const int nvec = ncols / 4;
    if (nrows <= 32 && nvec >= 16 * WARP_SIZE) {
        f32_small_mm_vec4_launch<NC, 16>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
    } else if (nrows <= 256 && nvec >= 4 * WARP_SIZE) {
        f32_small_mm_vec4_launch<NC, 4>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
    } else {
        f32_small_mm_vec4_launch<NC, 1>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
    }
}

static void f32_small_mm_scalar_launch(const float * vx, const float * vy, float * dst,
                                       const int ncols, const int nrows, const int ncols_dst,
                                       const int ldd, dpct::queue_ptr stream) {
    constexpr int ROWS_PER_WG = 4;
    const int n_wg = (nrows + ROWS_PER_WG - 1) / ROWS_PER_WG;
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_wg * ROWS_PER_WG, WARP_SIZE),
                          sycl::range<2>(ROWS_PER_WG, WARP_SIZE)),
        [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int row = (int) it.get_global_id(0);
            if (row >= nrows) {
                return;
            }
            const int     lane  = (int) it.get_local_id(1);
            const float * x_row = vx + (size_t) row * ncols;
            float acc[16];
            for (int c = 0; c < ncols_dst; ++c) {
                acc[c] = 0.0f;
            }
            for (int i = lane; i < ncols; i += WARP_SIZE) {
                const float w = x_row[i];
                for (int c = 0; c < ncols_dst; ++c) {
                    acc[c] = sycl::fma(w, vy[(size_t) c * ncols + i], acc[c]);
                }
            }
            auto sg = it.get_sub_group();
            for (int c = 0; c < ncols_dst; ++c) {
                const float sum = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                if (lane == 0) {
                    dst[(size_t) c * ldd + row] = sum;
                }
            }
        });
}

bool ggml_sycl_mul_mat_f32_small(
        const float * vx, const float * vy, float * dst,
        int ncols, int nrows, int ncols_dst, int ldd, dpct::queue_ptr stream) {
    static const int mode = ggml_sycl_get_env("GGML_SYCL_F32_SMALL_MM", 1);
    if (mode <= 0 || ncols < 1 || nrows < 1 || ncols_dst < 1 || ncols_dst > 16) {
        return false;
    }
    const bool vec4_ok = ((ncols % 4) == 0) && (((uintptr_t) vx % 16) == 0) && (((uintptr_t) vy % 16) == 0);
    if (!vec4_ok) {
        f32_small_mm_scalar_launch(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream);
        return true;
    }
    switch (ncols_dst) {
        case 1:  f32_small_mm_pick_nsg<1>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 2:  f32_small_mm_pick_nsg<2>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 3:  f32_small_mm_pick_nsg<3>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 4:  f32_small_mm_pick_nsg<4>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 5:
        case 6:  f32_small_mm_pick_nsg<6>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 7:
        case 8:  f32_small_mm_pick_nsg<8>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 9:  f32_small_mm_pick_nsg<9>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 10: f32_small_mm_pick_nsg<10>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        case 11:
        case 12: f32_small_mm_pick_nsg<12>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
        default: f32_small_mm_pick_nsg<16>(vx, vy, dst, ncols, nrows, ncols_dst, ldd, stream); break;
    }
    return true;
}

void ggml_sycl_op_dequantize_mul_mat_vec(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const dpct::queue_ptr &stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    // on some GPUs it is faster to convert src1 to half and to use half precision intrinsics
#ifdef GGML_SYCL_F16
    ggml_sycl_pool_alloc<sycl::half> src1_dfloat_a(ctx.pool());
    sycl::half *src1_dfloat = nullptr; // dfloat == half

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // The ESIMD Q8_0 kernel reads F32 activations.
    const bool q8_0_esimd = src0->type == GGML_TYPE_Q8_0 && g_ggml_sycl_enable_esimd &&
                            ((ggml_tensor_extra_gpu *) dst->src[0]->extra) &&
                            ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder;
#else
    const bool q8_0_esimd = false;
#endif

    bool src1_convert_f16 =
        src0->type == GGML_TYPE_Q1_0 ||
        src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_1 ||
        src0->type == GGML_TYPE_Q5_0 || src0->type == GGML_TYPE_Q5_1 ||
        (src0->type == GGML_TYPE_Q8_0 && !q8_0_esimd) || src0->type == GGML_TYPE_F16;

    if (src1_convert_f16) {
        scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                             " : converting src1 to fp16");
        src1_dfloat = src1_dfloat_a.alloc(ne00);
        const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
        GGML_ASSERT(to_fp16_sycl != nullptr);
        to_fp16_sycl(src1_ddf_i, src1_dfloat, ne00, stream);
    }
#else
    const dfloat * src1_dfloat = (const dfloat *) src1_ddf_i; // dfloat == float, no conversion
#endif // GGML_SYCL_F16

    switch (src0->type) {
        case GGML_TYPE_Q1_0:
            if ((ggml_tensor_extra_gpu*)dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                launch_dequantize_mul_mat_vec_reorder<QK1_0, QR1_0, QK1_0/8, dequantize_q1_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            } else {
                launch_dequantize_mul_mat_vec<QK1_0, QR1_0, dequantize_q1_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_0:
            if ((ggml_tensor_extra_gpu*)dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu*)dst->src[0]->extra)->optimized_feature.reorder) {
                launch_dequantize_mul_mat_vec_reorder<QK4_0, QR4_0, QK4_0/2, dequantize_q4_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            } else {
                launch_dequantize_mul_mat_vec<QK4_0, QR4_0, dequantize_q4_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_1:
            launch_dequantize_mul_mat_vec<QK4_1, QR4_1, dequantize_q4_1>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q5_0:
            launch_dequantize_mul_mat_vec<QK5_0, QR5_0, dequantize_q5_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q5_1:
            launch_dequantize_mul_mat_vec<QK5_1, QR5_1, dequantize_q5_1>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
        case GGML_TYPE_Q8_0:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q8_0_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                } else
#endif
                {
                    launch_dequantize_mul_mat_vec_reorder<QK8_0, QR8_0, QK8_0, dequantize_q8_0_reorder>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec<QK8_0, QR8_0, dequantize_q8_0>(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q2_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q2_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q2_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2, dequantize_mul_mat_vec_q2_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q3_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q3_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q3_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q3_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q4_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q4_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q4_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q4_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q5_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q5_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q5_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q5_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_Q6_K:
            if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
                if (g_ggml_sycl_enable_esimd) {
                    dequantize_mul_mat_vec_q6_K_sycl_reorder_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
                else
#endif
                {
                    launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q6_k_reorder>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
                }
            } else {
                launch_dequantize_mul_mat_vec_k<2/K_QUANTS_PER_ITERATION, dequantize_mul_mat_vec_q6_k>(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            }
            break;
        case GGML_TYPE_F16:
            convert_mul_mat_vec_f16_sycl(src0_dd_i, src1_dfloat, dst_dd_i, ne00, row_diff, stream);
            break;
#ifdef GGML_SYCL_DMMV_HAS_BF16
        case GGML_TYPE_BF16: {
            static const int bf16_esimd_n1 = ggml_sycl_get_env("GGML_SYCL_BF16_ESIMD_N1", 0);
            if (bf16_esimd_n1 && ggml_sycl_xmx_enabled(ctx.device) &&
                ggml_sycl_mul_mat_bf16_esimd(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, 1, row_diff, stream)) {
                break;
            }
            convert_mul_mat_vec_bf16_f32_sycl(src0_dd_i, src1_ddf_i, dst_dd_i, ne00, row_diff, stream);
            break;
        }
#endif
        default:
            printf("ggml_sycl_op_dequantize_mul_mat_vec unsupported GGML_TYPE %d\n", src0->type);
            GGML_ABORT("fatal error");
    }

    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_ncols);
    GGML_UNUSED(src1_padded_row_size);
    GGML_UNUSED(ctx);
}


template <bool REORDERED>
static void q8_0_mm_gdn_beta_alpha_sycl(
        const void * __restrict__ w_data,
        const float * __restrict__ x_data,
        const float * __restrict__ dt_data,
        const float * __restrict__ ssm_a_data,
        float * __restrict__ gate_out,
        float * __restrict__ beta_out,
        const int K, const int H, const int T,
        const int alpha_row_off, const int beta_row_off,
        dpct::queue_ptr stream) {
    const int M       = 2 * H;
    const int nb      = K / QK8_0;
    const int n_tiles = (T + 7) / 8;
    const size_t total_blks = (size_t) M * nb;
    constexpr int WG = 256; // 4 threads per Q8_0 block (8 elements per thread), 64 blocks per step

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_tiles, (size_t) M * WG), sycl::range<2>(1, WG)),
        [=](sycl::nd_item<2> it) {
            const int t0  = (int) it.get_group(0) * 8;
            const int r   = (int) it.get_group(1);
            const int tid = (int) it.get_local_id(1);
            const int b_tid = tid >> 2;          // 0..63 block index within step
            const int q_off = (tid & 3) * 8;     // 0, 8, 16, 24 within 32-elem block

            const bool is_alpha = (r >= alpha_row_off && r < alpha_row_off + H);
            const int  h        = is_alpha ? (r - alpha_row_off) : (r - beta_row_off);

            const int8_t *     qs_all = REORDERED ? reinterpret_cast<const int8_t *>(w_data) : nullptr;
            const sycl::half * d_all  = REORDERED ? reinterpret_cast<const sycl::half *>(qs_all + total_blks * QK8_0) : nullptr;
            const block_q8_0 * blks   = REORDERED ? nullptr : (reinterpret_cast<const block_q8_0 *>(w_data) + (size_t) r * nb);

            {
                const int tc = (T - t0 < 8) ? (T - t0) : 8;
                float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
                for (int b = b_tid; b < nb; b += (WG >> 2)) {
                    float d;
                    const int8_t * qp;
                    if constexpr (REORDERED) {
                        const size_t ib = (size_t) r * nb + b;
                        d  = static_cast<float>(d_all[ib]);
                        qp = qs_all + ib * QK8_0 + q_off;
                    } else {
                        d  = static_cast<float>(blks[b].d);
                        qp = blks[b].qs + q_off;
                    }
                    float qf[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        qf[j] = static_cast<float>(qp[j]);
                    }
                    const int k_base = b * QK8_0 + q_off;
                    for (int t = 0; t < tc; ++t) {
                        const float * xt = x_data + (size_t) (t0 + t) * K + k_base;
                        float p = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            p = sycl::fma(qf[j], xt[j], p);
                        }
                        acc[t] = sycl::fma(d, p, acc[t]);
                    }
                }
                for (int t = 0; t < tc; ++t) {
                    const float v = sycl::reduce_over_group(it.get_group(), acc[t], sycl::plus<float>());
                    if (tid == 0) {
                        const size_t idx = (size_t) (t0 + t) * H + h;
                        if (is_alpha) {
                            const float av = v + dt_data[h];
                            const float sp = (av > 20.0f) ? av : sycl::log(1.0f + sycl::exp(av));
                            gate_out[idx] = sp * ssm_a_data[h];
                        } else {
                            beta_out[idx] = 1.0f / (1.0f + sycl::exp(-v));
                        }
                    }
                }
            }
        });
}

void ggml_sycl_op_q8_0_mm_gdn_beta_alpha_fused(
        const void * w_data, bool reordered, const float * x_data,
        const float * dt_data, const float * ssm_a_data,
        float * gate_out, float * beta_out,
        int K, int H, int T, int alpha_row_off, int beta_row_off,
        int device, dpct::queue_ptr stream) {
    SYCL_CHECK(ggml_sycl_set_device(device));
    if (reordered) {
        q8_0_mm_gdn_beta_alpha_sycl<true>(w_data, x_data, dt_data, ssm_a_data, gate_out, beta_out, K, H, T, alpha_row_off, beta_row_off, stream);
    } else {
        q8_0_mm_gdn_beta_alpha_sycl<false>(w_data, x_data, dt_data, ssm_a_data, gate_out, beta_out, K, H, T, alpha_row_off, beta_row_off, stream);
    }
}

bool ggml_sycl_p2p_allreduce_f32_unidir_esimd(
        float * out0, float * out1, size_t nelem, dpct::queue_ptr q0, sycl::event & e_done) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (nelem == 0 || (nelem % 128) != 0 || (((uintptr_t) out0 & 63) != 0) || (((uintptr_t) out1 & 63) != 0)) {
        return false;
    }
    const size_t nblk = nelem / 128;
    const size_t wg   = std::min<size_t>(nblk, 16);
    const size_t nwg  = (nblk + wg - 1) / wg;
    e_done = q0->parallel_for(
        sycl::nd_range<1>(nwg * wg, wg),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            const size_t idx = it.get_global_id(0);
            if (idx >= nblk) {
                return;
            }
            const size_t off = idx * 128;
            simd<float, 128> s = block_load<float, 128>(out0 + off) + block_load<float, 128>(out1 + off);
            block_store<float, 128>(out0 + off, s);
            block_store<float, 128>(out1 + off, s);
        });
    return true;
#else
    GGML_UNUSED_VARS(out0, out1, nelem, q0, e_done);
    return false;
#endif
}

bool ggml_sycl_p2p_allreduce_f32_dualpush_esimd(
        float * out0, float * out1, float * scratch0, float * scratch1, size_t nelem,
        dpct::queue_ptr q0, dpct::queue_ptr q1) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (nelem == 0 || (nelem % 128) != 0 ||
        (((uintptr_t) out0 & 63) != 0) || (((uintptr_t) out1 & 63) != 0) ||
        (((uintptr_t) scratch0 & 63) != 0) || (((uintptr_t) scratch1 & 63) != 0)) {
        return false;
    }
    const size_t nblk = nelem / 128;
    const size_t wg   = std::min<size_t>(nblk, 16);
    const size_t nwg  = (nblk + wg - 1) / wg;
    const sycl::nd_range<1> ndr(nwg * wg, wg);

    // Full-duplex posted PCIe writes (zero non-posted PCIe reads): q0 pushes out0->scratch1, q1 pushes out1->scratch0
    sycl::event e0_push = q0->parallel_for(ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk) {
            return;
        }
        const size_t off = idx * 128;
        block_store<float, 128>(scratch1 + off, block_load<float, 128>(out0 + off));
    });
    sycl::event e1_push = q1->parallel_for(ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk) {
            return;
        }
        const size_t off = idx * 128;
        block_store<float, 128>(scratch0 + off, block_load<float, 128>(out1 + off));
    });
    q0->ext_oneapi_submit_barrier({e1_push});
    q1->ext_oneapi_submit_barrier({e0_push});
    q0->parallel_for(ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk) {
            return;
        }
        const size_t off = idx * 128;
        block_store<float, 128>(out0 + off, block_load<float, 128>(out0 + off) + block_load<float, 128>(scratch0 + off));
    });
    q1->parallel_for(ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk) {
            return;
        }
        const size_t off = idx * 128;
        block_store<float, 128>(out1 + off, block_load<float, 128>(out1 + off) + block_load<float, 128>(scratch1 + off));
    });
    return true;
#else
    GGML_UNUSED_VARS(out0, out1, scratch0, scratch1, nelem, q0, q1);
    return false;
#endif
}


bool ggml_sycl_p2p_allreduce_f32_fused_5op_dualpush_esimd(
        float * out0, float * out1, float * scratch0, float * scratch1,
        const float * post_w0, const float * post_w1,
        const float * res_in0, const float * res_in1,
        float * res_out0, float * res_out1,
        const float * pre_w0, const float * pre_w1,
        float * norm_out0, float * norm_out1,
        size_t ncols, size_t nrows, float post_eps, float pre_eps,
        bool use_dualpush, bool need_q1_barrier, dpct::queue_ptr q0, dpct::queue_ptr q1) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (ncols == 0 || nrows == 0 || (ncols % 128) != 0 || ncols > 8192) {
        return false;
    }
    const auto aligned16 = [](const void * p) { return (((uintptr_t) p) & 15u) == 0; };
    if (!aligned16(out0) || !aligned16(out1) ||
        !aligned16(post_w0) || !aligned16(post_w1) || !aligned16(res_in0) || !aligned16(res_in1) ||
        !aligned16(res_out0) || !aligned16(res_out1) || !aligned16(pre_w0) || !aligned16(pre_w1) ||
        !aligned16(norm_out0) || !aligned16(norm_out1)) {
        return false;
    }

    constexpr int WG = 32;
    const int nblk = (int) (ncols / 128);
    const float inv_n = 1.0f / (float) ncols;
    const sycl::nd_range<1> r_ndr(nrows * WG, WG);

    if (!use_dualpush) {
        if (need_q1_barrier) {
            sycl::event e1_ready = q1->ext_oneapi_submit_barrier();
            q0->ext_oneapi_submit_barrier({e1_ready});
        }
        sycl::event e_done = q0->parallel_for(r_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            slm_init<WG * sizeof(float)>();
            const size_t row  = it.get_group(0);
            const int    tid  = (int) it.get_local_id(0);
            const size_t roff = row * ncols;

            simd<float, 128> v0 = 0.0f, v1 = 0.0f;
            float ss1 = 0.0f;
            const int b0 = tid, b1 = tid + 32;
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; v0 = block_load<float, 128>(out0 + roff + c) + block_load<float, 128>(out1 + roff + c); ss1 += reduce<float>(v0 * v0, std::plus<>{}); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; v1 = block_load<float, 128>(out0 + roff + c) + block_load<float, 128>(out1 + roff + c); ss1 += reduce<float>(v1 * v1, std::plus<>{}); }

            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss1));
            barrier();
            const float tot1 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv1 = 1.0f / sqrt(simd<float, 1>(tot1 * inv_n + post_eps))[0];

            float ss2 = 0.0f;
            if (b0 < nblk) {
                const size_t c = (size_t) b0 * 128;
                v0 = (v0 * inv1) * block_load<float, 128>(post_w0 + c) + block_load<float, 128>(res_in0 + roff + c);
                block_store<float, 128>(res_out0 + roff + c, v0);
                block_store<float, 128>(res_out1 + roff + c, v0);
                ss2 += reduce<float>(v0 * v0, std::plus<>{});
            }
            if (b1 < nblk) {
                const size_t c = (size_t) b1 * 128;
                v1 = (v1 * inv1) * block_load<float, 128>(post_w0 + c) + block_load<float, 128>(res_in0 + roff + c);
                block_store<float, 128>(res_out0 + roff + c, v1);
                block_store<float, 128>(res_out1 + roff + c, v1);
                ss2 += reduce<float>(v1 * v1, std::plus<>{});
            }

            barrier();
            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss2));
            barrier();
            const float tot2 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv2 = 1.0f / sqrt(simd<float, 1>(tot2 * inv_n + pre_eps))[0];

            if (b0 < nblk) {
                const size_t c = (size_t) b0 * 128;
                simd<float, 128> o = (v0 * inv2) * block_load<float, 128>(pre_w0 + c);
                block_store<float, 128>(norm_out0 + roff + c, o);
                block_store<float, 128>(norm_out1 + roff + c, o);
            }
            if (b1 < nblk) {
                const size_t c = (size_t) b1 * 128;
                simd<float, 128> o = (v1 * inv2) * block_load<float, 128>(pre_w0 + c);
                block_store<float, 128>(norm_out0 + roff + c, o);
                block_store<float, 128>(norm_out1 + roff + c, o);
            }
        });
        if (need_q1_barrier) {
            q1->ext_oneapi_submit_barrier({e_done});
        } else {
            e_done.wait();
        }
        return true;
    }

    if (!scratch0 || !scratch1 || !aligned16(scratch0) || !aligned16(scratch1)) {
        return false;
    }
    const size_t nelem = ncols * nrows;
    const size_t nblk_all = nelem / 128;
    const size_t p_wg  = std::min<size_t>(nblk_all, 16);
    const size_t p_nwg = (nblk_all + p_wg - 1) / p_wg;
    const sycl::nd_range<1> p_ndr(p_nwg * p_wg, p_wg);
    sycl::event e0_push = q0->parallel_for(p_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk_all) return;
        const size_t off = idx * 128;
        block_store<float, 128>(scratch1 + off, block_load<float, 128>(out0 + off));
    });
    sycl::event e1_push = q1->parallel_for(p_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk_all) return;
        const size_t off = idx * 128;
        block_store<float, 128>(scratch0 + off, block_load<float, 128>(out1 + off));
    });
    q0->ext_oneapi_submit_barrier({e1_push});
    q1->ext_oneapi_submit_barrier({e0_push});

    auto launch_local = [&](dpct::queue_ptr q, const float * a, const float * b,
                            const float * pw, const float * ri, float * ro,
                            const float * nw, float * no) {
        q->parallel_for(r_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            slm_init<WG * sizeof(float)>();
            const size_t row  = it.get_group(0);
            const int    tid  = (int) it.get_local_id(0);
            const size_t roff = row * ncols;

            simd<float, 128> v0 = 0.0f, v1 = 0.0f;
            float ss1 = 0.0f;
            const int b0 = tid, b1 = tid + 32;
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; v0 = block_load<float, 128>(a + roff + c) + block_load<float, 128>(b + roff + c); ss1 += reduce<float>(v0 * v0, std::plus<>{}); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; v1 = block_load<float, 128>(a + roff + c) + block_load<float, 128>(b + roff + c); ss1 += reduce<float>(v1 * v1, std::plus<>{}); }

            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss1));
            barrier();
            const float tot1 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv1 = 1.0f / sqrt(simd<float, 1>(tot1 * inv_n + post_eps))[0];

            float ss2 = 0.0f;
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; v0 = (v0 * inv1) * block_load<float, 128>(pw + c) + block_load<float, 128>(ri + roff + c); block_store<float, 128>(ro + roff + c, v0); ss2 += reduce<float>(v0 * v0, std::plus<>{}); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; v1 = (v1 * inv1) * block_load<float, 128>(pw + c) + block_load<float, 128>(ri + roff + c); block_store<float, 128>(ro + roff + c, v1); ss2 += reduce<float>(v1 * v1, std::plus<>{}); }

            barrier();
            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss2));
            barrier();
            const float tot2 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv2 = 1.0f / sqrt(simd<float, 1>(tot2 * inv_n + pre_eps))[0];

            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; block_store<float, 128>(no + roff + c, (v0 * inv2) * block_load<float, 128>(nw + c)); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; block_store<float, 128>(no + roff + c, (v1 * inv2) * block_load<float, 128>(nw + c)); }
        });
    };

    launch_local(q0, out0, scratch0, post_w0, res_in0, res_out0, pre_w0, norm_out0);
    launch_local(q1, out1, scratch1, post_w1, res_in1, res_out1, pre_w1, norm_out1);
    return true;
#else
    GGML_UNUSED_VARS(out0, out1, scratch0, scratch1, post_w0, post_w1, res_in0, res_in1,
                     res_out0, res_out1, pre_w0, pre_w1, norm_out0, norm_out1,
                     ncols, nrows, post_eps, pre_eps, use_dualpush, need_q1_barrier, q0, q1);
    return false;
#endif
}

bool ggml_sycl_p2p_allreduce_f32_fused_2op_esimd(
        float * out0, float * out1, float * scratch0, float * scratch1,
        const float * post_w0, const float * post_w1,
        float * norm_out0, float * norm_out1,
        size_t ncols, size_t nrows, float post_eps,
        bool use_dualpush, bool need_q1_barrier, dpct::queue_ptr q0, dpct::queue_ptr q1) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    if (ncols == 0 || nrows == 0 || (ncols % 128) != 0 || ncols > 8192) {
        return false;
    }
    const auto aligned16 = [](const void * p) { return (((uintptr_t) p) & 15u) == 0; };
    if (!aligned16(out0) || !aligned16(out1) || !aligned16(post_w0) || !aligned16(post_w1) ||
        !aligned16(norm_out0) || !aligned16(norm_out1)) {
        return false;
    }
    constexpr int WG = 32;
    const int nblk = (int) (ncols / 128);
    const float inv_n = 1.0f / (float) ncols;
    const sycl::nd_range<1> r_ndr(nrows * WG, WG);

    if (!use_dualpush) {
        if (need_q1_barrier) {
            sycl::event e1_ready = q1->ext_oneapi_submit_barrier();
            q0->ext_oneapi_submit_barrier({e1_ready});
        }
        sycl::event e_done = q0->parallel_for(r_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            slm_init<WG * sizeof(float)>();
            const size_t row  = it.get_group(0);
            const int    tid  = (int) it.get_local_id(0);
            const size_t roff = row * ncols;
            simd<float, 128> v0 = 0.0f, v1 = 0.0f;
            float ss1 = 0.0f;
            const int b0 = tid, b1 = tid + 32;
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; v0 = block_load<float, 128>(out0 + roff + c) + block_load<float, 128>(out1 + roff + c); ss1 += reduce<float>(v0 * v0, std::plus<>{}); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; v1 = block_load<float, 128>(out0 + roff + c) + block_load<float, 128>(out1 + roff + c); ss1 += reduce<float>(v1 * v1, std::plus<>{}); }
            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss1));
            barrier();
            const float tot1 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv1 = 1.0f / sqrt(simd<float, 1>(tot1 * inv_n + post_eps))[0];
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; simd<float, 128> o = (v0 * inv1) * block_load<float, 128>(post_w0 + c); block_store<float, 128>(norm_out0 + roff + c, o); block_store<float, 128>(norm_out1 + roff + c, o); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; simd<float, 128> o = (v1 * inv1) * block_load<float, 128>(post_w0 + c); block_store<float, 128>(norm_out0 + roff + c, o); block_store<float, 128>(norm_out1 + roff + c, o); }
        });
        if (need_q1_barrier) {
            q1->ext_oneapi_submit_barrier({e_done});
        } else {
            e_done.wait();
        }
        return true;
    }

    if (!scratch0 || !scratch1 || !aligned16(scratch0) || !aligned16(scratch1)) {
        return false;
    }
    const size_t nblk_all = (ncols * nrows) / 128;
    const size_t p_wg  = std::min<size_t>(nblk_all, 16);
    const size_t p_nwg = (nblk_all + p_wg - 1) / p_wg;
    const sycl::nd_range<1> p_ndr(p_nwg * p_wg, p_wg);
    sycl::event e0_push = q0->parallel_for(p_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk_all) return;
        const size_t off = idx * 128;
        block_store<float, 128>(scratch1 + off, block_load<float, 128>(out0 + off));
    });
    sycl::event e1_push = q1->parallel_for(p_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
        using namespace sycl::ext::intel::esimd;
        const size_t idx = it.get_global_id(0);
        if (idx >= nblk_all) return;
        const size_t off = idx * 128;
        block_store<float, 128>(scratch0 + off, block_load<float, 128>(out1 + off));
    });
    q0->ext_oneapi_submit_barrier({e1_push});
    q1->ext_oneapi_submit_barrier({e0_push});

    auto launch_local2 = [&](dpct::queue_ptr q, const float * a, const float * b, const float * pw, float * no) {
        q->parallel_for(r_ndr, [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            using namespace sycl::ext::intel::esimd;
            slm_init<WG * sizeof(float)>();
            const size_t row  = it.get_group(0);
            const int    tid  = (int) it.get_local_id(0);
            const size_t roff = row * ncols;
            simd<float, 128> v0 = 0.0f, v1 = 0.0f;
            float ss1 = 0.0f;
            const int b0 = tid, b1 = tid + 32;
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; v0 = block_load<float, 128>(a + roff + c) + block_load<float, 128>(b + roff + c); ss1 += reduce<float>(v0 * v0, std::plus<>{}); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; v1 = block_load<float, 128>(a + roff + c) + block_load<float, 128>(b + roff + c); ss1 += reduce<float>(v1 * v1, std::plus<>{}); }
            slm_block_store<float, 1>((uint32_t) (tid * sizeof(float)), simd<float, 1>(ss1));
            barrier();
            const float tot1 = reduce<float>(slm_block_load<float, WG>(0), std::plus<>{});
            const float inv1 = 1.0f / sqrt(simd<float, 1>(tot1 * inv_n + post_eps))[0];
            if (b0 < nblk) { const size_t c = (size_t) b0 * 128; block_store<float, 128>(no + roff + c, (v0 * inv1) * block_load<float, 128>(pw + c)); }
            if (b1 < nblk) { const size_t c = (size_t) b1 * 128; block_store<float, 128>(no + roff + c, (v1 * inv1) * block_load<float, 128>(pw + c)); }
        });
    };
    launch_local2(q0, out0, scratch0, post_w0, norm_out0);
    launch_local2(q1, out1, scratch1, post_w1, norm_out1);
    return true;
#else
    GGML_UNUSED_VARS(out0, out1, scratch0, scratch1, post_w0, post_w1, norm_out0, norm_out1,
                     ncols, nrows, post_eps, use_dualpush, need_q1_barrier, q0, q1);
    return false;
#endif
}
