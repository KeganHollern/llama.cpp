#include "rope.hpp"
#include "cpy.hpp"
#include "convert.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml.h"

struct rope_corr_dims {
    float v[2];
};

struct mrope_sections {
    int v[4];
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / sycl::max(0.001f, high - low);
    return 1.0f - sycl::min(1.0f, sycl::max(0.0f, y));
}

template <bool forward>
static void rope_yarn(const float theta_extrap, const float freq_scale,
                      const rope_corr_dims corr_dims, const int64_t i0,
                      const float ext_factor, float mscale, float &cos_theta,
                      float &sin_theta) {
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float ramp_mix =
            rope_yarn_ramp(corr_dims.v[0], corr_dims.v[1], i0) * ext_factor;
        theta = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        mscale *= 1.0f + 0.1f * sycl::log(1.0f / freq_scale);
    }
    cos_theta = sycl::cos(theta) * mscale;
    sin_theta = sycl::sin(theta) * mscale;
    if (!forward) {
        sin_theta *= -1.0f;
    }
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_norm(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const float *freq_factors,
                      const int64_t *row_indices, const int64_t set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = i0 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = i0 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (set_rows_stride != 0) {
        idst = (int64_t) i1 * s1 + i0 + row_indices[i2] * set_rows_stride;
    }

    const auto &store_coaelsced = [&](float x0, float x1) {
        if constexpr (std::is_same_v<float, D>) {
            sycl::float2 v = sycl::float2(x0, x1);
            ggml_sycl_memcpy_1<8>(dst + idst, &v);
        } else if constexpr (std::is_same_v<sycl::half, D>) {
            sycl::half2 v = sycl::half2(x0, x1);
            ggml_sycl_memcpy_1<4>(dst + idst, &v);
        }
    };
    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        store_coaelsced(x[ix + 0], x[ix + 1]);
        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + 1];

    store_coaelsced(x0 * cos_theta - x1 * sin_theta,
                    x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_neox(const T *x, D *dst, const int ne00, const int ne01,
                      const int ne02, const int s01, const int s02,
                      const int s03, const int s1, const int s2, const int s3,
                      const int n_dims, const int n_offs, const int32_t *pos,
                      const float freq_scale, const float ext_factor,
                      const float attn_factor, const rope_corr_dims corr_dims,
                      const float theta_scale, const float *freq_factors,
                      const int64_t *row_indices, const int64_t set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = i0 / 2 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = i0 / 2 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (set_rows_stride != 0) {
        idst = (int64_t) i1 * s1 + i0 / 2 + row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const float theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = ggml_sycl_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs / 2 + n_dims / 2] = ggml_sycl_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T, typename D>
static void rope_multi(const T *x, D *dst, const int ne00, const int ne01,
                       const int ne02, const int s01, const int s02,
                       const int s03, const int s1, const int s2, const int s3,
                       const int n_dims, const int n_offs, const int32_t *pos,
                       const float freq_scale, const float ext_factor,
                       const float attn_factor, const rope_corr_dims corr_dims,
                       const float theta_scale, const float *freq_factors,
                       const mrope_sections sections, const bool is_imrope,
                       const int64_t *row_indices, const int64_t set_rows_stride) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int64_t idst = i0 / 2 + (int64_t) i1 * s1 + (int64_t) i2 * s2 + (int64_t) i3 * s3;
    const int64_t ix = i0 / 2 + (int64_t) i1 * s01 + (int64_t) i2 * s02 + (int64_t) i3 * s03;

    if (set_rows_stride != 0) {
        idst = (int64_t) i1 * s1 + i0 / 2 + row_indices[i2] * set_rows_stride;
    }

    if (i0 < n_offs || i0 >= n_offs + n_dims) {
        dst[idst + i0 / 2 + 0] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 0]);
        dst[idst + i0 / 2 + 1] = ggml_sycl_cast<D>(x[ix + i0 / 2 + 1]);

        return;
    }

    const int iw = i0 - n_offs; // relative idx

    const int sect_dims =
        sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (iw / 2) % sect_dims;

    float theta_base = 0.0;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) { // h
            theta_base = pos[i2 + ne02 * 1] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) { // w
            theta_base = pos[i2 + ne02 * 2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) { // t
            theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);
        } else {
            theta_base = pos[i2 + ne02 * 3] * dpct::pow(theta_scale, iw / 2.0f);
        }
    } else {
        if (sector < sections.v[0]) {
            theta_base = pos[i2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sections.v[0] && sector < sec_w) {
            theta_base = pos[i2 + ne02 * 1] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w && sector < sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 2] * dpct::pow(theta_scale, iw / 2.0f);
        } else if (sector >= sec_w + sections.v[2]) {
            theta_base = pos[i2 + ne02 * 3] * dpct::pow(theta_scale, iw / 2.0f);
        }
    }

    const float freq_factor = has_ff ? freq_factors[iw / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, iw,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    // idst/ix point at channel i0/2; the first channel of the rotated pair is n_offs + iw/2 = i0/2 + n_offs/2
    const float x0 = x[ix + n_offs / 2 + 0];
    const float x1 = x[ix + n_offs / 2 + n_dims / 2];

    dst[idst + n_offs / 2 + 0] = ggml_sycl_cast<D>(x0 * cos_theta - x1 * sin_theta);
    dst[idst + n_offs / 2 + n_dims / 2] = ggml_sycl_cast<D>(x0 * sin_theta + x1 * cos_theta);
}

template <bool forward, bool has_ff, typename T>
static void rope_vision(const T *x, T *dst, const int ne00, const int ne01,
                        const int ne02, const int s01, const int s02,
                        const int s03, const int s1, const int s2, const int s3,
                        const int n_dims, const int32_t *pos,
                        const float freq_scale, const float ext_factor,
                        const float attn_factor, const rope_corr_dims corr_dims,
                        const float theta_scale, const float *freq_factors,
                        const mrope_sections sections) {
    auto item_ct1 = sycl::ext::oneapi::this_work_item::get_nd_item<3>();
    const int i0 = 2 * (item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                        item_ct1.get_local_id(1));

    if (i0 >= ne00) {
        return;
    }

    const int row_dst = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                        item_ct1.get_local_id(2);

    const uint32_t i3 = row_dst / (ne01 * ne02);
    const uint32_t i2 = (row_dst - i3 * ne01 * ne02) / ne01;
    const uint32_t i1 = row_dst - i3 * ne01 * ne02 - i2 * ne01;

    int idst = i0 / 2 + i1 * s1 + i2 * s2 + i3 * s3;
    const int ix = i0 / 2 + i1 * s01 + i2 * s02 + i3 * s03;

    const int sect_dims = sections.v[0] + sections.v[1];
    const int sec_w = sections.v[1] + sections.v[0];
    const int sector = (i0 / 2) % sect_dims;

    float theta_base = 0.0;
    if (sector < sections.v[0]) {
        const int p = sector;
        theta_base = pos[i2] * dpct::pow(theta_scale, p);
    } else if (sector >= sections.v[0] && sector < sec_w) {
        const int p = sector - sections.v[0];
        theta_base = pos[i2 + ne02] * dpct::pow(theta_scale, p);
    }

    const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;

    float cos_theta;
    float sin_theta;

    rope_yarn<forward>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                       ext_factor, attn_factor, cos_theta, sin_theta);

    const float x0 = x[ix + 0];
    const float x1 = x[ix + n_dims];

    dst[idst + 0] = x0 * cos_theta - x1 * sin_theta;
    dst[idst + n_dims] = x0 * sin_theta + x1 * cos_theta;
}

template <bool forward, typename T, typename D>
static void
rope_norm_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int64_t set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_norm<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T, typename D>
static void
rope_neox_sycl(const T *x, D *dst, const int ne00, const int ne01,
               const int ne02, const int s01, const int s02, const int s03,
               const int s1, const int s2, const int s3, const int n_dims,
               const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
               const float freq_base, const float ext_factor,
               const float attn_factor, const rope_corr_dims corr_dims,
               const float *freq_factors, const int64_t *row_indices,
               const int64_t set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, false>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_neox<forward, true>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T, typename D>
static void
rope_multi_sycl(const T *x, D *dst, const int ne00, const int ne01,
                const int ne02, const int s01, const int s02, const int s03,
                const int s1, const int s2, const int s3, const int n_dims,
                const int n_offs, const int nr, const int32_t *pos, const float freq_scale,
                const float freq_base, const float ext_factor,
                const float attn_factor, const rope_corr_dims corr_dims,
                const float *freq_factors, const mrope_sections sections,
                const bool is_imrope, const int64_t *row_indices,
                const int64_t set_rows_stride, dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, false, T, D>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_multi<forward, true, T, D>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    n_offs, pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections, is_imrope, row_indices, set_rows_stride);
            });
    }
}

template <bool forward, typename T>
static void
rope_vision_sycl(const T *x, T *dst, const int ne00, const int ne01,
                 const int ne02, const int s01, const int s02, const int s03,
                 const int s1, const int s2, const int s3, const int n_dims,
                 const int nr, const int32_t *pos, const float freq_scale,
                 const float freq_base, const float ext_factor,
                 const float attn_factor, const rope_corr_dims corr_dims,
                 const float *freq_factors, const mrope_sections sections,
                 dpct::queue_ptr stream) {
    GGML_ASSERT(ne00 % 2 == 0);
    const dpct::dim3 block_dims(1, SYCL_ROPE_BLOCK_SIZE, 1);
    const int n_blocks_x =
        (ne00 + 2 * SYCL_ROPE_BLOCK_SIZE - 1) / (2 * SYCL_ROPE_BLOCK_SIZE);
    const dpct::dim3 block_nums(nr, n_blocks_x, 1);

    const float theta_scale = powf(freq_base, -2.0f / n_dims);

    if (freq_factors == nullptr) {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, false, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections);
            });
    } else {
        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                GGML_UNUSED(item_ct1);
                rope_vision<forward, true, T>(
                    x, dst, ne00, ne01, ne02, s01, s02, s03, s1, s2, s3, n_dims,
                    pos, freq_scale, ext_factor, attn_factor, corr_dims,
                    theta_scale, freq_factors, sections);
            });
    }
}

template <bool forward>
void ggml_sycl_op_rope_impl(ggml_backend_sycl_context &ctx, ggml_tensor *dst,
                            const ggml_tensor *set_rows = nullptr) {
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    const ggml_tensor *src2 = dst->src[2];

    const float *src0_d = (const float *)src0->data;
    const float *src1_d = (const float *)src1->data;

    void *dst_d = dst->data;
    const int64_t *row_indices = nullptr;
    ggml_type dst_type = dst->type;
    int64_t set_rows_stride = 0;

    if (set_rows != nullptr) {
        GGML_ASSERT(forward);
        dst_d = set_rows->data;
        row_indices = (const int64_t *)set_rows->src[1]->data;
        dst_type = set_rows->type;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }
    dpct::queue_ptr stream = ctx.stream();

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type ||
                (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16));

    const int64_t ne00 = src0->ne[0]; // head dims
    const int64_t ne01 = src0->ne[1]; // num heads
    const int64_t ne02 = src0->ne[2]; // num heads
    const int64_t nr = ggml_nrows(src0);

    const size_t s01 = src0->nb[1] / ggml_type_size(src0->type);
    const size_t s02 = src0->nb[2] / ggml_type_size(src0->type);
    const size_t s03 = src0->nb[3] / ggml_type_size(src0->type);

    const size_t s1 = dst->nb[1] / ggml_type_size(dst->type);
    const size_t s2 = dst->nb[2] / ggml_type_size(dst->type);
    const size_t s3 = dst->nb[3] / ggml_type_size(dst->type);

    const int n_dims = ((int32_t *)dst->op_params)[1];
    const int mode = ((int32_t *)dst->op_params)[2];
    const int n_ctx_orig = ((int32_t *)dst->op_params)[4];
    const int n_offs = ((int32_t *)dst->op_params)[15];
    mrope_sections sections;

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base, (int32_t *)dst->op_params + 5, sizeof(float));
    memcpy(&freq_scale, (int32_t *)dst->op_params + 6, sizeof(float));
    memcpy(&ext_factor, (int32_t *)dst->op_params + 7, sizeof(float));
    memcpy(&attn_factor, (int32_t *)dst->op_params + 8, sizeof(float));
    memcpy(&beta_fast, (int32_t *)dst->op_params + 9, sizeof(float));
    memcpy(&beta_slow, (int32_t *)dst->op_params + 10, sizeof(float));
    memcpy(&sections.v, (int32_t *)dst->op_params + 11, sizeof(int) * 4);

    const bool is_neox = mode & GGML_ROPE_TYPE_NEOX;
    const bool is_mrope = mode & GGML_ROPE_TYPE_MROPE;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
    const bool is_vision = mode == GGML_ROPE_TYPE_VISION;

    if (is_mrope) {
        GGML_ASSERT(sections.v[0] > 0 || sections.v[1] > 0 ||
                    sections.v[2] > 0);
    }

    if (is_vision) {
        GGML_ASSERT(n_dims == ne00 / 2);
        GGML_ASSERT(n_offs == 0); // offset not supported for vision, as the rotated pairs span the whole row
    }

    const int32_t *pos = (const int32_t *)src1_d;

    const float *freq_factors = nullptr;
    if (src2 != nullptr) {
        freq_factors = (const float *)src2->data;
    }

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast,
                             beta_slow, ggml_rope_get_truncate(dst), corr_dims.v);

    // compute
    if (is_neox) {
        GGML_SYCL_DEBUG("%s: neox path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_neox_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_neox_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_mrope && !is_vision) {
        GGML_SYCL_DEBUG("%s: mrope path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_multi_sycl<forward, float, float>((const float *)src0_d, (float *)dst_d,
                                     ne00, ne01, ne02, s01, s02, s03, s1, s2,
                                     s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims,
                                     freq_factors, sections, is_imrope, row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_multi_sycl<forward, float, sycl::half>((const float *)src0_d, (sycl::half *)dst_d,
                                     ne00, ne01, ne02, s01, s02, s03, s1, s2,
                                     s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                                     ext_factor, attn_factor, corr_dims,
                                     freq_factors, sections, is_imrope, row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_multi_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, is_imrope, row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else if (is_vision) {
        GGML_SYCL_DEBUG("%s: vision path\n", __func__);
        if (src0->type == GGML_TYPE_F32) {
            rope_vision_sycl<forward>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, sections,
                stream);
        } else if (src0->type == GGML_TYPE_F16) {
            rope_vision_sycl<forward>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    } else {
        GGML_SYCL_DEBUG("%s: norm path\n", __func__);
        if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F32) {
            rope_norm_sycl<forward, float, float>(
                (const float *)src0_d, (float *)dst_d, ne00, ne01, ne02, s01,
                s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale, freq_base,
                ext_factor, attn_factor, corr_dims, freq_factors, row_indices,
                set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F32 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, float, sycl::half>(
                (const float *)src0_d, (sycl::half *)dst_d, ne00, ne01, ne02,
                s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else if (src0->type == GGML_TYPE_F16 && dst_type == GGML_TYPE_F16) {
            rope_norm_sycl<forward, sycl::half, sycl::half>(
                (const sycl::half *)src0_d, (sycl::half *)dst_d, ne00, ne01,
                ne02, s01, s02, s03, s1, s2, s3, n_dims, n_offs, nr, pos, freq_scale,
                freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                row_indices, set_rows_stride, stream);
        } else {
            GGML_ABORT("Fatal error: Tensor type unsupported!");
        }
    }
}

void ggml_sycl_rope(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);

    ggml_sycl_op_rope_impl<true>(ctx, dst);
}

void ggml_sycl_rope_back(ggml_backend_sycl_context &ctx, ggml_tensor *dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    ggml_sycl_op_rope_impl<false>(ctx, dst);
}

void ggml_sycl_rope_fused(ggml_backend_sycl_context &ctx, ggml_tensor *rope,
                          ggml_tensor *set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, rope, /*num_src=*/3);
    ggml_sycl_op_rope_impl<true>(ctx, rope, set_rows);
}

static inline int rope_mrope_pos_idx(int i0, int channel, int nchannels,
                                     const mrope_sections & sections, bool is_imrope) {
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w     = sections.v[1] + sections.v[0];
    const int sector    = (i0 / 2) % sect_dims;
    if (is_imrope) {
        if (sector % 3 == 1 && sector < 3 * sections.v[1]) return channel + nchannels * 1;
        if (sector % 3 == 2 && sector < 3 * sections.v[2]) return channel + nchannels * 2;
        if (sector % 3 == 0 && sector < 3 * sections.v[0]) return channel;
        return channel + nchannels * 3;
    } else {
        if (sector < sections.v[0]) return channel;
        if (sector < sec_w) return channel + nchannels * 1;
        if (sector < sec_w + sections.v[2]) return channel + nchannels * 2;
        return channel + nchannels * 3;
    }
}

template <int block_size, bool has_ff, typename D>
static void rms_norm_mul_rope_f32_sycl(
        const float * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps,
        const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const int mul_ncols, const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int64_t set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % 2 == 0);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    const sycl::range<3> global_range((size_t) nsamples, (size_t) nchannels, (size_t) nrows * block_size);
    const sycl::range<3> local_range(1, 1, block_size);

    stream->parallel_for(
        sycl::nd_range<3>(global_range, local_range),
        [=](sycl::nd_item<3> item) {
            const int sample  = (int) item.get_group(0);
            const int channel = (int) item.get_group(1);
            const int row     = (int) item.get_group(2);
            const int tid     = (int) item.get_local_id(2);

            const float * xc = x + (int64_t) sample * s03 + (int64_t) channel * s02 + (int64_t) row * s01;
            const int mul_row     = (mul_nrows == 1)     ? 0 : (row % mul_nrows);
            const int mul_channel = (mul_nchannels == 1) ? 0 : (channel % mul_nchannels);
            const int mul_sample  = (mul_nsamples == 1)  ? 0 : (sample % mul_nsamples);
            const float * mulc = mul + (int64_t) mul_sample * mul_s03 +
                                       (int64_t) mul_channel * mul_s02 +
                                       (int64_t) mul_row * mul_s01;

            float tmp = 0.0f;
            for (int col = tid; col < ncols; col += block_size) {
                const float xi = xc[col];
                tmp += xi * xi;
            }
            tmp = sycl::reduce_over_group(item.get_group(), tmp, sycl::plus<float>());
            const float scale = sycl::rsqrt(tmp / (float) ncols + eps);

            int64_t idst = (int64_t) sample * s3 + (int64_t) channel * s2 + (int64_t) row * s1;
            if (set_rows_stride != 0) {
                idst = (int64_t) row * s1 + row_indices[channel] * set_rows_stride;
            }
            D * dstc = dst + idst;

            const bool split_half = is_neox || is_mrope;
            for (int i0 = 2 * tid; i0 < ncols; i0 += 2 * block_size) {
                const int ix0 = (split_half && i0 < n_dims) ? (i0 / 2)              : (i0 + 0);
                const int ix1 = (split_half && i0 < n_dims) ? (i0 / 2 + n_dims / 2) : (i0 + 1);
                const int m0  = (mul_ncols == ncols) ? ix0 : (ix0 % mul_ncols);
                const int m1  = (mul_ncols == ncols) ? ix1 : (ix1 % mul_ncols);
                const float x0 = scale * xc[ix0] * mulc[m0];
                const float x1 = scale * xc[ix1] * mulc[m1];

                if (i0 >= n_dims) {
                    dstc[ix0] = ggml_sycl_cast<D>(x0);
                    dstc[ix1] = ggml_sycl_cast<D>(x1);
                    continue;
                }

                const int pos_idx = is_mrope ? rope_mrope_pos_idx(i0, channel, nchannels, sections, is_imrope) : channel;
                const float theta_base  = pos[pos_idx] * dpct::pow(theta_scale, i0 / 2.0f);
                const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;

                float cos_theta;
                float sin_theta;
                rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                                ext_factor, attn_factor, cos_theta, sin_theta);

                dstc[ix0] = ggml_sycl_cast<D>(x0 * cos_theta - x1 * sin_theta);
                dstc[ix1] = ggml_sycl_cast<D>(x0 * sin_theta + x1 * cos_theta);
            }
        });
}

template <typename D>
static void rms_norm_mul_rope_dispatch(
        const float * x, D * dst,
        const int ncols, const int nrows, const int nchannels, const int nsamples,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const float eps, const float * mul,
        const int64_t mul_s01, const int64_t mul_s02, const int64_t mul_s03,
        const int mul_ncols, const int mul_nrows, const int mul_nchannels, const int mul_nsamples,
        const int n_dims, const int32_t * pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float * freq_factors,
        const mrope_sections sections,
        const int64_t * row_indices, const int64_t set_rows_stride,
        const bool is_neox, const bool is_mrope, const bool is_imrope,
        dpct::queue_ptr stream) {
    auto launch = [&](auto bs_tag) {
        constexpr int BS = decltype(bs_tag)::value;
        if (freq_factors == nullptr) {
            rms_norm_mul_rope_f32_sycl<BS, false, D>(
                x, dst, ncols, nrows, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps,
                mul, mul_s01, mul_s02, mul_s03, mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
        } else {
            rms_norm_mul_rope_f32_sycl<BS, true, D>(
                x, dst, ncols, nrows, nchannels, nsamples, s01, s02, s03, s1, s2, s3, eps,
                mul, mul_s01, mul_s02, mul_s03, mul_ncols, mul_nrows, mul_nchannels, mul_nsamples,
                n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
                sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, stream);
        }
    };
    if (ncols <= 128) {
        launch(std::integral_constant<int, 64>{});
    } else if (ncols <= 256) {
        launch(std::integral_constant<int, 128>{});
    } else if (ncols <= 512) {
        launch(std::integral_constant<int, 256>{});
    } else {
        launch(std::integral_constant<int, 512>{});
    }
}

void ggml_sycl_op_rms_norm_mul_rope_fused(ggml_backend_sycl_context & ctx,
                                          ggml_tensor * rms_norm, ggml_tensor * mul,
                                          ggml_tensor * rope, ggml_tensor * set_rows) {
    scope_op_debug_print scope_dbg_print(__func__, rope, /*num_src=*/3);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const ggml_tensor * x       = rms_norm->src[0];
    const ggml_tensor * mul_src = (mul->src[0] == rms_norm) ? mul->src[1] : mul->src[0];

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));
    GGML_ASSERT(eps >= 0.0f);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && mul_src->type == GGML_TYPE_F32 && rope->type == GGML_TYPE_F32);

    void *          dst_d           = rope->data;
    ggml_type       dst_type        = rope->type;
    const int64_t * row_indices     = nullptr;
    int64_t         set_rows_stride = 0;

    if (set_rows != nullptr) {
        dst_d           = set_rows->data;
        dst_type        = set_rows->type;
        row_indices     = (const int64_t *) set_rows->src[1]->data;
        set_rows_stride = set_rows->nb[1] / ggml_type_size(set_rows->type);
    }

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos          = (const int32_t *) rope->src[1]->data;
    const float *   freq_factors = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);

    constexpr size_t fs = sizeof(float);
    const int64_t s01 = x->nb[1] / fs, s02 = x->nb[2] / fs, s03 = x->nb[3] / fs;
    const int64_t s1  = rope->nb[1] / fs, s2 = rope->nb[2] / fs, s3 = rope->nb[3] / fs;
    const int64_t mul_s01 = mul_src->nb[1] / fs, mul_s02 = mul_src->nb[2] / fs, mul_s03 = mul_src->nb[3] / fs;

    if (dst_type == GGML_TYPE_F32) {
        rms_norm_mul_rope_dispatch<float>(
            (const float *) x->data, (float *) dst_d,
            (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3],
            s01, s02, s03, s1, s2, s3, eps, (const float *) mul_src->data,
            mul_s01, mul_s02, mul_s03, (int) mul_src->ne[0], (int) mul_src->ne[1],
            (int) mul_src->ne[2], (int) mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
            sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, ctx.stream());
    } else if (dst_type == GGML_TYPE_F16) {
        rms_norm_mul_rope_dispatch<sycl::half>(
            (const float *) x->data, (sycl::half *) dst_d,
            (int) x->ne[0], (int) x->ne[1], (int) x->ne[2], (int) x->ne[3],
            s01, s02, s03, s1, s2, s3, eps, (const float *) mul_src->data,
            mul_s01, mul_s02, mul_s03, (int) mul_src->ne[0], (int) mul_src->ne[1],
            (int) mul_src->ne[2], (int) mul_src->ne[3],
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
            sections, row_indices, set_rows_stride, is_neox, is_mrope, is_imrope, ctx.stream());
    } else {
        GGML_ABORT("rms_norm_mul_rope_fused: unsupported dst_type");
    }
}

template <bool has_ff>
static void qsa_kpool_norm_rope_set_rows_sycl(
        const float * __restrict__ rows_p,
        const float * __restrict__ w_p,
        const int32_t * __restrict__ pos_p,
        const float * __restrict__ freq_factors,
        const int64_t * __restrict__ row_indices,
        char * __restrict__ dst_p,
        const int ncols, const int kpool, const int n_new,
        const float pool_scale, const float eps,
        const int n_dims,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const mrope_sections sections,
        const bool is_neox, const bool is_mrope, const bool is_imrope,
        const ggml_type dst_type, const size_t dst_nb1, const bool has_set_rows,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols > 0 && ncols <= 512 && (ncols % 2) == 0);
    const float theta_scale = powf(freq_base, -2.0f / n_dims);
    constexpr int WG = 64;
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> smem(sycl::range<1>((size_t) ncols), cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_new * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item) {
                const int row = (int) item.get_group(0);
                const int tid = (int) item.get_local_id(0);
                const float * rbase = rows_p + (size_t) row * kpool * ncols;

                // 1) Pool mean + sum of squares (exact left-to-right addition order matching slice0 + slice1 + ...)
                float ss = 0.0f;
                for (int col = tid; col < ncols; col += WG) {
                    float acc = rbase[col];
                    for (int k = 1; k < kpool; ++k) {
                        acc += rbase[(size_t) k * ncols + col];
                    }
                    const float m = acc * pool_scale;
                    smem[col] = m;
                    ss += m * m;
                }
                ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>());
                const float rscale = sycl::rsqrt(ss / (float) ncols + eps);
                item.barrier(sycl::access::fence_space::local_space);

                // 2) RMSNorm * w + RoPE (store back to smem so Q8_0 block quant can read 32 contiguous floats)
                const bool split_half = is_neox || is_mrope;
                for (int i0 = 2 * tid; i0 < ncols; i0 += 2 * WG) {
                    const int ix0 = (split_half && i0 < n_dims) ? (i0 / 2)              : (i0 + 0);
                    const int ix1 = (split_half && i0 < n_dims) ? (i0 / 2 + n_dims / 2) : (i0 + 1);
                    const float x0 = rscale * smem[ix0] * w_p[ix0];
                    const float x1 = rscale * smem[ix1] * w_p[ix1];
                    float y0 = x0;
                    float y1 = x1;
                    if (i0 < n_dims) {
                        const int pos_idx = is_mrope ? rope_mrope_pos_idx(i0, row, n_new, sections, is_imrope) : row;
                        const float theta_base  = pos_p[pos_idx] * dpct::pow(theta_scale, i0 / 2.0f);
                        const float freq_factor = has_ff ? freq_factors[i0 / 2] : 1.0f;
                        float cos_theta, sin_theta;
                        rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                                        ext_factor, attn_factor, cos_theta, sin_theta);
                        y0 = x0 * cos_theta - x1 * sin_theta;
                        y1 = x0 * sin_theta + x1 * cos_theta;
                    }
                    // Safe to write back to smem[ix0], smem[ix1] since each thread owns a disjoint pair (ix0, ix1)
                    smem[ix0] = y0;
                    smem[ix1] = y1;
                }
                item.barrier(sycl::access::fence_space::local_space);

                // 3) Store to dst (F32 / F16 / Q8_0, optional SET_ROWS scatter)
                const int64_t dst_row = has_set_rows ? row_indices[row] : (int64_t) row;
                char * out_row = dst_p + (size_t) dst_row * dst_nb1;
                if (dst_type == GGML_TYPE_Q8_0) {
                    const int nblk = ncols / QK8_0;
                    for (int blk = tid; blk < nblk; blk += WG) {
                        float blk_in[QK8_0];
#pragma unroll
                        for (int j = 0; j < QK8_0; ++j) {
                            blk_in[j] = smem[blk * QK8_0 + j];
                        }
                        cpy_blck_f32_q8_0((const char *) blk_in, out_row + (size_t) blk * sizeof(block_q8_0));
                    }
                } else if (dst_type == GGML_TYPE_F16) {
                    sycl::half * hrow = (sycl::half *) out_row;
                    for (int col = tid; col < ncols; col += WG) {
                        hrow[col] = sycl::vec<float, 1>(smem[col]).convert<sycl::half, sycl::rounding_mode::automatic>()[0];
                    }
                } else {
                    float * frow = (float *) out_row;
                    for (int col = tid; col < ncols; col += WG) {
                        frow[col] = smem[col];
                    }
                }
            });
    });
}

void ggml_sycl_op_qsa_kpool_fuse(ggml_backend_sycl_context & ctx,
                                 const ggml_tensor * rows_src, int kpool, float scale,
                                 const ggml_tensor * rms_norm, const ggml_tensor * mul_w,
                                 ggml_tensor * rope, ggml_tensor * set_rows) {
    ggml_tensor * final_dst = set_rows ? set_rows : rope;
    scope_op_debug_print scope_dbg_print(__func__, final_dst, /*num_src=*/3,
                                         set_rows ? " : fused qsa_kpool_norm_rope_set_rows" : " : fused qsa_kpool_norm_rope");
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const int ncols = (int) rope->ne[0];
    const int n_new = (int) rope->ne[2];
    GGML_ASSERT(ggml_nelements(rows_src) == (int64_t) ncols * kpool * n_new);
    if (n_new <= 0 || ncols <= 0) {
        return;
    }

    float eps = 0.0f;
    memcpy(&eps, rms_norm->op_params, sizeof(float));

    const int n_dims     = ((const int32_t *) rope->op_params)[1];
    const int mode       = ((const int32_t *) rope->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope->op_params)[4];
    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope->op_params + 11, sizeof(int) * 4);

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                             ggml_rope_get_truncate(rope), corr_dims.v);

    const bool is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
    const bool is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
    const bool is_imrope = mode == GGML_ROPE_TYPE_IMROPE;

    const int32_t * pos          = (const int32_t *) rope->src[1]->data;
    const float *   freq_factors = rope->src[2] ? (const float *) rope->src[2]->data : nullptr;
    const int64_t * row_indices  = set_rows ? (const int64_t *) set_rows->src[1]->data : nullptr;
    const size_t    dst_nb1      = set_rows ? set_rows->nb[1] : rope->nb[2];

    if (freq_factors != nullptr) {
        qsa_kpool_norm_rope_set_rows_sycl<true>(
            (const float *) rows_src->data, (const float *) mul_w->data, pos, freq_factors,
            row_indices, (char *) final_dst->data, ncols, kpool, n_new, scale, eps, n_dims,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, sections,
            is_neox, is_mrope, is_imrope, final_dst->type, dst_nb1, set_rows != nullptr, ctx.stream());
    } else {
        qsa_kpool_norm_rope_set_rows_sycl<false>(
            (const float *) rows_src->data, (const float *) mul_w->data, pos, nullptr,
            row_indices, (char *) final_dst->data, ncols, kpool, n_new, scale, eps, n_dims,
            freq_scale, freq_base, ext_factor, attn_factor, corr_dims, sections,
            is_neox, is_mrope, is_imrope, final_dst->type, dst_nb1, set_rows != nullptr, ctx.stream());
    }
}

// Unified 1-launch QKV-prep kernel:
//   - Q heads [0, n_head_q): RMS_NORM(q_x) * q_w (+ optional RoPE) -> F32 q_dst
//   - K heads [0, n_head_k): RMS_NORM(k_x) * k_w (+ optional RoPE) -> F16/F32/Q8_0 k_cache[k_idxs[tok]]
//   - V heads [0, n_head_v): v_x -> F16/F32/Q8_0 v_cache[v_idxs[tok]]
template <int BS, bool HAS_ROPE, bool HAS_FF, int KV_TYPE>
static void qkv_prep_f32_sycl(
        const float * __restrict__ q_x, const float * __restrict__ q_w, float * __restrict__ q_dst,
        const int64_t qs01, const int64_t qs02, const int64_t qd1, const int64_t qd2,
        const float q_eps, const int q_mul_ncols,
        const float * __restrict__ k_x, const float * __restrict__ k_w, void * __restrict__ k_dst,
        const int64_t ks01, const int64_t ks02, const int64_t * __restrict__ k_idxs, const size_t k_nb1,
        const float k_eps, const int k_mul_ncols,
        const float * __restrict__ v_x, void * __restrict__ v_dst,
        const int64_t vs02, const int64_t * __restrict__ v_idxs, const size_t v_nb1,
        const int head_dim, const int n_head_q, const int n_head_k, const int n_head_v, const int n_tokens,
        const int n_dims, const int32_t * __restrict__ pos,
        const float freq_scale, const float freq_base, const float ext_factor, const float attn_factor,
        const rope_corr_dims corr_dims, const float * __restrict__ freq_factors,
        const mrope_sections sections, const bool is_neox, const bool is_mrope, const bool is_imrope,
        dpct::queue_ptr stream) {
    const int total_heads = n_head_q + n_head_k + n_head_v;
    const float theta_scale = HAS_ROPE ? powf(freq_base, -2.0f / n_dims) : 1.0f;
    const sycl::range<3> block_dims(1, 1, BS);
    const sycl::range<3> grid_dims((size_t) n_tokens, (size_t) total_heads, 1);

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> s_q8(sycl::range<1>(KV_TYPE == 2 ? 256 : 1), cgh);
        cgh.parallel_for(
            sycl::nd_range<3>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                const int tok = (int) item.get_group(0);
                const int hid = (int) item.get_group(1);
                const int tid = (int) item.get_local_id(2);

                auto write_kv_q8_from_slm = [&](void * dst_base, const int64_t row_idx, const size_t nb1, const int h_local) {
                    item.barrier(sycl::access::fence_space::local_space);
                    const auto sg = item.get_sub_group();
                    const int n_blk = head_dim / QK8_0;
                    const int blk = tid / WARP_SIZE;
                    const int lane = tid % WARP_SIZE;
                    if (blk < n_blk) {
                        const int base = blk * QK8_0;
                        float amax = 0.0f;
                        for (int j = lane; j < QK8_0; j += WARP_SIZE) {
                            amax = sycl::fmax(amax, sycl::fabs(s_q8[base + j]));
                        }
                        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                        const float d  = amax / 127.0f;
                        const float id = (amax != 0.0f) ? (127.0f / amax) : 0.0f;
                        block_q8_0 * dst_blk = (block_q8_0 *) ((char *) dst_base + (size_t) row_idx * nb1) + h_local * n_blk + blk;
                        for (int j = lane; j < QK8_0; j += WARP_SIZE) {
                            dst_blk->qs[j] = (int8_t) sycl::round(s_q8[base + j] * id);
                        }
                        if (lane == 0) {
                            dst_blk->d = sycl::half(d);
                        }
                    }
                };

                if (hid < n_head_q) {
                    const float * xc = q_x + (int64_t) tok * qs02 + (int64_t) hid * qs01;
                    float *       dc = q_dst + (int64_t) tok * qd2 + (int64_t) hid * qd1;
                    float tmp = 0.0f;
                    for (int col = tid; col < head_dim; col += BS) {
                        const float xi = xc[col];
                        tmp += xi * xi;
                    }
                    tmp = sycl::reduce_over_group(item.get_group(), tmp, sycl::plus<float>());
                    const float scale = sycl::rsqrt(tmp / (float) head_dim + q_eps);
                    if constexpr (!HAS_ROPE) {
                        for (int col = tid; col < head_dim; col += BS) {
                            const int m = (q_mul_ncols == head_dim) ? col : (col % q_mul_ncols);
                            dc[col] = scale * xc[col] * q_w[m];
                        }
                    } else {
                        const bool split_half = is_neox || is_mrope;
                        for (int i0 = 2 * tid; i0 < head_dim; i0 += 2 * BS) {
                            const int ix0 = (split_half && i0 < n_dims) ? (i0 / 2)              : (i0 + 0);
                            const int ix1 = (split_half && i0 < n_dims) ? (i0 / 2 + n_dims / 2) : (i0 + 1);
                            const int m0  = (q_mul_ncols == head_dim) ? ix0 : (ix0 % q_mul_ncols);
                            const int m1  = (q_mul_ncols == head_dim) ? ix1 : (ix1 % q_mul_ncols);
                            const float x0 = scale * xc[ix0] * q_w[m0];
                            const float x1 = scale * xc[ix1] * q_w[m1];
                            if (i0 >= n_dims) {
                                dc[ix0] = x0;
                                dc[ix1] = x1;
                                continue;
                            }
                            const int pos_idx = is_mrope ? rope_mrope_pos_idx(i0, tok, n_tokens, sections, is_imrope) : tok;
                            const float theta_base  = pos[pos_idx] * dpct::pow(theta_scale, i0 / 2.0f);
                            const float freq_factor = HAS_FF ? freq_factors[i0 / 2] : 1.0f;
                            float cos_theta, sin_theta;
                            rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                                            ext_factor, attn_factor, cos_theta, sin_theta);
                            dc[ix0] = x0 * cos_theta - x1 * sin_theta;
                            dc[ix1] = x0 * sin_theta + x1 * cos_theta;
                        }
                    }
                    return;
                }

                if (hid < n_head_q + n_head_k) {
                    const int hk = hid - n_head_q;
                    const float * xc = k_x + (int64_t) tok * ks02 + (int64_t) hk * ks01;
                    float tmp = 0.0f;
                    for (int col = tid; col < head_dim; col += BS) {
                        const float xi = xc[col];
                        tmp += xi * xi;
                    }
                    tmp = sycl::reduce_over_group(item.get_group(), tmp, sycl::plus<float>());
                    const float scale = sycl::rsqrt(tmp / (float) head_dim + k_eps);
                    const int64_t row_idx = k_idxs[tok];

                    auto store_k = [&](int idx, float val) {
                        if constexpr (KV_TYPE == 0) {
                            ((float *) ((char *) k_dst + (size_t) row_idx * k_nb1))[hk * head_dim + idx] = val;
                        } else if constexpr (KV_TYPE == 1) {
                            ((sycl::half *) ((char *) k_dst + (size_t) row_idx * k_nb1))[hk * head_dim + idx] = sycl::half(val);
                        } else {
                            s_q8[idx] = val;
                        }
                    };

                    if constexpr (!HAS_ROPE) {
                        for (int col = tid; col < head_dim; col += BS) {
                            const int m = (k_mul_ncols == head_dim) ? col : (col % k_mul_ncols);
                            store_k(col, scale * xc[col] * k_w[m]);
                        }
                    } else {
                        const bool split_half = is_neox || is_mrope;
                        for (int i0 = 2 * tid; i0 < head_dim; i0 += 2 * BS) {
                            const int ix0 = (split_half && i0 < n_dims) ? (i0 / 2)              : (i0 + 0);
                            const int ix1 = (split_half && i0 < n_dims) ? (i0 / 2 + n_dims / 2) : (i0 + 1);
                            const int m0  = (k_mul_ncols == head_dim) ? ix0 : (ix0 % k_mul_ncols);
                            const int m1  = (k_mul_ncols == head_dim) ? ix1 : (ix1 % k_mul_ncols);
                            const float x0 = scale * xc[ix0] * k_w[m0];
                            const float x1 = scale * xc[ix1] * k_w[m1];
                            if (i0 >= n_dims) {
                                store_k(ix0, x0);
                                store_k(ix1, x1);
                                continue;
                            }
                            const int pos_idx = is_mrope ? rope_mrope_pos_idx(i0, tok, n_tokens, sections, is_imrope) : tok;
                            const float theta_base  = pos[pos_idx] * dpct::pow(theta_scale, i0 / 2.0f);
                            const float freq_factor = HAS_FF ? freq_factors[i0 / 2] : 1.0f;
                            float cos_theta, sin_theta;
                            rope_yarn<true>(theta_base / freq_factor, freq_scale, corr_dims, i0,
                                            ext_factor, attn_factor, cos_theta, sin_theta);
                            store_k(ix0, x0 * cos_theta - x1 * sin_theta);
                            store_k(ix1, x0 * sin_theta + x1 * cos_theta);
                        }
                    }
                    if constexpr (KV_TYPE == 2) {
                        write_kv_q8_from_slm(k_dst, row_idx, k_nb1, hk);
                    }
                    return;
                }

                // V branch: copy (+ cast/quantize) into v_cache
                const int hv = hid - n_head_q - n_head_k;
                const float * vc = v_x + (int64_t) tok * vs02 + (int64_t) hv * head_dim;
                const int64_t row_idx = v_idxs[tok];
                if constexpr (KV_TYPE == 0) {
                    float * vd = (float *) ((char *) v_dst + (size_t) row_idx * v_nb1) + hv * head_dim;
                    for (int col = tid; col < head_dim; col += BS) {
                        vd[col] = vc[col];
                    }
                } else if constexpr (KV_TYPE == 1) {
                    sycl::half * vd = (sycl::half *) ((char *) v_dst + (size_t) row_idx * v_nb1) + hv * head_dim;
                    for (int col = tid; col < head_dim; col += BS) {
                        vd[col] = sycl::half(vc[col]);
                    }
                } else {
                    for (int col = tid; col < head_dim; col += BS) {
                        s_q8[col] = vc[col];
                    }
                    write_kv_q8_from_slm(v_dst, row_idx, v_nb1, hv);
                }
            });
    });
}

void ggml_sycl_op_qkv_prep_fused(ggml_backend_sycl_context & ctx,
                                 ggml_tensor * q_rms, ggml_tensor * q_mul, ggml_tensor * q_rope,
                                 ggml_tensor * k_rms, ggml_tensor * k_mul, ggml_tensor * k_rope,
                                 ggml_tensor * k_set, ggml_tensor * v_set) {
    scope_op_debug_print scope_dbg_print(__func__, q_rope ? q_rope : q_mul, /*num_src=*/2);
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const ggml_tensor * q_x   = q_rms->src[0];
    const ggml_tensor * q_w   = (q_mul->src[0] == q_rms) ? q_mul->src[1] : q_mul->src[0];
    ggml_tensor *       q_out = q_rope ? q_rope : q_mul;

    const ggml_tensor * k_x   = k_rms->src[0];
    const ggml_tensor * k_w   = (k_mul->src[0] == k_rms) ? k_mul->src[1] : k_mul->src[0];

    float q_eps = 0.0f, k_eps = 0.0f;
    memcpy(&q_eps, q_rms->op_params, sizeof(float));
    memcpy(&k_eps, k_rms->op_params, sizeof(float));

    const int head_dim = (int) q_x->ne[0];
    const int n_head_q = (int) q_x->ne[1];
    const int n_head_k = (int) k_x->ne[1];
    const int n_tokens = (int) q_x->ne[2];
    const int n_head_v = v_set ? (int) (v_set->src[0]->ne[0] / head_dim) : 0;

    constexpr size_t fs = sizeof(float);
    const int64_t qs01 = q_x->nb[1] / fs, qs02 = q_x->nb[2] / fs;
    const int64_t qd1  = q_out->nb[1] / fs, qd2 = q_out->nb[2] / fs;
    const int64_t ks01 = k_x->nb[1] / fs, ks02 = k_x->nb[2] / fs;
    const int64_t vs02 = v_set ? (v_set->src[0]->nb[1] / fs) : 0;

    const int64_t * k_idxs = (const int64_t *) k_set->src[1]->data;
    const int64_t * v_idxs = v_set ? (const int64_t *) v_set->src[1]->data : nullptr;
    const float *   v_x    = v_set ? (const float *) v_set->src[0]->data : nullptr;
    void *          v_dst  = v_set ? v_set->data : nullptr;
    const size_t    v_nb1  = v_set ? v_set->nb[1] : 0;

    int n_dims = 0, mode = 0, n_ctx_orig = 0;
    float freq_base = 10000.0f, freq_scale = 1.0f, ext_factor = 0.0f, attn_factor = 1.0f, beta_fast = 0.0f, beta_slow = 0.0f;
    mrope_sections sections = {};
    rope_corr_dims corr_dims = {};
    const int32_t * pos = nullptr;
    const float * freq_factors = nullptr;
    bool is_neox = false, is_mrope = false, is_imrope = false;

    if (q_rope != nullptr) {
        n_dims     = ((const int32_t *) q_rope->op_params)[1];
        mode       = ((const int32_t *) q_rope->op_params)[2];
        n_ctx_orig = ((const int32_t *) q_rope->op_params)[4];
        memcpy(&freq_base,   (const int32_t *) q_rope->op_params +  5, sizeof(float));
        memcpy(&freq_scale,  (const int32_t *) q_rope->op_params +  6, sizeof(float));
        memcpy(&ext_factor,  (const int32_t *) q_rope->op_params +  7, sizeof(float));
        memcpy(&attn_factor, (const int32_t *) q_rope->op_params +  8, sizeof(float));
        memcpy(&beta_fast,   (const int32_t *) q_rope->op_params +  9, sizeof(float));
        memcpy(&beta_slow,   (const int32_t *) q_rope->op_params + 10, sizeof(float));
        memcpy(&sections.v,  (const int32_t *) q_rope->op_params + 11, sizeof(int) * 4);
        is_neox   = (mode & GGML_ROPE_TYPE_NEOX) != 0;
        is_mrope  = (mode & GGML_ROPE_TYPE_MROPE) != 0;
        is_imrope = mode == GGML_ROPE_TYPE_IMROPE;
        pos          = (const int32_t *) q_rope->src[1]->data;
        freq_factors = q_rope->src[2] ? (const float *) q_rope->src[2]->data : nullptr;
        ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow,
                                 ggml_rope_get_truncate(q_rope), corr_dims.v);
    }

    auto dispatch = [&](auto bs_tag, auto rope_tag, auto ff_tag, auto kv_tag) {
        qkv_prep_f32_sycl<decltype(bs_tag)::value, decltype(rope_tag)::value, decltype(ff_tag)::value, decltype(kv_tag)::value>(
            (const float *) q_x->data, (const float *) q_w->data, (float *) q_out->data,
            qs01, qs02, qd1, qd2, q_eps, (int) q_w->ne[0],
            (const float *) k_x->data, (const float *) k_w->data, k_set->data,
            ks01, ks02, k_idxs, k_set->nb[1], k_eps, (int) k_w->ne[0],
            v_x, v_dst, vs02, v_idxs, v_nb1,
            head_dim, n_head_q, n_head_k, n_head_v, n_tokens,
            n_dims, pos, freq_scale, freq_base, ext_factor, attn_factor, corr_dims, freq_factors,
            sections, is_neox, is_mrope, is_imrope, ctx.stream());
    };

    auto dispatch_kv = [&](auto bs_tag, auto rope_tag, auto ff_tag) {
        if (k_set->type == GGML_TYPE_F16) {
            dispatch(bs_tag, rope_tag, ff_tag, std::integral_constant<int, 1>{});
        } else if (k_set->type == GGML_TYPE_F32) {
            dispatch(bs_tag, rope_tag, ff_tag, std::integral_constant<int, 0>{});
        } else if (k_set->type == GGML_TYPE_Q8_0) {
            dispatch(bs_tag, rope_tag, ff_tag, std::integral_constant<int, 2>{});
        } else {
            GGML_ABORT("qkv_prep_fused: unsupported kv type");
        }
    };

    auto dispatch_bs = [&](auto rope_tag, auto ff_tag) {
        if (head_dim <= 128) {
            dispatch_kv(std::integral_constant<int, 64>{}, rope_tag, ff_tag);
        } else {
            dispatch_kv(std::integral_constant<int, 128>{}, rope_tag, ff_tag);
        }
    };

    if (q_rope == nullptr) {
        dispatch_bs(std::false_type{}, std::false_type{});
    } else if (freq_factors == nullptr) {
        dispatch_bs(std::true_type{}, std::false_type{});
    } else {
        dispatch_bs(std::true_type{}, std::true_type{});
    }
}
