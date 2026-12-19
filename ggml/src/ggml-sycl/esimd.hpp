#ifndef GGML_SYCL_ESIMD_HPP
#define GGML_SYCL_ESIMD_HPP

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include "common.hpp"
#include "xmx-compat.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#ifdef GGML_SYCL_HAS_BF16
#include <sycl/ext/oneapi/bfloat16.hpp>
#endif
#endif

namespace ggml_sycl_esimd {

constexpr int GGML_SYCL_DMMV_ESIMD_WG_SIZE = 4;

//
// Shared ESIMD building blocks for the reordered K-quant dequantize-matvec
// kernels.
//
// The reordered K-quant ESIMD matvec kernels share one skeleton: per super-block,
// load a 256-float activation slice, load one weight block, dequantize it into 8
// chunks of 32 and MAC each chunk against the matching activation slice, then
// reduce and run a lane-0 epilogue.
//
// Each K-quant kernel emits exactly 8 chunks of 32 mapping to activation slices
// 0..7, so the per-block work is captured by esimd_reorder_q_traits<T>::mac_pair,
// which dequantizes two weight blocks and MACs both against a shared activation
// vector with the two FMA chains interleaved (co-scheduled to hide FMA latency).
// The "pair" is the (row0,row1) row pair owned by one work-group, so the
// layout+dequant is written once per quant type here.
//

template <ggml_type T> struct esimd_reorder_q_traits;

// build a 32-lane vector whose low 16 lanes are `lo` and high 16 are `hi`
// (a super-chunk splits into two 16-wide halves with distinct scale/min codes).
static ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 32> splat_lo_hi(float lo, float hi) {
    using namespace sycl::ext::intel::esimd;
    simd<float, 32> v;
    v.select<16, 1>(0)  = lo;
    v.select<16, 1>(16) = hi;
    return v;
}

// unpack one block of Q4_K/Q5_K scale/min codes (get_scale_min_k4 layout) into 8
// float scales (dall * sc) and 8 float mins (-dmin * m); the min carries the
// negation so the dequant epilogue adds.
static ESIMD_INLINE void unpack_scale_min_k4(
        sycl::ext::intel::esimd::simd<uint8_t, 12> scales, float dall, float dmin,
        sycl::ext::intel::esimd::simd<float, 8> & scale_f,
        sycl::ext::intel::esimd::simd<float, 8> & min_f) {
    using namespace sycl::ext::intel::esimd;
    simd<uint8_t, 8> sc = 0;
    simd<uint8_t, 8> m  = 0;
    simd<uint8_t, 4> scale_lo = scales.select<4, 1>(0);
    simd<uint8_t, 4> min_lo   = scales.select<4, 1>(4);
    simd<uint8_t, 4> hi_bits  = scales.select<4, 1>(8);
    sc.select<4, 1>(0) = scale_lo & simd<uint8_t, 4>(0x3F);
    sc.select<4, 1>(4) = (hi_bits & simd<uint8_t, 4>(0x0F)) |
                         ((scale_lo >> simd<uint8_t, 4>(6)) << simd<uint8_t, 4>(4));
    m.select<4, 1>(0)  = min_lo & simd<uint8_t, 4>(0x3F);
    m.select<4, 1>(4)  = (hi_bits >> simd<uint8_t, 4>(4)) |
                         ((min_lo >> simd<uint8_t, 4>(6)) << simd<uint8_t, 4>(4));
    scale_f = convert<float>(sc) * dall;
    min_f   = convert<float>(m) * (-dmin);
}

// ---------------------------------------------------------------------------
// Q2_K, SOA reorder layout produced by reorder_qw_q2_k:
//   [qs: nb*(QK_K/4)] [scales: nb*(QK_K/16)] [dm: nb*sizeof(half2)]
// with nb = nrows*num_blocks_per_row.
//
// 2 bits per weight. The 8 output chunks of 32 (matching dequantize_row_q2_K)
// map to super-chunk s (0..7): byte base 32*(s/4) into the 64-byte qs array,
// bit shift 2*(s%4); the low 16 lanes use scales[2s], the high 16 use
// scales[2s+1], with dl = d*(sc & 0xF), ml = dmin*(sc >> 4), deq = dl*q - ml.
// ---------------------------------------------------------------------------
template <> struct esimd_reorder_q_traits<GGML_TYPE_Q2_K> {
    struct ptrs {
        const uint8_t *    qs;
        const uint8_t *    scales;
        const sycl::half * dm;
    };

    static ESIMD_INLINE ptrs make_ptrs(const void * vx, size_t nb) {
        const uint8_t * qs     = (const uint8_t *) vx;
        const uint8_t * scales = qs + nb * (QK_K / 4);
        const sycl::half * dm  = (const sycl::half *) (scales + nb * (QK_K / 16));
        return { qs, scales, dm };
    }

    static ESIMD_INLINE void mac_pair(
            const ptrs & pa, size_t bia,
            const ptrs & pb, size_t bib, bool has_b,
            sycl::ext::intel::esimd::simd<float, 256> & y_vec,
            sycl::ext::intel::esimd::simd<float, 32> & acc_a,
            sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
        using namespace sycl::ext::intel::esimd;

        simd<uint8_t, 64> qs_a     = block_load<uint8_t, 64>(pa.qs + bia * (QK_K / 4));
        simd<uint8_t, 64> qs_b     = 0;
        simd<uint8_t, 16> scales_a = block_load<uint8_t, 16>(pa.scales + bia * (QK_K / 16));
        simd<uint8_t, 16> scales_b = 0;

        const float dall_a = (float) pa.dm[bia * 2 + 0];
        const float dmin_a = (float) pa.dm[bia * 2 + 1];
        float dall_b = 0.0f;
        float dmin_b = 0.0f;
        if (has_b) {
            qs_b     = block_load<uint8_t, 64>(pb.qs + bib * (QK_K / 4));
            scales_b = block_load<uint8_t, 16>(pb.scales + bib * (QK_K / 16));
            dall_b = (float) pb.dm[bib * 2 + 0];
            dmin_b = (float) pb.dm[bib * 2 + 1];
        }

        // per-chunk scale (d * (sc & 0xF)) and min (-dmin * (sc >> 4)), all 16 codes;
        // min carries the negation so the dequant epilogue adds (matches Q4_K/Q5_K)
        simd<float, 16> scale_f_a = convert<float>(scales_a & simd<uint8_t, 16>(0x0F)) * dall_a;
        simd<float, 16> min_f_a   = convert<float>(scales_a >> simd<uint8_t, 16>(4))  * (-dmin_a);
        simd<float, 16> scale_f_b = convert<float>(scales_b & simd<uint8_t, 16>(0x0F)) * dall_b;
        simd<float, 16> min_f_b   = convert<float>(scales_b >> simd<uint8_t, 16>(4))  * (-dmin_b);

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int     byte_base = 32 * (s / 4);
            const uint8_t shift     = (uint8_t) (2 * (s % 4));
            simd<float, 32> y_s = y_vec.select<32, 1>(s * 32);

            simd<uint8_t, 32> qa = (qs_a.select<32, 1>(byte_base) >> shift) & simd<uint8_t, 32>(3);
            simd<uint8_t, 32> qb = (qs_b.select<32, 1>(byte_base) >> shift) & simd<uint8_t, 32>(3);

            const float scale_a_lo = scale_f_a[2 * s + 0];
            const float scale_a_hi = scale_f_a[2 * s + 1];
            const float min_a_lo   = min_f_a[2 * s + 0];
            const float min_a_hi   = min_f_a[2 * s + 1];
            const float scale_b_lo = scale_f_b[2 * s + 0];
            const float scale_b_hi = scale_f_b[2 * s + 1];
            const float min_b_lo   = min_f_b[2 * s + 0];
            const float min_b_hi   = min_f_b[2 * s + 1];

            simd<float, 32> scale_vec_a = splat_lo_hi(scale_a_lo, scale_a_hi);
            simd<float, 32> min_vec_a   = splat_lo_hi(min_a_lo, min_a_hi);
            simd<float, 32> scale_vec_b = splat_lo_hi(scale_b_lo, scale_b_hi);
            simd<float, 32> min_vec_b   = splat_lo_hi(min_b_lo, min_b_hi);

            simd<float, 32> deq_a = convert<float>(qa) * scale_vec_a + min_vec_a;
            simd<float, 32> deq_b = convert<float>(qb) * scale_vec_b + min_vec_b;

            acc_a += y_s * deq_a;
            acc_b += y_s * deq_b;
        }
    }
};

// ---------------------------------------------------------------------------
// Q3_K, SOA reorder layout produced by reorder_qw_q3_k:
//   [qs: nb*(QK_K/4)] [hmask: nb*(QK_K/8)] [scales: nb*12] [d: nb*sizeof(half)]
// with nb = nrows*num_blocks_per_row. Single super-block scale d, no dmin.
//
// 3 bits per weight: 2 low bits in qs, 1 high bit in hmask. The 8 output chunks
// of 32 (matching dequantize_row_q3_K) map to super-chunk s (0..7): byte base
// 32*(s/4) into the 64-byte qs array, bit shift 2*(s%4); the low 16 lanes use
// scale code 2s, the high 16 use 2s+1. hmask is a 32-byte array (like Q5_K's
// qh) where chunk s uses bit s of the same 32 bytes, but INVERTED: the value is
// (q & 3) - (hmask_bit_set ? 0 : 4), i.e. (q & 3) + 4*bit - 4.
//
// The 16 6-bit scale codes are packed into 12 bytes (get_scale_min layout for
// Q3_K): low nibbles from bytes 0..7, high 2 bits from bytes 8..11 shifted by
// 0/2/4/6; the dequant scale is d * (code - 32).
// ---------------------------------------------------------------------------
template <> struct esimd_reorder_q_traits<GGML_TYPE_Q3_K> {
    struct ptrs {
        const uint8_t *    qs;
        const uint8_t *    hmask;
        const uint8_t *    scales;
        const sycl::half * d;
    };

    static ESIMD_INLINE ptrs make_ptrs(const void * vx, size_t nb) {
        const uint8_t * qs     = (const uint8_t *) vx;
        const uint8_t * hmask  = qs + nb * (QK_K / 4);
        const uint8_t * scales = hmask + nb * (QK_K / 8);
        const sycl::half * d   = (const sycl::half *) (scales + nb * 12);
        return { qs, hmask, scales, d };
    }

    // unpack the 12 packed bytes into 16 6-bit scale codes (dequantize_row_q3_K
    // aux layout), returned as float scale = d * (code - 32).
    // done with wide (8/16-lane) ops rather than four 4-lane groups.
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 16> unpack_scales(
            sycl::ext::intel::esimd::simd<uint8_t, 12> in, float d) {
        using namespace sycl::ext::intel::esimd;

        // low 6-bit part: codes 0..7 = low nibble of bytes 0..7,
        //                 codes 8..15 = high nibble of bytes 0..7
        simd<uint8_t, 8>  lo8 = in.select<8, 1>(0);
        simd<uint8_t, 16> code;
        code.select<8, 1>(0) = lo8 & simd<uint8_t, 8>(0x0F);
        code.select<8, 1>(8) = lo8 >> simd<uint8_t, 8>(4);

        // high 2-bit part: bytes 8..11 replicated 4x, group g (0..3) shifted 2*g
        simd<uint8_t, 16> hib;
        hib.select<4, 1>(0)  = in.select<4, 1>(8);
        hib.select<4, 1>(4)  = in.select<4, 1>(8);
        hib.select<4, 1>(8)  = in.select<4, 1>(8);
        hib.select<4, 1>(12) = in.select<4, 1>(8);
        simd<uint8_t, 16> hshift;
        hshift.select<4, 1>(0)  = 0;
        hshift.select<4, 1>(4)  = 2;
        hshift.select<4, 1>(8)  = 4;
        hshift.select<4, 1>(12) = 6;
        hib = (hib >> hshift) & simd<uint8_t, 16>(0x03);

        code = code | (hib << simd<uint8_t, 16>(4));
        return (convert<float>(code) - 32.0f) * d;
    }

    static ESIMD_INLINE void mac_pair(
            const ptrs & pa, size_t bia,
            const ptrs & pb, size_t bib, bool has_b,
            sycl::ext::intel::esimd::simd<float, 256> & y_vec,
            sycl::ext::intel::esimd::simd<float, 32> & acc_a,
            sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
        using namespace sycl::ext::intel::esimd;

        simd<uint8_t, 64> qs_a     = block_load<uint8_t, 64>(pa.qs + bia * (QK_K / 4));
        simd<uint8_t, 64> qs_b     = 0;
        simd<uint8_t, 32> hmask_a  = block_load<uint8_t, 32>(pa.hmask + bia * (QK_K / 8));
        simd<uint8_t, 32> hmask_b  = 0;
        simd<uint8_t, 12> scales_a = block_load<uint8_t, 12>(pa.scales + bia * 12);
        simd<uint8_t, 12> scales_b = 0;

        const float d_a = (float) pa.d[bia];
        float d_b = 0.0f;
        if (has_b) {
            qs_b     = block_load<uint8_t, 64>(pb.qs + bib * (QK_K / 4));
            hmask_b  = block_load<uint8_t, 32>(pb.hmask + bib * (QK_K / 8));
            scales_b = block_load<uint8_t, 12>(pb.scales + bib * 12);
            d_b = (float) pb.d[bib];
        }

        simd<float, 16> scale_f_a = unpack_scales(scales_a, d_a);
        simd<float, 16> scale_f_b = unpack_scales(scales_b, d_b);

#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int     byte_base = 32 * (s / 4);
            const uint8_t shift     = (uint8_t) (2 * (s % 4));
            simd<float, 32> y_s = y_vec.select<32, 1>(s * 32);

            // 2 low bits from qs, high bit from hmask (bit s of the same 32 bytes);
            // value = (q & 3) + 4*bit - 4  (inverted hmask: subtract 4 when bit clear).
            // merge in the integer domain: q3 = (q & 3) | (bit << 2) in {0..7},
            // then a single convert + subtract yields q3 - 4 (one convert, not two)
            simd<uint16_t, 32> q3_a = convert<uint16_t>(
                    (qs_a.select<32, 1>(byte_base) >> shift) & simd<uint8_t, 32>(3));
            q3_a |= convert<uint16_t>(
                    ((hmask_a >> simd<uint8_t, 32>((uint8_t) s)) & simd<uint8_t, 32>(1)) << simd<uint8_t, 32>(2));
            simd<uint16_t, 32> q3_b = convert<uint16_t>(
                    (qs_b.select<32, 1>(byte_base) >> shift) & simd<uint8_t, 32>(3));
            q3_b |= convert<uint16_t>(
                    ((hmask_b >> simd<uint8_t, 32>((uint8_t) s)) & simd<uint8_t, 32>(1)) << simd<uint8_t, 32>(2));

            simd<float, 32> qf_a = convert<float>(q3_a) - 4.0f;
            simd<float, 32> qf_b = convert<float>(q3_b) - 4.0f;

            const float scale_a_lo = scale_f_a[2 * s + 0];
            const float scale_a_hi = scale_f_a[2 * s + 1];
            const float scale_b_lo = scale_f_b[2 * s + 0];
            const float scale_b_hi = scale_f_b[2 * s + 1];

            simd<float, 32> scale_vec_a = splat_lo_hi(scale_a_lo, scale_a_hi);
            simd<float, 32> scale_vec_b = splat_lo_hi(scale_b_lo, scale_b_hi);

            simd<float, 32> deq_a = qf_a * scale_vec_a;
            simd<float, 32> deq_b = qf_b * scale_vec_b;

            acc_a += y_s * deq_a;
            acc_b += y_s * deq_b;
        }
    }
};

// ---------------------------------------------------------------------------
// Q4_K, SOA reorder layout produced by reorder_qw_q4_k:
//   [qs: nb*(QK_K/2)] [scales: nb*K_SCALE_SIZE] [dm: nb*sizeof(half2)]
// with nb = nrows*num_blocks_per_row.
// ---------------------------------------------------------------------------
template <> struct esimd_reorder_q_traits<GGML_TYPE_Q4_K> {
    struct ptrs {
        const uint8_t *    qs;
        const uint8_t *    scales;
        const sycl::half * dm;
    };

    static ESIMD_INLINE ptrs make_ptrs(const void * vx, size_t nb) {
        const uint8_t * qs     = (const uint8_t *) vx;
        const uint8_t * scales = qs + nb * (QK_K / 2);
        const sycl::half * dm  = (const sycl::half *) (scales + nb * K_SCALE_SIZE);
        return { qs, scales, dm };
    }

    static ESIMD_INLINE void mac_pair(
            const ptrs & pa, size_t bia,
            const ptrs & pb, size_t bib, bool has_b,
            sycl::ext::intel::esimd::simd<float, 256> & y_vec,
            sycl::ext::intel::esimd::simd<float, 32> & acc_a,
            sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
        using namespace sycl::ext::intel::esimd;

        simd<uint8_t, 128> qs_a     = block_load<uint8_t, 128>(pa.qs + bia * (QK_K / 2));
        simd<uint8_t, 128> qs_b     = 0;
        simd<uint8_t, 12>  scales_a = block_load<uint8_t, 12>(pa.scales + bia * K_SCALE_SIZE);
        simd<uint8_t, 12>  scales_b = 0;

        const float dall_a = (float) pa.dm[bia * 2 + 0];
        const float dmin_a = (float) pa.dm[bia * 2 + 1];
        float dall_b = 0.0f;
        float dmin_b = 0.0f;
        if (has_b) {
            qs_b     = block_load<uint8_t, 128>(pb.qs + bib * (QK_K / 2));
            scales_b = block_load<uint8_t, 12>(pb.scales + bib * K_SCALE_SIZE);
            dall_b = (float) pb.dm[bib * 2 + 0];
            dmin_b = (float) pb.dm[bib * 2 + 1];
        }

        simd<float, 8> scale_f_a, min_f_a, scale_f_b, min_f_b;
        unpack_scale_min_k4(scales_a, dall_a, dmin_a, scale_f_a, min_f_a);
        unpack_scale_min_k4(scales_b, dall_b, dmin_b, scale_f_b, min_f_b);

        simd<uint8_t, 128> qs_lo_a = qs_a & simd<uint8_t, 128>(0x0F);
        simd<uint8_t, 128> qs_hi_a = qs_a >> simd<uint8_t, 128>(4);
        simd<uint8_t, 128> qs_lo_b = qs_b & simd<uint8_t, 128>(0x0F);
        simd<uint8_t, 128> qs_hi_b = qs_b >> simd<uint8_t, 128>(4);

#pragma unroll
        for (int sb = 0; sb < 8; sb += 2) {
            const int q_offset = sb * 16;
            simd<float, 32> y_lo = y_vec.select<32, 1>(sb * 32);
            simd<float, 32> y_hi = y_vec.select<32, 1>((sb + 1) * 32);

            const float scale_a_lo = scale_f_a[sb];
            const float scale_a_hi = scale_f_a[sb + 1];
            const float min_a_lo   = min_f_a[sb];
            const float min_a_hi   = min_f_a[sb + 1];
            const float scale_b_lo = scale_f_b[sb];
            const float scale_b_hi = scale_f_b[sb + 1];
            const float min_b_lo   = min_f_b[sb];
            const float min_b_hi   = min_f_b[sb + 1];

            simd<uint8_t, 32> qa_lo = qs_lo_a.select<32, 1>(q_offset);
            simd<uint8_t, 32> qa_hi = qs_hi_a.select<32, 1>(q_offset);
            simd<uint8_t, 32> qb_lo = qs_lo_b.select<32, 1>(q_offset);
            simd<uint8_t, 32> qb_hi = qs_hi_b.select<32, 1>(q_offset);

            simd<float, 32> deq_a_lo = convert<float>(qa_lo) * scale_a_lo + min_a_lo;
            simd<float, 32> deq_a_hi = convert<float>(qa_hi) * scale_a_hi + min_a_hi;
            simd<float, 32> deq_b_lo = convert<float>(qb_lo) * scale_b_lo + min_b_lo;
            simd<float, 32> deq_b_hi = convert<float>(qb_hi) * scale_b_hi + min_b_hi;

            acc_a += y_lo * deq_a_lo;
            acc_b += y_lo * deq_b_lo;
            acc_a += y_hi * deq_a_hi;
            acc_b += y_hi * deq_b_hi;
        }
    }
};

// ---------------------------------------------------------------------------
// Q5_K, SOA reorder layout produced by reorder_qw_q5_k:
//   [qs: nb*(QK_K/2)] [qh: nb*(QK_K/8)] [scales: nb*K_SCALE_SIZE] [dm: nb*sizeof(half2)]
// with nb = nrows*num_blocks_per_row.
//
// Identical to Q4_K except each 4-bit quant gains a 5th (high) bit from qh:
// output chunk c (0..7) adds 16 when bit c of qh[l] is set, where qh[l] indexes
// the same 32 bytes for every chunk (matches dequantize_row_q5_K).
// ---------------------------------------------------------------------------
template <> struct esimd_reorder_q_traits<GGML_TYPE_Q5_K> {
    struct ptrs {
        const uint8_t *    qs;
        const uint8_t *    qh;
        const uint8_t *    scales;
        const sycl::half * dm;
    };

    static ESIMD_INLINE ptrs make_ptrs(const void * vx, size_t nb) {
        const uint8_t * qs     = (const uint8_t *) vx;
        const uint8_t * qh     = qs + nb * (QK_K / 2);
        const uint8_t * scales = qh + nb * (QK_K / 8);
        const sycl::half * dm  = (const sycl::half *) (scales + nb * K_SCALE_SIZE);
        return { qs, qh, scales, dm };
    }

    // extract bit `bit` (0..7) of each lane and move it to bit position 4,
    // e.g. for the 4-bit base quant's 5th (high) bit. `bit` is always a
    // compile-time-known unrolled loop constant at call sites, so this folds
    // to a single mask (bit==4), mask+left-shift (bit<4), or mask+right-shift
    // (bit>4) instead of the shift+mask+shift a naive `(qh>>bit & 1) << 4` emits.
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<uint16_t, 32> extract_bit_to_pos4(
            sycl::ext::intel::esimd::simd<uint8_t, 32> qh, int bit) {
        using namespace sycl::ext::intel::esimd;
        simd<uint16_t, 32> masked = convert<uint16_t>(qh & simd<uint8_t, 32>((uint8_t) (1u << bit)));
        if (bit < 4) {
            return masked << simd<uint16_t, 32>((uint16_t) (4 - bit));
        } else if (bit > 4) {
            return masked >> simd<uint16_t, 32>((uint16_t) (bit - 4));
        }
        return masked;
    }

    static ESIMD_INLINE void mac_pair(
            const ptrs & pa, size_t bia,
            const ptrs & pb, size_t bib, bool has_b,
            sycl::ext::intel::esimd::simd<float, 256> & y_vec,
            sycl::ext::intel::esimd::simd<float, 32> & acc_a,
            sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
        using namespace sycl::ext::intel::esimd;

        simd<uint8_t, 128> qs_a     = block_load<uint8_t, 128>(pa.qs + bia * (QK_K / 2));
        simd<uint8_t, 128> qs_b     = 0;
        simd<uint8_t, 32>  qh_a     = block_load<uint8_t, 32>(pa.qh + bia * (QK_K / 8));
        simd<uint8_t, 32>  qh_b     = 0;
        simd<uint8_t, 12>  scales_a = block_load<uint8_t, 12>(pa.scales + bia * K_SCALE_SIZE);
        simd<uint8_t, 12>  scales_b = 0;

        const float dall_a = (float) pa.dm[bia * 2 + 0];
        const float dmin_a = (float) pa.dm[bia * 2 + 1];
        float dall_b = 0.0f;
        float dmin_b = 0.0f;
        if (has_b) {
            qs_b     = block_load<uint8_t, 128>(pb.qs + bib * (QK_K / 2));
            qh_b     = block_load<uint8_t, 32>(pb.qh + bib * (QK_K / 8));
            scales_b = block_load<uint8_t, 12>(pb.scales + bib * K_SCALE_SIZE);
            dall_b = (float) pb.dm[bib * 2 + 0];
            dmin_b = (float) pb.dm[bib * 2 + 1];
        }

        simd<float, 8> scale_f_a, min_f_a, scale_f_b, min_f_b;
        unpack_scale_min_k4(scales_a, dall_a, dmin_a, scale_f_a, min_f_a);
        unpack_scale_min_k4(scales_b, dall_b, dmin_b, scale_f_b, min_f_b);

        simd<uint8_t, 128> qs_lo_a = qs_a & simd<uint8_t, 128>(0x0F);
        simd<uint8_t, 128> qs_hi_a = qs_a >> simd<uint8_t, 128>(4);
        simd<uint8_t, 128> qs_lo_b = qs_b & simd<uint8_t, 128>(0x0F);
        simd<uint8_t, 128> qs_hi_b = qs_b >> simd<uint8_t, 128>(4);

#pragma unroll
        for (int sb = 0; sb < 8; sb += 2) {
            const int q_offset = sb * 16;
            simd<float, 32> y_lo = y_vec.select<32, 1>(sb * 32);
            simd<float, 32> y_hi = y_vec.select<32, 1>((sb + 1) * 32);

            const float scale_a_lo = scale_f_a[sb];
            const float scale_a_hi = scale_f_a[sb + 1];
            const float min_a_lo   = min_f_a[sb];
            const float min_a_hi   = min_f_a[sb + 1];
            const float scale_b_lo = scale_f_b[sb];
            const float scale_b_hi = scale_f_b[sb + 1];
            const float min_b_lo   = min_f_b[sb];
            const float min_b_hi   = min_f_b[sb + 1];

            simd<uint8_t, 32> qa_lo_u8 = qs_lo_a.select<32, 1>(q_offset);
            simd<uint8_t, 32> qa_hi_u8 = qs_hi_a.select<32, 1>(q_offset);
            simd<uint8_t, 32> qb_lo_u8 = qs_lo_b.select<32, 1>(q_offset);
            simd<uint8_t, 32> qb_hi_u8 = qs_hi_b.select<32, 1>(q_offset);
            simd<uint16_t, 32> qa_lo = convert<uint16_t>(qa_lo_u8);
            simd<uint16_t, 32> qa_hi = convert<uint16_t>(qa_hi_u8);
            simd<uint16_t, 32> qb_lo = convert<uint16_t>(qb_lo_u8);
            simd<uint16_t, 32> qb_hi = convert<uint16_t>(qb_hi_u8);

            // add the 5th bit: chunk sb uses qh bit sb, chunk sb+1 uses qh bit sb+1;
            // qh always indexes the same 32 bytes regardless of chunk
            qa_lo += extract_bit_to_pos4(qh_a, sb);
            qa_hi += extract_bit_to_pos4(qh_a, sb + 1);
            qb_lo += extract_bit_to_pos4(qh_b, sb);
            qb_hi += extract_bit_to_pos4(qh_b, sb + 1);

            simd<float, 32> deq_a_lo = convert<float>(qa_lo) * scale_a_lo + min_a_lo;
            simd<float, 32> deq_a_hi = convert<float>(qa_hi) * scale_a_hi + min_a_hi;
            simd<float, 32> deq_b_lo = convert<float>(qb_lo) * scale_b_lo + min_b_lo;
            simd<float, 32> deq_b_hi = convert<float>(qb_hi) * scale_b_hi + min_b_hi;

            acc_a += y_lo * deq_a_lo;
            acc_b += y_lo * deq_b_lo;
            acc_a += y_hi * deq_a_hi;
            acc_b += y_hi * deq_b_hi;
        }
    }
};

// ---------------------------------------------------------------------------
// Q6_K, SOA reorder layout:
//   [ql: nb*(QK_K/2)] [qh: nb*(QK_K/4)] [scales(int8): nb*(QK_K/16)] [d: nb*half]
// ---------------------------------------------------------------------------
template <> struct esimd_reorder_q_traits<GGML_TYPE_Q6_K> {
    struct ptrs {
        const uint8_t *    ql;
        const uint8_t *    qh;
        const int8_t *     scales;
        const sycl::half * d;
    };

    static ESIMD_INLINE ptrs make_ptrs(const void * vx, size_t nb) {
        const uint8_t *    ql     = (const uint8_t *) vx;
        const uint8_t *    qh     = ql + nb * (QK_K / 2);
        const int8_t *     scales = (const int8_t *) (qh + nb * (QK_K / 4));
        const sycl::half * d      = (const sycl::half *) (scales + nb * (QK_K / 16));
        return { ql, qh, scales, d };
    }

    static ESIMD_INLINE void mac_pair(
            const ptrs & pa, size_t bia,
            const ptrs & pb, size_t bib, bool has_b,
            sycl::ext::intel::esimd::simd<float, 256> & y_vec,
            sycl::ext::intel::esimd::simd<float, 32> & acc_a,
            sycl::ext::intel::esimd::simd<float, 32> & acc_b) {
        using namespace sycl::ext::intel::esimd;

        simd<uint8_t, 128> ql_a     = block_load<uint8_t, 128>(pa.ql + bia * (QK_K / 2));
        simd<uint8_t, 128> ql_b     = 0;
        simd<uint8_t, 64>  qh_a     = block_load<uint8_t, 64>(pa.qh + bia * (QK_K / 4));
        simd<uint8_t, 64>  qh_b     = 0;
        simd<int8_t, 16>   scales_a = block_load<int8_t, 16>(pa.scales + bia * (QK_K / 16));
        simd<int8_t, 16>   scales_b = 0;

        const float d_a = (float) pa.d[bia];
        float d_b = 0.0f;
        if (has_b) {
            ql_b     = block_load<uint8_t, 128>(pb.ql + bib * (QK_K / 2));
            qh_b     = block_load<uint8_t, 64>(pb.qh + bib * (QK_K / 4));
            scales_b = block_load<int8_t, 16>(pb.scales + bib * (QK_K / 16));
            d_b = (float) pb.d[bib];
        }

        simd<float, 16> sc_a = convert<float>(scales_a);
        simd<float, 16> sc_b = convert<float>(scales_b);

#pragma unroll
        for (int im = 0; im < 2; ++im) {
            simd<uint8_t, 32> ql_lo_a   = ql_a.select<32, 1>(64 * im);
            simd<uint8_t, 32> ql_hi_a   = ql_a.select<32, 1>(64 * im + 32);
            simd<uint8_t, 32> qh_bits_a = qh_a.select<32, 1>(32 * im);
            simd<uint8_t, 32> ql_lo_b   = ql_b.select<32, 1>(64 * im);
            simd<uint8_t, 32> ql_hi_b   = ql_b.select<32, 1>(64 * im + 32);
            simd<uint8_t, 32> qh_bits_b = qh_b.select<32, 1>(32 * im);

            // reconstruct each 32-wide 6-bit group (matches dequantize_row_q6_K)
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                simd<float, 32> y_g = y_vec.select<32, 1>(32 * (4 * im + g));

                const float scale_a_lo = sc_a[8 * im + 2 * g + 0] * d_a;
                const float scale_a_hi = sc_a[8 * im + 2 * g + 1] * d_a;
                const float scale_b_lo = sc_b[8 * im + 2 * g + 0] * d_b;
                const float scale_b_hi = sc_b[8 * im + 2 * g + 1] * d_b;

                simd<float, 32> scale_vec_a = splat_lo_hi(scale_a_lo, scale_a_hi);
                simd<float, 32> scale_vec_b = splat_lo_hi(scale_b_lo, scale_b_hi);

                simd<uint8_t, 32> qa;
                simd<uint8_t, 32> qb;
                switch (g) {
                    case 0:
                        qa = (ql_lo_a & simd<uint8_t, 32>(0x0F)) | ((qh_bits_a & simd<uint8_t, 32>(0x03)) << simd<uint8_t, 32>(4));
                        qb = (ql_lo_b & simd<uint8_t, 32>(0x0F)) | ((qh_bits_b & simd<uint8_t, 32>(0x03)) << simd<uint8_t, 32>(4));
                        break;
                    case 1:
                        qa = (ql_hi_a & simd<uint8_t, 32>(0x0F)) | ((qh_bits_a & simd<uint8_t, 32>(0x0C)) << simd<uint8_t, 32>(2));
                        qb = (ql_hi_b & simd<uint8_t, 32>(0x0F)) | ((qh_bits_b & simd<uint8_t, 32>(0x0C)) << simd<uint8_t, 32>(2));
                        break;
                    case 2:
                        qa = (ql_lo_a >> simd<uint8_t, 32>(4)) | (qh_bits_a & simd<uint8_t, 32>(0x30));
                        qb = (ql_lo_b >> simd<uint8_t, 32>(4)) | (qh_bits_b & simd<uint8_t, 32>(0x30));
                        break;
                    default:
                        qa = (ql_hi_a >> simd<uint8_t, 32>(4)) | ((qh_bits_a & simd<uint8_t, 32>(0xC0)) >> simd<uint8_t, 32>(2));
                        qb = (ql_hi_b >> simd<uint8_t, 32>(4)) | ((qh_bits_b & simd<uint8_t, 32>(0xC0)) >> simd<uint8_t, 32>(2));
                        break;
                }

                simd<float, 32> deq_a = (convert<float>(qa) - 32.0f) * scale_vec_a;
                simd<float, 32> deq_b = (convert<float>(qb) - 32.0f) * scale_vec_b;

                acc_a += y_g * deq_a;
                acc_b += y_g * deq_b;
            }
        }
    }
};


//
// Multi-column mul_mat_vec for reordered K-quant weights on the XMX engines (int8 DPAS).
// A thread owns 16 weight rows (B operand, one dword is 4 weights of a row), the q8_1 activation
// columns are the A operand. A super-block is 8 groups of 32, run as 2 parts of 4 groups. A quant
// type supplies its loads and unpack as a traits struct.
//
using sycl::ext::intel::esimd::simd;
constexpr int XMX_ROWS        = 16;  // weight rows per thread (DPAS N)
constexpr int XMX_CHUNK       = 64;  // widest single launch, more columns run as repeated launches
constexpr int XMX_FUSED_CHUNK = GGML_SYCL_XMX_GLU_MAX_COLS;  // widest launch of the fused gate and up kernel

// threads that split K for one tile, sized so that the shared memory stays small
template <int NC> constexpr int xmx_n_split() {
    return NC <= 8 ? 32 : (NC == 16 ? 16 : 8);
}

inline bool xmx_supported(const void * vx, const int ncols) {
    // 2D block loads need a 64 byte aligned base
    return ncols % QK_K == 0 && (uintptr_t) vx % 64 == 0;
}

// transposed 2D block load of 16 rows, dword (kd, n) lands at [kd * 16 + n]
// 2D block loads need rows of at least 64 bytes, shorter rows (SR) are read row by row
// HW: the architecture the kernel is built for (ggml_sycl_xmx::xe2)
template <typename HW, int W, bool SR>
ESIMD_INLINE simd<uint32_t, W * XMX_ROWS> xmx_load_t(const void * base, unsigned pitch, unsigned h, int x, int y) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;
    if constexpr (SR) {
        simd<uint32_t, W * XMX_ROWS> r;
        for (int n = 0; n < XMX_ROWS; ++n) {
            const unsigned row                = y + n < (int) h ? y + n : h;
            const char *   p                  = (const char *) base + (size_t) row * (pitch + 1);
            r.template select<W, XMX_ROWS>(n) = block_load<uint32_t, W>((const uint32_t *) p + x);
        }
        return r;
    } else {
        return xmx::load_2d<HW, uint32_t, W, XMX_ROWS, 1, true, false>((const uint32_t *) base, pitch, h, pitch, x, y);
    }
}

// per byte (q - zero) as int8 for q in 0..127, no borrow between bytes
ESIMD_INLINE simd<uint32_t, 128> xmx_bytes_sub(simd<uint32_t, 128> x, uint32_t zero_x4) {
    return ((x | 0x80808080u) - zero_x4) ^ 0x80808080u;
}

// How the scales of a quant type enter the DPAS epilogue of a group of 32 (see xmx_group)
enum class xmx_scale_kind {
    split,  // two scales per group, one per 16 wide half: the weights are masked to one half for each DPAS
    min,    // one scale and one min per group: a second DPAS sums the activations for the min term
    min16,  // a scale and a min per 16 wide half: the scales are folded into the DPAS operands
    plain,  // one scale per group
};

// What every quant type states about itself. nc_wide is the tile width from which it takes the large register file.
template <bool SR, int NC_WIDE, xmx_scale_kind KIND> struct xmx_traits_base {
    static constexpr bool short_rows = SR;
    static constexpr int  nc_wide    = NC_WIDE;
    static constexpr bool has_min    = KIND == xmx_scale_kind::min;
    static constexpr bool plain      = KIND == xmx_scale_kind::plain;
    static constexpr bool min16      = KIND == xmx_scale_kind::min16;
    static constexpr int  slm_lut_kind = 0; // 0=none, 1=iq4_pair (1KB), 2=iq3xxs_grid (1KB)
};

// The part of a context every quant type shares: the last row (the clamp of 2D loads), this thread's first row and
// the number of super-blocks per row. A type adds its array pointers and 2D load pitches.
struct xmx_ctx_base {
    unsigned h;
    int      row0;
    int      bpr;
};

ESIMD_INLINE void xmx_ctx_init(xmx_ctx_base & c, int nrows, int bpr, int row0) {
    c.h    = nrows - 1;
    c.row0 = row0;
    c.bpr  = bpr;
}

// pitch of a 2D load over an array with `bytes` bytes per super-block
constexpr unsigned xmx_pitch(int bpr, int bytes) {
    return bpr * bytes - 1;
}

// per group row scales of the 16 rows, one vector per group
template <int N> struct xmx_row_scales {
    simd<float, 16> v[N];

    ESIMD_INLINE simd<float, 16> get(int i) { return v[i]; }
};

// the 12 packed scale bytes of a super-block (Q3_K, Q4_K, Q5_K) of the 16 rows as three dwords
ESIMD_INLINE void xmx_load_sc12(const uint8_t *            sc,
                                const simd<uint32_t, 16> & bi,
                                simd<uint32_t, 16> &       w0,
                                simd<uint32_t, 16> &       w1,
                                simd<uint32_t, 16> &       w2) {
    using namespace sycl::ext::intel::esimd;
    w0 = gather<uint32_t, 16>((const uint32_t *) sc, bi * 12);
    w1 = gather<uint32_t, 16>((const uint32_t *) sc, bi * 12 + 4);
    w2 = gather<uint32_t, 16>((const uint32_t *) sc, bi * 12 + 8);
}

// d and dmin (a half2 per super-block, Q2_K, Q4_K, Q5_K) of the 16 rows
ESIMD_INLINE void xmx_load_dm(const sycl::half *          dm,
                              const simd<uint32_t, 16> & bi,
                              simd<float, 16> &          d,
                              simd<float, 16> &          dmin) {
    using namespace sycl::ext::intel::esimd;
    d    = convert<float>(gather<sycl::half, 16>(dm, bi * (2 * (uint32_t) sizeof(sycl::half))));
    dmin = convert<float>(
        gather<sycl::half, 16>(dm, bi * (2 * (uint32_t) sizeof(sycl::half)) + (uint32_t) sizeof(sycl::half)));
}

// Q6_K reorder layout: [ql: nb*128] [qh: nb*64] [scales int8: nb*16] [d: nb*2]
template <bool SR> struct xmx_traits_q6_k : xmx_traits_base<SR, 7, xmx_scale_kind::split> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    ql;
        const uint8_t *    qh;
        const int8_t *     scales;
        const sycl::half * dh;
        unsigned           pl, ph, ps;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.ql     = (const uint8_t *) vx;
        c.qh     = c.ql + nb * (QK_K / 2);
        c.scales = (const int8_t *) (c.qh + nb * (QK_K / 4));
        c.dh     = (const sycl::half *) (c.scales + nb * (QK_K / 16));
        c.pl     = xmx_pitch(bpr, QK_K / 2);
        c.ph     = xmx_pitch(bpr, QK_K / 4);
        c.ps     = xmx_pitch(bpr, QK_K / 16);
        return c;
    }

    // row scales of the 16 scale groups of a super-block
    struct scales_t {
        simd<int8_t, 256> sc8;
        simd<float, 16>   dv;

        ESIMD_INLINE simd<float, 16> get(int gr) {
            simd<int8_t, 16> s = sc8.template select<16, 4>(64 * (gr / 4) + (gr % 4));
            return sycl::ext::intel::esimd::convert<float>(s) * dv;
        }
    };

    // rows: clamped row index of each of the 16 lanes
    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t s;
        s.dv = convert<float>(gather<sycl::half, 16>(c.dh, (rows * c.bpr + sb) * (uint32_t) sizeof(sycl::half)));
        simd<uint32_t, 64> raw = xmx_load_t<HW, 4, SR>(c.scales, c.ps, c.h, sb * 4, c.row0);
        s.sc8                  = raw.template bit_cast_view<int8_t>();
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> a, b, h;
    };

    template <typename HW> static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.a = xmx_load_t<HW, 8, SR>(c.ql, c.pl, c.h, sb * 32 + part * 16, c.row0);
        p.b = xmx_load_t<HW, 8, SR>(c.ql, c.pl, c.h, sb * 32 + part * 16 + 8, c.row0);
        p.h = xmx_load_t<HW, 8, SR>(c.qh, c.ph, c.h, sb * 16 + part * 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int /*part*/) {
        simd<uint32_t, 128> qs = (g & 1) ? p.b : p.a;
        simd<uint32_t, 128> x;
        if (g == 0) {
            x = (qs & 0x0F0F0F0Fu) | ((p.h << 4) & 0x30303030u);
        } else if (g == 1) {
            x = (qs & 0x0F0F0F0Fu) | ((p.h << 2) & 0x30303030u);
        } else if (g == 2) {
            x = ((qs >> 4) & 0x0F0F0F0Fu) | (p.h & 0x30303030u);
        } else {
            x = ((qs >> 4) & 0x0F0F0F0Fu) | ((p.h >> 2) & 0x30303030u);
        }
        return xmx_bytes_sub(x, 0x20202020u);
    }
};

// Q3_K reorder layout: [qs: nb*64] [hmask: nb*32] [scales: nb*12] [d: nb*2]
// chunk s of 32: 2 bits from qs byte 32*(s/4)+l at shift 2*(s%4), high bit is hmask[l] bit s, value is q - 4
template <bool SR> struct xmx_traits_q3_k : xmx_traits_base<SR, 16, xmx_scale_kind::split> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const uint8_t *    hm;
        const uint8_t *    sc;
        const sycl::half * dh;
        unsigned           pq, ph;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.hm = c.qs + nb * (QK_K / 4);
        c.sc = c.hm + nb * (QK_K / 8);
        c.dh = (const sycl::half *) (c.sc + nb * 12);
        c.pq = xmx_pitch(bpr, QK_K / 4);
        c.ph = xmx_pitch(bpr, QK_K / 8);
        return c;
    }

    using scales_t = xmx_row_scales<16>;

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t           s;
        simd<uint32_t, 16> bi = rows * c.bpr + sb;
        simd<uint32_t, 16> w0, w1, w2;
        xmx_load_sc12(c.sc, bi, w0, w1, w2);
        simd<float, 16> dv = convert<float>(gather<sycl::half, 16>(c.dh, bi * (uint32_t) sizeof(sycl::half)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const simd<uint32_t, 16> lo   = (i % 8) < 4 ? w0 : w1;
            const int                bl   = i % 4;
            simd<uint32_t, 16>       nib  = (lo >> (8 * bl + (i < 8 ? 0 : 4))) & 0xFu;
            simd<uint32_t, 16>       hi   = ((w2 >> (8 * bl + 2 * (i / 4))) & 3u) << 4;
            simd<int, 16>            code = nib | hi;
            s.v[i]                        = convert<float>(code - 32) * dv;
        }
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> q, h;
    };

    template <typename HW> static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.q = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 16 + part * 8, c.row0);
        p.h = xmx_load_t<HW, 8, SR>(c.hm, c.ph, c.h, sb * 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int part) {
        const int           s = 4 * part + g;
        simd<uint32_t, 128> x = ((p.q >> (2 * g)) & 0x03030303u) | (((p.h >> s) & 0x01010101u) << 2);
        return xmx_bytes_sub(x, 0x04040404u);
    }
};

// Q4_K and Q5_K (QH) reorder layout: [qs: nb*128] ([qh: nb*32]) [scales: nb*12] [dm: nb*4]
// group j of 32: nibble of qs byte 32*(j/2)+l (low for even j), Q5_K adds 16 * bit j of qh[l]
// value is dall * sc_j * q - dmin * m_j, one scale and one min per group
template <bool QH, bool SR> struct xmx_traits_q45_k : xmx_traits_base<SR, QH ? 16 : 7, xmx_scale_kind::min> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const uint8_t *    qh;
        const uint8_t *    sc;
        const sycl::half * dm;
        unsigned           pq, ph;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.qh = c.qs + nb * (QK_K / 2);
        c.sc = QH ? c.qh + nb * (QK_K / 8) : c.qh;
        c.dm = (const sycl::half *) (c.sc + nb * 12);
        c.pq = xmx_pitch(bpr, QK_K / 2);
        c.ph = xmx_pitch(bpr, QK_K / 8);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8> d;  // dall * scale of each group
        xmx_row_scales<8> m;  // dmin * min of each group
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t           s;
        simd<uint32_t, 16> bi = rows * c.bpr + sb;
        simd<uint32_t, 16> w0, w1, w2;
        xmx_load_sc12(c.sc, bi, w0, w1, w2);
        simd<float, 16> d, dmin;
        xmx_load_dm(c.dm, bi, d, dmin);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int          jj = j % 4;
            simd<uint32_t, 16> sc, m;
            if (j < 4) {
                sc = (w0 >> (8 * jj)) & 63u;
                m  = (w1 >> (8 * jj)) & 63u;
            } else {
                sc = ((w2 >> (8 * jj)) & 0xFu) | (((w0 >> (8 * jj + 6)) & 3u) << 4);
                m  = ((w2 >> (8 * jj + 4)) & 0xFu) | (((w1 >> (8 * jj + 6)) & 3u) << 4);
            }
            s.d.v[j] = convert<float>(simd<int, 16>(sc)) * d;
            s.m.v[j] = convert<float>(simd<int, 16>(m)) * dmin;
        }
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> a, b, h;
    };

    template <typename HW> static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.a = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16, c.row0);
        p.b = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16 + 8, c.row0);
        if constexpr (QH) {
            p.h = xmx_load_t<HW, 8, SR>(c.qh, c.ph, c.h, sb * 8, c.row0);
        }
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int part) {
        simd<uint32_t, 128> qs = (g < 2) ? p.a : p.b;
        simd<uint32_t, 128> x  = (qs >> (4 * (g & 1))) & 0x0F0F0F0Fu;
        if constexpr (QH) {
            x |= ((p.h >> (4 * part + g)) & 0x01010101u) << 4;
        }
        return x;
    }
};

// Q2_K reorder layout: [qs: nb*64] [scales: nb*16] [dm: nb*4]
// chunk s of 32: 2 bits from qs byte 32*(s/4)+l at shift 2*(s%4), each 16 wide half has a 4 bit scale and min
// value is d * (code & 15) * q - dmin * (code >> 4)
template <bool SR> struct xmx_traits_q2_k : xmx_traits_base<SR, 16, xmx_scale_kind::min16> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const uint8_t *    sc;
        const sycl::half * dm;
        unsigned           pq, ps;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.sc = c.qs + nb * (QK_K / 4);
        c.dm = (const sycl::half *) (c.sc + nb * (QK_K / 16));
        c.pq = xmx_pitch(bpr, QK_K / 4);
        c.ps = xmx_pitch(bpr, QK_K / 16);
        return c;
    }

    struct scales_t {
        simd<uint8_t, 256> code;  // 4 bit scale (low) and min (high) of each 16 wide half
        simd<float, 16>    d, dmin;

        ESIMD_INLINE simd<uint8_t, 16> byte(int gr) { return code.template select<16, 4>(64 * (gr / 4) + (gr % 4)); }
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t           s;
        simd<uint32_t, 16> bi  = rows * c.bpr + sb;
        simd<uint32_t, 64> raw = xmx_load_t<HW, 4, SR>(c.sc, c.ps, c.h, sb * 4, c.row0);
        s.code                 = raw.template bit_cast_view<uint8_t>();
        xmx_load_dm(c.dm, bi, s.d, s.dmin);
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> q;
    };

    template <typename HW> static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.q = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 16 + part * 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int /*part*/) {
        return (p.q >> (2 * g)) & 0x03030303u;
    }
};

// Q8_0 reorder layout: [qs: nrows*K bytes] [d: one half per 32 weights]
// the int8 weights feed DPAS as they are, a group is one block with one scale
// Load 8 fp16 scales per super-block (16 bytes/SB) for 16 rows via 1 transposed 2D block load (when bpr >= 4)
// or 4 packed uint32 gathers (fallback when pitch < 64 bytes).
template <typename HW, bool SR>
ESIMD_INLINE void xmx_load_8_half_scales(const sycl::half *         dh,
                                         unsigned                   pd,
                                         unsigned                   h,
                                         int                        bpr,
                                         int                        row0,
                                         int                        sb,
                                         const simd<uint32_t, 16> & rows,
                                         xmx_row_scales<8> &        out) {
    using namespace sycl::ext::intel::esimd;
    if (!SR && bpr >= 4) {
        simd<uint32_t, 64>    raw = xmx_load_t<HW, 4, false>(dh, pd, h, sb * 4, row0);
        simd<sycl::half, 128> rh  = raw.template bit_cast_view<sycl::half>();
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            out.v[2 * j + 0] = convert<float>(simd<sycl::half, 16>(rh.template select<16, 2>(j * 32 + 0)));
            out.v[2 * j + 1] = convert<float>(simd<sycl::half, 16>(rh.template select<16, 2>(j * 32 + 1)));
        }
    } else {
        simd<uint32_t, 16> blk = (rows * bpr + sb) * 4u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            simd<uint32_t, 16>   w  = gather<uint32_t, 16>((const uint32_t *) dh, (blk + j) * 4u);
            simd<sycl::half, 32> h2 = w.template bit_cast_view<sycl::half>();
            out.v[2 * j + 0] = convert<float>(simd<sycl::half, 16>(h2.template select<16, 2>(0)));
            out.v[2 * j + 1] = convert<float>(simd<sycl::half, 16>(h2.template select<16, 2>(1)));
        }
    }
}

template <bool SR> struct xmx_traits_q8_0 : xmx_traits_base<SR, 16, xmx_scale_kind::plain> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const sycl::half * dh;
        unsigned           pq, pd;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        ctx c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.dh = (const sycl::half *) (c.qs + (size_t) nrows * bpr * QK_K);
        c.pq = xmx_pitch(bpr, QK_K);
        c.pd = xmx_pitch(bpr, 16);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8> d;  // scale of each of the 8 blocks of a super-block
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        scales_t s;
        xmx_load_8_half_scales<HW, SR>(c.dh, c.pd, c.h, c.bpr, c.row0, sb, rows, s.d);
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> q[4];
    };

    template <typename HW> static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            p.q[g] = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 64 + 8 * (4 * part + g), c.row0);
        }
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int /*part*/) { return p.q[g]; }
};

// Populate 256-entry IQ4 byte->(lo_i8, hi_i8) pair LUT in SLM at byte offset slm_off (1024 bytes).
ESIMD_INLINE void xmx_init_iq4_slm(uint32_t slm_off, int lid, int ks) {
    using namespace sycl::ext::intel::esimd;
    static constexpr int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
    for (int base = lid * 16; base < 256; base += ks * 16) {
        simd<uint32_t, 16> entries;
        const uint8_t hi = (uint8_t) kv[base >> 4];
#pragma unroll
        for (int lo = 0; lo < 16; ++lo) {
            entries[lo] = (uint32_t) (uint8_t) kv[lo] | ((uint32_t) hi << 8);
        }
        slm_block_store<uint32_t, 16>(slm_off + (uint32_t) base * 4u, entries);
    }
}

ESIMD_INLINE simd<uint32_t, 128> xmx_iq4_unpack_slm(simd<uint32_t, 64> q, uint32_t slm_off) {
    using namespace sycl::ext::intel::esimd;
    simd<uint8_t, 256>  qb = q.template bit_cast_view<uint8_t>();
    simd<uint8_t, 256>  lo8, hi8;
#pragma unroll
    for (int i = 0; i < 256; i += 32) {
        simd<uint32_t, 32> off  = simd<uint32_t, 32>(qb.template select<32, 1>(i)) * 4u + slm_off;
        simd<uint32_t, 32> pair = slm_gather<uint32_t, 32>(off);
        simd<uint8_t, 128> pb = pair.template bit_cast_view<uint8_t>();
        lo8.template select<32, 1>(i) = pb.template select<32, 4>(0);
        hi8.template select<32, 1>(i) = pb.template select<32, 4>(1);
    }
    simd<uint32_t, 128> out;
    out.template select<64, 1>(0)  = lo8.template bit_cast_view<uint32_t>();
    out.template select<64, 1>(64) = hi8.template bit_cast_view<uint32_t>();
    return out;
}

// IQ4_XS reorder layout: [qs: nb*128 bytes] [meta: nb*8 bytes ({half d, u16 scales_h, u8 scales_l[4]})]
// Each 16-byte group holds 32 nibbles: low nibbles = weights 0..15, high nibbles = weights 16..31.
template <bool SR> struct xmx_traits_iq4_xs : xmx_traits_base<SR, 16, xmx_scale_kind::plain> {
    static constexpr int slm_lut_kind = 1;
    struct ctx : xmx_ctx_base {
        const uint8_t * qs;
        const uint8_t * meta;
        unsigned        pq, pm;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs   = (const uint8_t *) vx;
        c.meta = c.qs + nb * (QK_K / 2);
        c.pq   = xmx_pitch(bpr, QK_K / 2);
        c.pm   = xmx_pitch(bpr, 8);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8> d;
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t           s;
        simd<uint32_t, 16> w0, sl;
        if (!SR && c.bpr >= 8 && (c.bpr & 1) == 0) {
            simd<uint32_t, 32> raw = xmx_load_t<HW, 2, false>(c.meta, c.pm, c.h, sb * 2, c.row0);
            w0 = raw.template select<16, 1>(0);
            sl = raw.template select<16, 1>(16);
        } else {
            simd<uint32_t, 16> bi = rows * c.bpr + sb;
            w0 = gather<uint32_t, 16>((const uint32_t *) c.meta, bi * 8u);
            sl = gather<uint32_t, 16>((const uint32_t *) c.meta, bi * 8u + 4u);
        }
        simd<uint16_t, 16> du = w0 & 0xFFFFu;
        simd<sycl::half, 16> dh = du.template bit_cast_view<sycl::half>();
        simd<float, 16>    d  = convert<float>(dh);
        simd<uint32_t, 16> sh = w0 >> 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            simd<int, 16> ls = simd<int, 16>(((sl >> (4 * j)) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4)) - 32;
            s.d.v[j]         = d * convert<float>(ls);
        }
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> a, b;
    };

    template <typename HW>
    static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.a = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16, c.row0);
        p.b = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16 + 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack_slm(const part_t & p, const scales_t &, int g, int, uint32_t slm_off) {
        simd<uint32_t, 128> src = (g < 2) ? p.a : p.b;
        simd<uint32_t, 64>  q   = src.template select<64, 1>((g & 1) * 64);
        return xmx_iq4_unpack_slm(q, slm_off);
    }
};

// IQ4_NL reorder layout: [qs: nrows*bpr*128 bytes] [d: 8 halfs per 256 weights]
template <bool SR> struct xmx_traits_iq4_nl : xmx_traits_base<SR, 16, xmx_scale_kind::plain> {
    static constexpr int slm_lut_kind = 1;
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const sycl::half * dh;
        unsigned           pq, pd;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.dh = (const sycl::half *) (c.qs + nb * (QK_K / 2));
        c.pq = xmx_pitch(bpr, QK_K / 2);
        c.pd = xmx_pitch(bpr, 16);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8> d;
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        scales_t s;
        xmx_load_8_half_scales<HW, SR>(c.dh, c.pd, c.h, c.bpr, c.row0, sb, rows, s.d);
        return s;
    }

    using part_t = typename xmx_traits_iq4_xs<SR>::part_t;

    template <typename HW>
    static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.a = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16, c.row0);
        p.b = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16 + 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack_slm(const part_t & p, const scales_t &, int g, int, uint32_t slm_off) {
        simd<uint32_t, 128> src = (g < 2) ? p.a : p.b; return xmx_iq4_unpack_slm(src.template select<64, 1>((g & 1) * 64), slm_off);
    }
};

// Populate 256-entry iq3xxs_grid in SLM at byte offset slm_off (1024 bytes).
ESIMD_INLINE void xmx_init_iq3_xxs_slm(uint32_t slm_off, int lid, int ks) {
    using namespace sycl::ext::intel::esimd;
    for (int base = lid * 16; base < 256; base += ks * 16) {
        simd<uint32_t, 16> entries = block_load<uint32_t, 16>(iq3xxs_grid + base);
        slm_block_store<uint32_t, 16>(slm_off + (uint32_t) base * 4u, entries);
    }
}

// IQ3_XXS reorder layout: [qs: nb*96 bytes (64 grid idx bytes + 8 u32 aux words)] [d: nb*2 bytes]
template <bool SR> struct xmx_traits_iq3_xxs : xmx_traits_base<SR, 16, xmx_scale_kind::plain> {
    static constexpr int slm_lut_kind = 2;
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const sycl::half * dh;
        unsigned           pq;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.dh = (const sycl::half *) (c.qs + nb * (3 * QK_K / 8));
        c.pq = xmx_pitch(bpr, 3 * QK_K / 8);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8>  d;
        simd<uint32_t, 16> aux[8];
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        using namespace sycl::ext::intel::esimd;
        scales_t           s;
        simd<float, 16>    d   = convert<float>(gather<sycl::half, 16>(c.dh, (rows * c.bpr + sb) * (uint32_t) sizeof(sycl::half)));
        simd<uint32_t, 128> aw = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 24 + 16, c.row0);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            simd<uint32_t, 16> ax = aw.template select<16, 1>(j * 16);
            s.aux[j]              = ax;
            s.d.v[j]              = d * (0.5f + convert<float>(ax >> 28u)) * 0.5f;
        }
        return s;
    }

    struct part_t {
        simd<uint32_t, 128> q;
    };

    template <typename HW>
    static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.q = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 24 + part * 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack_slm(const part_t & p, const scales_t & sc, int g, int part, uint32_t slm_off) {
        using namespace sycl::ext::intel::esimd;
        simd<uint32_t, 128> pq = p.q;
        simd<uint32_t, 16>  q0 = pq.template select<16, 1>((2 * g + 0) * 16);
        simd<uint32_t, 16>  q1 = pq.template select<16, 1>((2 * g + 1) * 16);
        simd<uint32_t, 16> ax = sc.aux[4 * part + g];

        simd<uint32_t, 128> out;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const simd<uint32_t, 16> & qw = (l < 2) ? q0 : q1;
            const uint32_t             sh = (uint32_t) ((l & 1) * 16);
            simd<uint32_t, 32>         idx;
            idx.template select<16, 1>(0)  = (qw >> sh) & 0xFFu;
            idx.template select<16, 1>(16) = (qw >> (sh + 8u)) & 0xFFu;
            simd<uint32_t, 32> g32         = slm_gather<uint32_t, 32>(idx * 4u + slm_off);

            simd<uint32_t, 16> si = (ax >> (uint32_t) (7 * l)) & 127u;
            simd<uint32_t, 16> pp = si ^ (si >> 4u);
            pp ^= (pp >> 2u);
            pp ^= (pp >> 1u);
            simd<uint32_t, 16> sb = si | ((pp & 1u) << 7u);

            simd<uint32_t, 16> m0 = sb & 0xFu;
            simd<uint32_t, 16> m1 = (sb >> 4u) & 0xFu;
            simd<uint32_t, 16> t0 = (m0 & 1u) | ((m0 & 2u) << 7u) | ((m0 & 4u) << 14u) | ((m0 & 8u) << 21u);
            simd<uint32_t, 16> t1 = (m1 & 1u) | ((m1 & 2u) << 7u) | ((m1 & 4u) << 14u) | ((m1 & 8u) << 21u);
            simd<uint32_t, 16> g0 = g32.template select<16, 1>(0);
            simd<uint32_t, 16> g1 = g32.template select<16, 1>(16);
            out.template select<16, 1>((2 * l + 0) * 16) = (g0 ^ (t0 * 0xFFu)) + t0;
            out.template select<16, 1>((2 * l + 1) * 16) = (g1 ^ (t1 * 0xFFu)) + t1;
        }
        return out;
    }
};

// Q4_0 reorder layout: [qs: nrows*bpr*128 bytes] [d: 8 halfs per 256 weights]
// Each 16-byte block holds 32 nibbles (u4 - 8 -> s8): low nibbles = weights 0..15, high nibbles = weights 16..31.
template <bool SR> struct xmx_traits_q4_0 : xmx_traits_base<SR, 16, xmx_scale_kind::plain> {
    struct ctx : xmx_ctx_base {
        const uint8_t *    qs;
        const sycl::half * dh;
        unsigned           pq, pd;
    };

    static ESIMD_INLINE ctx make(const void * vx, int nrows, int bpr, int row0) {
        const size_t nb = (size_t) nrows * bpr;
        ctx          c;
        xmx_ctx_init(c, nrows, bpr, row0);
        c.qs = (const uint8_t *) vx;
        c.dh = (const sycl::half *) (c.qs + nb * (QK_K / 2));
        c.pq = xmx_pitch(bpr, QK_K / 2);
        c.pd = xmx_pitch(bpr, 16);
        return c;
    }

    struct scales_t {
        xmx_row_scales<8> d;
    };

    template <typename HW>
    static ESIMD_INLINE scales_t load_scales(const ctx & c, int sb, const simd<uint32_t, 16> & rows) {
        scales_t s;
        xmx_load_8_half_scales<HW, SR>(c.dh, c.pd, c.h, c.bpr, c.row0, sb, rows, s.d);
        return s;
    }

    using part_t = typename xmx_traits_iq4_xs<SR>::part_t;

    template <typename HW>
    static ESIMD_INLINE part_t load_part(const ctx & c, int sb, int part) {
        part_t p;
        p.a = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16, c.row0);
        p.b = xmx_load_t<HW, 8, SR>(c.qs, c.pq, c.h, sb * 32 + part * 16 + 8, c.row0);
        return p;
    }

    static ESIMD_INLINE simd<uint32_t, 128> unpack(const part_t & p, int g, int /*part*/) {
        using namespace sycl::ext::intel::esimd;
        simd<uint32_t, 128> src = (g < 2) ? p.a : p.b;
        simd<uint32_t, 64>  q   = src.template select<64, 1>((g & 1) * 64);
        simd<uint8_t, 256>  qb  = q.template bit_cast_view<uint8_t>();
        simd<uint8_t, 256>  lob = qb & (uint8_t) 0x0Fu;
        simd<uint8_t, 256>  hib = qb >> (uint8_t) 4u;
        simd<int8_t, 256>   lo  = lob.template bit_cast_view<int8_t>() - (int8_t) 8;
        simd<int8_t, 256>   hi  = hib.template bit_cast_view<int8_t>() - (int8_t) 8;
        simd<uint32_t, 128> out;
        out.template select<64, 1>(0)  = lo.template bit_cast_view<uint32_t>();
        out.template select<64, 1>(64) = hi.template bit_cast_view<uint32_t>();
        return out;
    }
};

template <bool SR> using xmx_traits_q4_k = xmx_traits_q45_k<false, SR>;
template <bool SR> using xmx_traits_q5_k = xmx_traits_q45_k<true, SR>;

// registers per thread, the large file halves the resident threads but avoids spills in wide tiles, the fused
// kernel keeps two sets of weights and scales and always takes it
template <typename T, int NC, bool FUSED> constexpr int xmx_grf() {
    return FUSED || NC >= T::nc_wide ? 256 : 128;
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// One DPAS of a block of RC columns: the int32 products of the weights B and the activations A, as float and scaled
// per weight row. Every quant type sums one or two of these per group of 32.
template <int RC, int NT>
ESIMD_INLINE simd<float, RC * NT> xmx_term(const simd<int8_t, 512> &    B,
                                           const simd<int8_t, RC * 32> & A,
                                           const simd<float, NT> &       s) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;

    simd<int, RC * NT> C = xmx::dpas<8, RC, int>(B, A);
    return convert<float>(C) * s.template replicate<RC>();
}

// one group of 32 of one weight set, accumulated into Cf for all the columns of the tile
template <typename T, int NC, typename A2T, typename D8T>
ESIMD_INLINE void xmx_group(simd<float, NC * XMX_ROWS> & Cf,
                            const typename T::part_t &   pd,
                            typename T::scales_t &       sc,
                            A2T &                        A2,
                            D8T &                        d8f,
                            simd<int8_t, 512> &          Bl,
                            simd<int8_t, 512> &          Bh,
                            const simd<int8_t, 512> &    Ol,
                            const int                    g,
                            const int                    part,
                            const uint32_t               slm_lut_off = 0) {
    using namespace sycl::ext::intel::esimd;

    constexpr int  NT    = XMX_ROWS;
    constexpr int  RC    = NC < 8 ? NC : 8;
    constexpr int  NB    = NC / RC;
    constexpr bool split = !T::has_min && !T::plain && !T::min16;  // two scales per group of 32
    constexpr bool pair  = (RC * 32) % 64 == 0;                    // a block of RC rows fills whole registers

    const int gi = 4 * part + g;

    simd<uint32_t, 128> x;
    if constexpr (T::slm_lut_kind != 0) {
        x = T::unpack_slm(pd, sc, g, part, slm_lut_off);
    } else {
        x = T::unpack(pd, g, part);
    }
    simd<int8_t, 512>   B = x.template bit_cast_view<int8_t>();
    if constexpr (split) {
        Bl.template select<256, 1>(0)   = B.template select<256, 1>(0);
        Bh.template select<256, 1>(256) = B.template select<256, 1>(256);
    }

    simd<float, NT> rd;
    simd<float, NT> rm;
    simd<float, NT> rs0;
    simd<float, NT> rs1;

    // Q2_K: scale and min of each 16 wide half are 4 bit codes, the weight is d * scl * q - dmin * mc. scl * q
    // is at most 45, so a dword multiply keeps the bytes apart and the scaled weights go to DPAS as int8. The
    // min term sums a * mc over K, the codes mc take the place of the weights in a second DPAS.
    simd<int8_t, 512> Bs;
    simd<int8_t, 512> Bm;
    if constexpr (T::min16) {
        const simd<uint8_t, NT> c0  = sc.byte(2 * gi);
        const simd<uint8_t, NT> c1  = sc.byte(2 * gi + 1);
        simd<uint32_t, NT>      sl0 = convert<uint32_t>(simd<uint8_t, NT>(c0 & (uint8_t) 15));
        simd<uint32_t, NT>      sl1 = convert<uint32_t>(simd<uint8_t, NT>(c1 & (uint8_t) 15));
        simd<uint32_t, NT>      mc0 = convert<uint32_t>(simd<uint8_t, NT>(c0 >> (uint8_t) 4)) * 0x01010101u;
        simd<uint32_t, NT>      mc1 = convert<uint32_t>(simd<uint8_t, NT>(c1 >> (uint8_t) 4)) * 0x01010101u;
        simd<uint32_t, 128>     ws;
        simd<uint32_t, 128>     wm;
        ws.template select<64, 1>(0)  = x.template select<64, 1>(0) * sl0.template replicate<4>();
        ws.template select<64, 1>(64) = x.template select<64, 1>(64) * sl1.template replicate<4>();
        wm.template select<64, 1>(0)  = mc0.template replicate<4>();
        wm.template select<64, 1>(64) = mc1.template replicate<4>();
        Bs                            = ws.template bit_cast_view<int8_t>();
        Bm                            = wm.template bit_cast_view<int8_t>();
    }
    if constexpr (T::plain) {
        rd = sc.d.get(gi);
    } else if constexpr (T::has_min) {
        rd = sc.d.get(gi);
        rm = sc.m.get(gi);
    } else if constexpr (T::min16) {
        // scales are applied through Bs and Bm
    } else {
        rs0 = sc.get(2 * gi);
        rs1 = sc.get(2 * gi + 1);
    }

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        simd<int8_t, RC * 32> A =
            A2[b].template select<RC * 8, 1>(pair ? (g % 2) * RC * 8 : 0).template bit_cast_view<int8_t>();
        simd<float, RC * NT> d8r =
            d8f[b].template select<RC, RC == 1 ? 1 : 8>(gi).template replicate_vs_w_hs<RC, 1, NT, 0>(0);
        auto Cb = Cf.template select<RC * NT, 1>(b * RC * NT);

        simd<float, RC * NT> z;
        if constexpr (T::plain) {
            z = xmx_term<RC, NT>(B, A, rd);
        } else if constexpr (T::has_min) {
            // the second DPAS (all ones against the activations) is the exact integer sum of the activations
            z = xmx_term<RC, NT>(B, A, rd) - xmx_term<RC, NT>(Ol, A, rm);
        } else if constexpr (T::min16) {
            z = xmx_term<RC, NT>(Bs, A, sc.d) - xmx_term<RC, NT>(Bm, A, sc.dmin);
        } else {
            z = xmx_term<RC, NT>(Bl, A, rs0) + xmx_term<RC, NT>(Bh, A, rs1);
        }
        Cb += z * d8r;
    }
}

// activation of the GLU applied to the gate, uniform across the launch
template <int N> ESIMD_INLINE simd<float, N> xmx_glu_act(const simd<float, N> & gate, const int glu_op) {
    using namespace sycl::ext::intel::esimd;
    if (glu_op == GGML_GLU_OP_SWIGLU) {
        return gate / (1.0f + exp(-gate));
    }
    // GEGLU, the tanh is written with exp
    simd<float, N> a = 0.79788456f * gate * (1.0f + 0.044715f * gate * gate);
    simd<float, N> t = 1.0f - 2.0f / (exp(2.0f * a) + 1.0f);
    return 0.5f * gate * (1.0f + t);
}

// activations come in through 2D block loads, one for the (d, s) pairs of a super-block (s is unused) and one per two
// groups for the quants, the DPAS A operand needs no repacking. Groups with two scales (16 wide) mask the
// weights instead, zeros in B drop the other half of K.
// KS is the most threads that split K for one tile, the launch may use fewer.
// FUSED computes up * act(gate) from the weights vx (up) and vg (gate), reading the activations once.
template <typename HW, typename T, int NC, int KS, bool FUSED, bool HC_SILU = false, int EP_OP = 0>
ESIMD_INLINE void xmx_mul_mat(const void *  vx,
                              const void *  vg,
                              const char *  vy,
                              float *       dst,
                              const int     ncols,
                              const int     nrows,
                              const int     ncv,
                              const int     stride_y_bytes,
                              const int     ldd,
                              const int     glu_op,
                              const int     tile,
                              const int     lid,
                              const int     ks,
                              float *       silu_dst     = nullptr,
                              const float   hc_scale     = 1.0f,
                              const int     view_col_off = 0,
                              const int     view_ne0     = 0,
                              const int     lds          = 0,
                              const bool    write_scale  = true,
                              const float * ep_add       = nullptr,
                              const float   ep_k0        = 0.0f,
                              const float   ep_k1        = 0.0f) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;
    // the weights are the 16-column B operand of one dpas (xmx_term): Xe2's width
    static_assert(HW::dpas_width == XMX_ROWS, "the XMX mat-vec is built for a 16-wide dpas");

    constexpr int  NT    = XMX_ROWS;
    constexpr int  RC    = NC < 8 ? NC : 8;
    constexpr int  NB    = NC / RC;
    constexpr int  N_ACC = FUSED ? 2 : 1;
    constexpr bool pair  = (RC * 32) % 64 == 0;  // a block of RC rows fills whole registers

    constexpr uint32_t slm_red_bytes = (KS > 1) ? (uint32_t) (N_ACC * KS * NC * NT * sizeof(float)) : 0u;
    constexpr uint32_t slm_lut_bytes = (T::slm_lut_kind != 0) ? 1024u : 0u;
    if constexpr (slm_red_bytes + slm_lut_bytes > 0) {
        slm_init<slm_red_bytes + slm_lut_bytes>();
    }
    if constexpr (T::slm_lut_kind == 1) {
        xmx_init_iq4_slm(slm_red_bytes, lid, ks);
        barrier();
    } else if constexpr (T::slm_lut_kind == 2) {
        xmx_init_iq3_xxs_slm(slm_red_bytes, lid, ks);
        barrier();
    }

    const int  bpr  = ncols / QK_K;
    const int  row0 = tile * NT;
    const auto c    = T::make(vx, nrows, bpr, row0);
    const auto cg   = T::make(FUSED ? vg : vx, nrows, bpr, row0);

    simd<uint32_t, NT> rows;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        rows[n] = row0 + n < nrows ? row0 + n : nrows - 1;
    }

    const uint32_t * yq  = (const uint32_t *) vy;
    const uint32_t * yd  = (const uint32_t *) (vy + ncols);
    const unsigned   yqw = ncols - 1;
    const unsigned   ydw = ncols / QK8_1 * sizeof(sycl::half2) - 1;
    const unsigned   yh  = ncv - 1;
    const unsigned   yp  = stride_y_bytes - 1;

    simd<float, NC * NT> Cf  = 0.0f;
    simd<float, NC * NT> Cfg = 0.0f;  // gate, only used when fused
    simd<int8_t, 512>    Bl  = int8_t(0);
    simd<int8_t, 512>    Bh  = int8_t(0);
    simd<int8_t, 512>    Ol  = int8_t(0);
    if constexpr (T::has_min) {
        Ol = int8_t(1);
    }

    for (int sb = lid; sb < bpr; sb += ks) {
        auto                 sc = T::template load_scales<HW>(c, sb, rows);
        typename T::scales_t scg;
        if constexpr (FUSED) {
            scg = T::template load_scales<HW>(cg, sb, rows);
        }

        // d of the 8 groups of the super-block, [column * 8 + group]
        simd<float, 8 * RC> d8f[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            simd<uint32_t, 8 * RC> ds =
                xmx::load_2d<HW, uint32_t, 8, RC, 1, false, false>(yd, ydw, yh, yp, sb * 8, b * RC);
            simd<sycl::half, 16 * RC> dh = ds.template bit_cast_view<sycl::half>();
            d8f[b]                       = convert<float>(simd<sycl::half, 8 * RC>(dh.template select<8 * RC, 2>(0)));
        }

#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const auto         pd = T::template load_part<HW>(c, sb, part);
            typename T::part_t pdg;
            if constexpr (FUSED) {
                pdg = T::template load_part<HW>(cg, sb, part);
            }

            simd<uint32_t, 16 * RC> A2[NB];  // quants of two groups

#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gi = 4 * part + g;
                if constexpr (pair) {
                    if (g % 2 == 0) {
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            A2[b] = xmx::load_2d<HW, uint32_t, 8, RC, 2, false, false>(yq, yqw, yh, yp,
                                                                                       sb * 64 + gi * 8, b * RC);
                        }
                    }
                } else {
#pragma unroll
                    for (int b = 0; b < NB; ++b) {
                        A2[b].template select<RC * 8, 1>(0) = xmx::load_2d<HW, uint32_t, 8, RC, 1, false, false>(
                            yq, yqw, yh, yp, sb * 64 + gi * 8, b * RC);
                    }
                }

                xmx_group<T, NC>(Cf, pd, sc, A2, d8f, Bl, Bh, Ol, g, part, slm_red_bytes);
                if constexpr (FUSED) {
                    xmx_group<T, NC>(Cfg, pdg, scg, A2, d8f, Bl, Bh, Ol, g, part, slm_red_bytes);
                }
            }
        }
    }

    if constexpr (KS > 1) {
        slm_block_store<float, NC * NT>(lid * NC * NT * sizeof(float), Cf);
        if constexpr (FUSED) {
            slm_block_store<float, NC * NT>((KS + lid) * NC * NT * sizeof(float), Cfg);
        }
        barrier();
        if (lid != 0) {
            return;
        }
        Cf  = 0.0f;
        Cfg = 0.0f;
#pragma unroll 4
        for (int j = 0; j < ks; ++j) {
            Cf += slm_block_load<float, NC * NT>(j * NC * NT * sizeof(float));
            if constexpr (FUSED) {
                Cfg += slm_block_load<float, NC * NT>((KS + j) * NC * NT * sizeof(float));
            }
        }
    }

    if constexpr (FUSED) {
        Cf *= xmx_glu_act<NC * NT>(Cfg, glu_op);
    }

    if constexpr (HC_SILU) {
        Cf *= hc_scale;
        if (write_scale) {
            if (row0 + NT <= nrows && ldd % 4 == 0 && (uintptr_t) dst % 16 == 0) {
#pragma unroll
                for (int m = 0; m < NC; ++m) {
                    if (m < ncv) {
                        block_store<float, NT>(dst + (size_t) m * ldd + row0, Cf.template select<NT, 1>(m * NT));
                    }
                }
            } else {
                simd<uint32_t, NT> lane(0, 1);
                simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
                for (int m = 0; m < NC; ++m) {
                    if (m < ncv) {
                        scatter<float, NT>(dst + (size_t) m * ldd + row0, lane * (uint32_t) sizeof(float),
                                           Cf.template select<NT, 1>(m * NT), in_rows);
                    }
                }
            }
        }
        const int v_end = view_col_off + view_ne0;
        if (row0 < v_end && row0 + NT > view_col_off) {
            simd<float, NC * NT> Cs = Cf / (1.0f + exp(-Cf));
            if (row0 >= view_col_off && row0 + NT <= v_end && lds % 4 == 0 && (uintptr_t) silu_dst % 16 == 0) {
                const int s_off = row0 - view_col_off;
#pragma unroll
                for (int m = 0; m < NC; ++m) {
                    if (m < ncv) {
                        block_store<float, NT>(silu_dst + (size_t) m * lds + s_off, Cs.template select<NT, 1>(m * NT));
                    }
                }
            } else {
                simd<int, NT> lane(0, 1);
                simd<int, NT> r_idx = lane + row0;
                simd_mask<NT> mask  = (r_idx >= view_col_off) & (r_idx < v_end);
                simd<uint32_t, NT> byte_offs = convert<uint32_t>(r_idx - view_col_off) * (uint32_t) sizeof(float);
#pragma unroll
                for (int m = 0; m < NC; ++m) {
                    if (m < ncv) {
                        scatter<float, NT>(silu_dst + (size_t) m * lds, byte_offs,
                                           Cs.template select<NT, 1>(m * NT), mask);
                    }
                }
            }
        }
        return;
    }

    if constexpr (EP_OP == 1) {
        // SIGMOID
        Cf = 1.0f / (1.0f + exp(-Cf));
    } else if constexpr (EP_OP == 2) {
        // ADD: Cf += ep_add[m * ldd + row0 .. row0 + NT)
        if (row0 + NT <= nrows && ldd % 4 == 0 && (uintptr_t) ep_add % 16 == 0) {
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                if (NC <= 8 || m < ncv) {
                    Cf.template select<NT, 1>(m * NT) += block_load<float, NT>(ep_add + (size_t) m * ldd + row0);
                }
            }
        } else {
            simd<uint32_t, NT> lane(0, 1);
            simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                if (NC <= 8 || m < ncv) {
                    Cf.template select<NT, 1>(m * NT) +=
                        gather<float, NT>(ep_add + (size_t) m * ldd + row0, lane * (uint32_t) sizeof(float), in_rows);
                }
            }
        }
    } else if constexpr (EP_OP == 3) {
        // scale(ep_k0) -> tanh -> scale(ep_k1) -> relu -> sqr
        constexpr float NEG_2_LOG2E = -2.88539008177792681472f;
        simd<float, NC * NT> z   = Cf * ep_k0;
        simd_mask<NC * NT>   pos = Cf > 0.0f;
        simd_mask<NC * NT>   sat = z >= 10.0f;
        simd<float, NC * NT> arg = 0.0f;
        arg.merge(z * NEG_2_LOG2E, pos & ~sat);
        simd<float, NC * NT> e  = exp2(arg);
        simd<float, NC * NT> th = (1.0f - e) / (1.0f + e);
        th.merge(1.0f, sat);
        simd<float, NC * NT> t = th * ep_k1;
        Cf = 0.0f;
        Cf.merge(t * t, pos);
    }

    if (row0 + NT <= nrows && ldd % 4 == 0 && (uintptr_t) dst % 16 == 0) {
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if (NC <= 8 || m < ncv) {
                block_store<float, NT>(dst + (size_t) m * ldd + row0, Cf.template select<NT, 1>(m * NT));
            }
        }
    } else {
        // tail tile or unaligned output
        simd<uint32_t, NT> lane(0, 1);
        simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if (NC <= 8 || m < ncv) {
                scatter<float, NT>(dst + (size_t) m * ldd + row0, lane * (uint32_t) sizeof(float),
                                   Cf.template select<NT, 1>(m * NT), in_rows);
            }
        }
    }
}

// KS_MAX bounds the threads that split K for one tile, the launch uses as few as keep every thread to the same
// number of super-blocks as the busiest one
template <typename HW, typename T, int NC, int KS_MAX, bool FUSED>
static void xmx_mul_mat_launch_ks(const void *    vx,
                                  const void *    vg,
                                  const char *    vy,
                                  float *         dst,
                                  const int       ncols,
                                  const int       nrows,
                                  const int       ncv,
                                  const int       stride_y_bytes,
                                  const int       ldd,
                                  const int       glu_op,
                                  dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t n_tiles = (nrows + XMX_ROWS - 1) / XMX_ROWS;
    const int    bpr     = ncols / QK_K;
    const int    rounds  = (bpr + KS_MAX - 1) / KS_MAX;
    const int    ks      = (bpr + rounds - 1) / rounds;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tiles * ks), sycl::range<1>(ks)),
                         sycl::ext::oneapi::experimental::properties{
                             sycl::ext::intel::experimental::grf_size<xmx_grf<T, NC, FUSED>()> },
                         [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                             xmx_mul_mat<HW, T, NC, KS_MAX, FUSED>(vx, vg, vy, dst, ncols, nrows, ncv, stride_y_bytes,
                                                                   ldd, glu_op, (int) it.get_group(0),
                                                                   (int) it.get_local_id(0), ks);
                         });
    });
}

template <typename HW, typename T, int NC, bool FUSED>
static void xmx_mul_mat_launch(const void *    vx,
                               const void *    vg,
                               const char *    vy,
                               float *         dst,
                               const int       ncols,
                               const int       nrows,
                               const int       ncv,
                               const int       stride_y_bytes,
                               const int       ldd,
                               const int       glu_op,
                               dpct::queue_ptr stream) {
    // the fused kernel keeps two sets of accumulators in shared memory, half the threads for the same size
    constexpr int ks_max = xmx_n_split<NC>() / (FUSED ? 2 : 1);
    xmx_mul_mat_launch_ks<HW, T, NC, ks_max, FUSED>(vx, vg, vy, dst, ncols, nrows, ncv, stride_y_bytes, ldd, glu_op,
                                                    stream);
}

// FUSED: vx and vg are the up and gate weights, dst gets up * act(gate) with glu_op a ggml_glu_op. HW: the
// architecture built for; the kernel exists for Xe2 (16-wide dpas, 2D block loads) only.
template <typename T, bool FUSED = false, typename HW = ggml_sycl_xmx::xe2>
static void xmx_mul_mat_ncols(const void *    vx,
                              const void *    vg,
                              const char *    vy,
                              float *         dst,
                              const int       ncols,
                              const int       nrows,
                              const int       ncols_dst,
                              const int       stride_y_bytes,
                              const int       ldd,
                              const int       glu_op,
                              dpct::queue_ptr stream) {
    constexpr int chunk_max = FUSED ? XMX_FUSED_CHUNK : XMX_CHUNK;
    for (int c0 = 0; c0 < ncols_dst; c0 += chunk_max) {
        const int    n  = std::min(chunk_max, ncols_dst - c0);
        const char * y  = vy + (size_t) c0 * stride_y_bytes;
        float *      d  = dst + (size_t) c0 * ldd;
        const int    nc = n > 32 ? 64 : (n > 16 ? 32 : (n > 8 ? 16 : n));
        switch (nc) {
#define XMX_CASE(N)                                                                                              \
    case N:                                                                                                      \
        xmx_mul_mat_launch<HW, T, N, FUSED>(vx, vg, y, d, ncols, nrows, n, stride_y_bytes, ldd, glu_op, stream); \
        break
            XMX_CASE(1);
            XMX_CASE(2);
            XMX_CASE(3);
            XMX_CASE(4);
            XMX_CASE(5);
            XMX_CASE(6);
            XMX_CASE(7);
            XMX_CASE(8);
#undef XMX_CASE
            // short row variants are for tests, not built for the wide tiles
#define XMX_CASE_WIDE(N)                                                                                             \
    case N:                                                                                                          \
        if constexpr (!T::short_rows && (!FUSED || N <= XMX_FUSED_CHUNK)) {                                          \
            xmx_mul_mat_launch<HW, T, N, FUSED>(vx, vg, y, d, ncols, nrows, n, stride_y_bytes, ldd, glu_op, stream); \
        }                                                                                                            \
        break
            XMX_CASE_WIDE(16);
            XMX_CASE_WIDE(32);
            XMX_CASE_WIDE(64);
#undef XMX_CASE_WIDE
            default:
                GGML_ABORT("unsupported ncols_dst=%d for XMX MMV", n);
        }
    }
}


template <typename HW, typename T, int NC>
static void xmx_mul_mat_qkv_concat3_launch(
        const void * vx0, const void * vx1, const void * vx2,
        const char * vy, float * dst,
        const int ncols, const int nrows0, const int nrows1, const int nrows2,
        const int ncv, const int stride_y_bytes, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    GGML_ASSERT((nrows0 % XMX_ROWS) == 0 && (nrows1 % XMX_ROWS) == 0);
    constexpr int ks_max = xmx_n_split<NC>();
    const int nt0 = nrows0 / XMX_ROWS;
    const int nt1 = nrows1 / XMX_ROWS;
    const int nt2 = (nrows2 + XMX_ROWS - 1) / XMX_ROWS;
    const size_t n_tiles = (size_t) (nt0 + nt1 + nt2);
    const int ldd    = nrows0 + nrows1 + nrows2;
    const int bpr    = ncols / QK_K;
    const int rounds = (bpr + ks_max - 1) / ks_max;
    const int ks     = (bpr + rounds - 1) / rounds;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tiles * ks), sycl::range<1>(ks)),
                         sycl::ext::oneapi::experimental::properties{
                             sycl::ext::intel::experimental::grf_size<xmx_grf<T, NC, false>()> },
                         [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                             const int wg = (int) it.get_group(0);
                             const void * vx;
                             float * d;
                             int nr;
                             int tile;
                             if (wg < nt0) {
                                 vx = vx0; d = dst; nr = nrows0; tile = wg;
                             } else if (wg < nt0 + nt1) {
                                 vx = vx1; d = dst + nrows0; nr = nrows1; tile = wg - nt0;
                             } else {
                                 vx = vx2; d = dst + nrows0 + nrows1; nr = nrows2; tile = wg - nt0 - nt1;
                             }
                             xmx_mul_mat<HW, T, NC, ks_max, false, false, 0>(
                                 vx, nullptr, vy, d, ncols, nr, ncv, stride_y_bytes, ldd, 0,
                                 tile, (int) it.get_local_id(0), ks);
                         });
    });
}

template <typename T, typename HW = ggml_sycl_xmx::xe2>
static void xmx_mul_mat_qkv_concat3_ncols(
        const void * vx0, const void * vx1, const void * vx2,
        const char * vy, float * dst,
        const int ncols, const int nrows0, const int nrows1, const int nrows2,
        const int ncols_dst, const int stride_y_bytes, dpct::queue_ptr stream) {
    const int ldd = nrows0 + nrows1 + nrows2;
    for (int c0 = 0; c0 < ncols_dst; c0 += XMX_CHUNK) {
        const int    n  = std::min(XMX_CHUNK, ncols_dst - c0);
        const char * y  = vy + (size_t) c0 * stride_y_bytes;
        float *      d  = dst + (size_t) c0 * ldd;
        const int    nc = n > 32 ? 64 : (n > 16 ? 32 : (n > 8 ? 16 : n));
        switch (nc) {
#define XMX_QKV_CASE(N) \
    case N: xmx_mul_mat_qkv_concat3_launch<HW, T, N>(vx0, vx1, vx2, y, d, ncols, nrows0, nrows1, nrows2, n, stride_y_bytes, stream); break
            XMX_QKV_CASE(1); XMX_QKV_CASE(2); XMX_QKV_CASE(3); XMX_QKV_CASE(4);
            XMX_QKV_CASE(5); XMX_QKV_CASE(6); XMX_QKV_CASE(7); XMX_QKV_CASE(8);
            XMX_QKV_CASE(16); XMX_QKV_CASE(32); XMX_QKV_CASE(64);
#undef XMX_QKV_CASE
            default:
                GGML_ABORT("unsupported ncols_dst=%d for XMX QKV concat3", n);
        }
    }
}

template <typename HW, typename T, int NC>
static void xmx_mul_mat_multi_launch(
        const void * vx0, const void * vx1, const void * vx2, const void * vx3,
        const char * vy,
        float * dst0, float * dst1, float * dst2, float * dst3,
        const int ncols,
        const int nrows0, const int nrows1, const int nrows2, const int nrows3,
        const int ldd0, const int ldd1, const int ldd2, const int ldd3,
        const int ncv, const int stride_y_bytes, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr int ks_max = xmx_n_split<NC>();
    const int nt0 = (nrows0 + XMX_ROWS - 1) / XMX_ROWS;
    const int nt1 = (nrows1 + XMX_ROWS - 1) / XMX_ROWS;
    const int nt2 = nrows2 > 0 ? (nrows2 + XMX_ROWS - 1) / XMX_ROWS : 0;
    const int nt3 = nrows3 > 0 ? (nrows3 + XMX_ROWS - 1) / XMX_ROWS : 0;
    const size_t n_tiles = (size_t) (nt0 + nt1 + nt2 + nt3);
    const int bpr    = ncols / QK_K;
    const int rounds = (bpr + ks_max - 1) / ks_max;
    const int ks     = (bpr + rounds - 1) / rounds;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tiles * ks), sycl::range<1>(ks)),
                         sycl::ext::oneapi::experimental::properties{
                             sycl::ext::intel::experimental::grf_size<xmx_grf<T, NC, false>()> },
                         [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                             const int wg = (int) it.get_group(0);
                             const void * vx;
                             float * d;
                             int nr;
                             int ldd;
                             int tile;
                             if (wg < nt0) {
                                 vx = vx0; d = dst0; nr = nrows0; ldd = ldd0; tile = wg;
                             } else if (wg < nt0 + nt1) {
                                 vx = vx1; d = dst1; nr = nrows1; ldd = ldd1; tile = wg - nt0;
                             } else if (wg < nt0 + nt1 + nt2) {
                                 vx = vx2; d = dst2; nr = nrows2; ldd = ldd2; tile = wg - nt0 - nt1;
                             } else {
                                 vx = vx3; d = dst3; nr = nrows3; ldd = ldd3; tile = wg - nt0 - nt1 - nt2;
                             }
                             xmx_mul_mat<HW, T, NC, ks_max, false, false, 0>(
                                 vx, nullptr, vy, d, ncols, nr, ncv, stride_y_bytes, ldd, 0,
                                 tile, (int) it.get_local_id(0), ks);
                         });
    });
}

template <typename T, typename HW = ggml_sycl_xmx::xe2>
static void xmx_mul_mat_multi_ncols(
        const void * vx0, const void * vx1, const void * vx2, const void * vx3,
        const char * vy,
        float * dst0, float * dst1, float * dst2, float * dst3,
        const int ncols,
        const int nrows0, const int nrows1, const int nrows2, const int nrows3,
        const int ldd0, const int ldd1, const int ldd2, const int ldd3,
        const int ncols_dst, const int stride_y_bytes, dpct::queue_ptr stream) {
    for (int c0 = 0; c0 < ncols_dst; c0 += XMX_CHUNK) {
        const int    n  = std::min(XMX_CHUNK, ncols_dst - c0);
        const char * y  = vy + (size_t) c0 * stride_y_bytes;
        float *      d0 = dst0 + (size_t) c0 * ldd0;
        float *      d1 = dst1 + (size_t) c0 * ldd1;
        float *      d2 = dst2 ? (dst2 + (size_t) c0 * ldd2) : nullptr;
        float *      d3 = dst3 ? (dst3 + (size_t) c0 * ldd3) : nullptr;
        const int    nc = n > 32 ? 64 : (n > 16 ? 32 : (n > 8 ? 16 : n));
        switch (nc) {
#define XMX_MULTI_CASE(N)     case N: xmx_mul_mat_multi_launch<HW, T, N>(vx0, vx1, vx2, vx3, y, d0, d1, d2, d3, ncols, nrows0, nrows1, nrows2, nrows3, ldd0, ldd1, ldd2, ldd3, n, stride_y_bytes, stream); break
            XMX_MULTI_CASE(1); XMX_MULTI_CASE(2); XMX_MULTI_CASE(3); XMX_MULTI_CASE(4);
            XMX_MULTI_CASE(5); XMX_MULTI_CASE(6); XMX_MULTI_CASE(7); XMX_MULTI_CASE(8);
            XMX_MULTI_CASE(16); XMX_MULTI_CASE(32); XMX_MULTI_CASE(64);
#undef XMX_MULTI_CASE
            default:
                GGML_ABORT("unsupported ncols_dst=%d for XMX multi", n);
        }
    }
}

template <typename HW, typename T, int NC, int EP_OP>
static void xmx_mul_mat_epilogue_launch(
        const void * vx, const char * vy, float * dst,
        const float * ep_add, const float ep_k0, const float ep_k1,
        const int ncols, const int nrows, const int ncv,
        const int stride_y_bytes, const int ldd, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr int ks_max = xmx_n_split<NC>();
    const size_t n_tiles = (nrows + XMX_ROWS - 1) / XMX_ROWS;
    const int    bpr     = ncols / QK_K;
    const int    rounds  = (bpr + ks_max - 1) / ks_max;
    const int    ks      = (bpr + rounds - 1) / rounds;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tiles * ks), sycl::range<1>(ks)),
                         sycl::ext::oneapi::experimental::properties{
                             sycl::ext::intel::experimental::grf_size<xmx_grf<T, NC, false>()> },
                         [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                             xmx_mul_mat<HW, T, NC, ks_max, false, false, EP_OP>(
                                 vx, nullptr, vy, dst, ncols, nrows, ncv, stride_y_bytes, ldd, 0,
                                 (int) it.get_group(0), (int) it.get_local_id(0), ks,
                                 nullptr, 1.0f, 0, 0, 0, false, ep_add, ep_k0, ep_k1);
                         });
    });
}

template <typename T, int EP_OP, typename HW = ggml_sycl_xmx::xe2>
static void xmx_mul_mat_epilogue_ncols(
        const void * vx, const char * vy, float * dst,
        const float * ep_add, const float ep_k0, const float ep_k1,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_y_bytes, const int ldd, dpct::queue_ptr stream) {
    for (int c0 = 0; c0 < ncols_dst; c0 += XMX_CHUNK) {
        const int     n  = std::min(XMX_CHUNK, ncols_dst - c0);
        const char *  y  = vy + (size_t) c0 * stride_y_bytes;
        float *       d  = dst + (size_t) c0 * ldd;
        const float * ea = ep_add ? (ep_add + (size_t) c0 * ldd) : nullptr;
        const int     nc = n > 32 ? 64 : (n > 16 ? 32 : (n > 8 ? 16 : n));
        switch (nc) {
#define XMX_EP_CASE(N) \
    case N: xmx_mul_mat_epilogue_launch<HW, T, N, EP_OP>(vx, y, d, ea, ep_k0, ep_k1, ncols, nrows, n, stride_y_bytes, ldd, stream); break
            XMX_EP_CASE(1); XMX_EP_CASE(2); XMX_EP_CASE(3); XMX_EP_CASE(4);
            XMX_EP_CASE(5); XMX_EP_CASE(6); XMX_EP_CASE(7); XMX_EP_CASE(8);
#undef XMX_EP_CASE
#define XMX_EP_CASE_WIDE(N) \
    case N: if constexpr (!T::short_rows) { xmx_mul_mat_epilogue_launch<HW, T, N, EP_OP>(vx, y, d, ea, ep_k0, ep_k1, ncols, nrows, n, stride_y_bytes, ldd, stream); } break
            XMX_EP_CASE_WIDE(16); XMX_EP_CASE_WIDE(32); XMX_EP_CASE_WIDE(64);
#undef XMX_EP_CASE_WIDE
            default:
                GGML_ABORT("unsupported ncols_dst=%d for XMX epilogue", n);
        }
    }
}

template <typename T, int NC>
static void xmx_mul_mat_hc_silu_launch(
        const void * vx, const char * vy, float * scale_dst, float * silu_dst,
        const int ncols, const int nrows, const int ncv,
        const int stride_y_bytes, const int ldd, const int lds,
        const float hc_scale, const int view_col_off, const int view_ne0, const bool write_scale,
        dpct::queue_ptr stream) {
    constexpr int ks_max = xmx_n_split<NC>();
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t n_tiles = (nrows + XMX_ROWS - 1) / XMX_ROWS;
    const int    bpr     = ncols / QK_K;
    const int    rounds  = (bpr + ks_max - 1) / ks_max;
    const int    ks      = (bpr + rounds - 1) / rounds;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(n_tiles * ks), sycl::range<1>(ks)),
                         sycl::ext::oneapi::experimental::properties{
                             sycl::ext::intel::experimental::grf_size<xmx_grf<T, NC, false>()> },
                         [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                             xmx_mul_mat<ggml_sycl_xmx::xe2, T, NC, ks_max, false, true>(
                                 vx, nullptr, vy, scale_dst, ncols, nrows, ncv, stride_y_bytes, ldd, 0,
                                 (int) it.get_group(0), (int) it.get_local_id(0), ks,
                                 silu_dst, hc_scale, view_col_off, view_ne0, lds, write_scale);
                         });
    });
}

template <typename T>
static void xmx_mul_mat_hc_silu_ncols(
        const void * vx, const char * vy, float * scale_dst, float * silu_dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_y_bytes, const int ldd, const int lds,
        const float hc_scale, const int view_col_off, const int view_ne0, const bool write_scale,
        dpct::queue_ptr stream) {
    constexpr int chunk_max = 16;
    for (int c0 = 0; c0 < ncols_dst; c0 += chunk_max) {
        const int    n  = std::min(chunk_max, ncols_dst - c0);
        const char * y  = vy + (size_t) c0 * stride_y_bytes;
        float *      d  = scale_dst ? (scale_dst + (size_t) c0 * ldd) : nullptr;
        float *      sd = silu_dst + (size_t) c0 * lds;
        const int    nc = (n > 8) ? 16 : (n <= 2 ? 2 : (n == 5 ? 6 : (n == 7 ? 8 : n)));
        switch (nc) {
            case 2:  xmx_mul_mat_hc_silu_launch<T, 2>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
            case 3:  xmx_mul_mat_hc_silu_launch<T, 3>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
            case 4:  xmx_mul_mat_hc_silu_launch<T, 4>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
            case 6:  xmx_mul_mat_hc_silu_launch<T, 6>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
            case 8:  xmx_mul_mat_hc_silu_launch<T, 8>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
            default: xmx_mul_mat_hc_silu_launch<T, 16>(vx, y, d, sd, ncols, nrows, n, stride_y_bytes, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
        }
    }
}

// Native INT8 Xe2 XMX DPAS prefill kernel for narrow-M (nrows <= 512) Q8_0 hc_down_inject + scale + SiLU (T > 32).
// Each WG covers all M rows x BN=16 tokens (WG = 2 * ceil(M/16) threads = 34 for M=260), quantizing 16x256 F32 activations
// on the fly into 4.5 KiB SLM (int8 + block scales). Reads F32 vy ONCE across the GPU, runs native int8 DPAS directly on
// reordered Q8_0 weights with ZERO weight dequant ALU, and eliminates to_fp16(src1), to_fp16(src0), oneDNN, SCALE, and SILU.
static void xmx_mul_mat_q8_0_int8_hc_silu_prefill_launch(
        const void * vx, const float * vy, float * scale_dst, float * silu_dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int ldd, const int lds,
        const float hc_scale, const int view_col_off, const int view_ne0, const bool write_scale,
        dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = ggml_sycl_xmx::esimd;

    constexpr int NT = XMX_ROWS; // 16
    constexpr int RC = 8;
    constexpr int BN = 16;       // 2 x 8 token columns per WG
    GGML_ASSERT(ncols % QK_K == 0);
    const int    n_mtiles     = (nrows + NT - 1) / NT;
    const int    wg_size      = 2 * n_mtiles; // 34 for M=260, 32 for M=256 (<= 64 for M<=512)
    const size_t n_col_groups = (size_t) ((ncols_dst + BN - 1) / BN);
    const int    bpr          = ncols / QK_K;

    const int8_t *     qs = (const int8_t *) vx;
    const sycl::half * dh = (const sycl::half *) (qs + (size_t) nrows * ncols);
    const unsigned     pq = (unsigned) ncols - 1u;
    const unsigned     pd = (unsigned) ((ncols / 32) * 2) - 1u;
    const unsigned     hm = (unsigned) nrows - 1u;

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_col_groups * (size_t) wg_size), sycl::range<1>((size_t) wg_size)),
            sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> },
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                // SLM_A:  [2 n_half][8 g][8 cols][32 int8] = 4096 B (contiguous 256B slm_block_load per DPAS)
                // SLM_DY: [2 n_half][8 g][8 cols] f32      =  512 B
                constexpr uint32_t SLM_DY = 4096u;
                slm_init<4608u>();

                const int cg       = (int) it.get_group(0);
                const int lid      = (int) it.get_local_id(0);
                const int c0       = cg * BN;
                const int ncv      = ((ncols_dst - c0) < BN) ? (ncols_dst - c0) : BN;
                const int n_half   = (lid >= n_mtiles) ? 1 : 0;
                const int m_tile   = lid - n_half * n_mtiles;
                const int row0     = m_tile * NT;

                simd<float, RC * NT> Cf = 0.0f;

                for (int sb = 0; sb < bpr; ++sb) {
                    // Cooperatively quantize BN=16 x 8 blocks (= 128 blocks of 32 F32) -> int8 + d_y in SLM
                    for (int blk_i = lid; blk_i < 128; blk_i += wg_size) {
                        const int c_local = blk_i >> 3;
                        const int g       = blk_i & 7;
                        const int col     = c0 + ((c_local < ncv) ? c_local : (ncv - 1));
                        const int nh      = c_local >> 3;
                        const int c8      = c_local & 7;

                        simd<float, 32> yf = block_load<float, 32>(
                            vy + (size_t) col * ncols + (size_t) (sb * QK_K + g * 32));
                        const float amax = sycl::ext::intel::esimd::hmax<float>(sycl::ext::intel::esimd::abs(yf));
                        const float d_y  = amax * (1.0f / 127.0f);
                        const float id_y = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                        simd<float, 32> yr = sycl::ext::intel::esimd::rnde<float>(simd<float, 32>(yf * id_y));
                        yr = sycl::ext::intel::esimd::max<float>(sycl::ext::intel::esimd::min<float>(yr, 127.0f), -127.0f);
                        simd<int8_t, 32> yq = convert<int8_t>(convert<int32_t>(yr));

                        const uint32_t idx = (uint32_t) ((nh * 8 + g) * 8 + c8);
                        slm_block_store<int8_t, 32>(idx * 32u, yq);
                        slm_scalar_store<float>(SLM_DY + idx * 4u, d_y);
                    }
                    barrier();

                    simd<uint32_t, 64> du = load_2d<uint32_t, 4, NT, 1, true, false>(
                        (const uint32_t *) dh, pd, hm, pd, sb * 4, row0);
                    simd<sycl::half, 128> dhv = du.template bit_cast_view<sycl::half>();
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int blk = sb * 8 + g;
                        simd<sycl::half, NT> sc_h = dhv.template select<NT, 2>((g >> 1) * 32 + (g & 1));
                        simd<float, NT>      sc_f = convert<float>(sc_h);

                        simd<uint32_t, 128> qu = load_2d<uint32_t, 8, NT, 1, true, false>(
                            (const uint32_t *) qs, pq, hm, pq, blk * 8, row0);
                        simd<int8_t, 512> qb = qu.template bit_cast_view<int8_t>();

                        const uint32_t    g_slot = (uint32_t) (n_half * 8 + g);
                        simd<int8_t, 256> qa     = slm_block_load<int8_t, 256>(g_slot * 256u);
                        simd<float, 8>    dy     = slm_block_load<float, 8>(SLM_DY + g_slot * 32u);

                        simd<int, RC * NT> Ci = xmx::dpas<8, RC, int>(qb, qa);
#pragma unroll
                        for (int c = 0; c < RC; ++c) {
                            Cf.template select<NT, 1>(c * NT) +=
                                convert<float>(simd<int, NT>(Ci.template select<NT, 1>(c * NT))) * (sc_f * (float) dy[c]);
                        }
                    }
                    barrier();
                }

                const int col_off = c0 + n_half * RC;
                const int rem     = ncv - n_half * RC;
                if (rem <= 0) {
                    return;
                }
                const int rem_clamped = (rem < RC) ? rem : RC;

                Cf *= hc_scale;
                if (write_scale) {
                    if (row0 + NT <= nrows && ldd % 4 == 0 && (uintptr_t) scale_dst % 16 == 0) {
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < rem_clamped) {
                                block_store<float, NT>(scale_dst + (size_t) (col_off + m) * ldd + row0,
                                                       Cf.template select<NT, 1>(m * NT));
                            }
                        }
                    } else {
                        simd<uint32_t, NT> lane(0, 1);
                        simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < rem_clamped) {
                                scatter<float, NT>(scale_dst + (size_t) (col_off + m) * ldd + row0,
                                                   lane * (uint32_t) sizeof(float),
                                                   Cf.template select<NT, 1>(m * NT), in_rows);
                            }
                        }
                    }
                }
                const int v_end = view_col_off + view_ne0;
                if (row0 < v_end && row0 + NT > view_col_off) {
                    simd<float, RC * NT> Cs = Cf / (1.0f + exp(-Cf));
                    if (row0 >= view_col_off && row0 + NT <= v_end && lds % 4 == 0 && (uintptr_t) silu_dst % 16 == 0) {
                        const int s_off = row0 - view_col_off;
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < rem_clamped) {
                                block_store<float, NT>(silu_dst + (size_t) (col_off + m) * lds + s_off,
                                                       Cs.template select<NT, 1>(m * NT));
                            }
                        }
                    } else {
                        simd<int, NT>      lane(0, 1);
                        simd<int, NT>      r_idx     = lane + row0;
                        simd_mask<NT>      mask      = (r_idx >= view_col_off) & (r_idx < v_end);
                        simd<uint32_t, NT> byte_offs = convert<uint32_t>(r_idx - view_col_off) * (uint32_t) sizeof(float);
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < rem_clamped) {
                                scatter<float, NT>(silu_dst + (size_t) (col_off + m) * lds, byte_offs,
                                                   Cs.template select<NT, 1>(m * NT), mask);
                            }
                        }
                    }
                }
            });
    });
}

#ifdef GGML_SYCL_HAS_BF16
// Direct F32->BF16 Xe2 XMX DPAS for narrow-M Q8_0 hc_down_inject + scale + SiLU (zero quantize_row_q8_1 launch).
template <int RC>
static void xmx_mul_mat_q8_0_bf16_hc_silu_launch(
        const void * vx, const float * vy, float * scale_dst, float * silu_dst,
        const int ncols, const int nrows, const int ncv,
        const int ldd, const int lds,
        const float hc_scale, const int view_col_off, const int view_ne0, const bool write_scale,
        dpct::queue_ptr stream) {
    using namespace sycl::ext::intel::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using bf16 = sycl::ext::oneapi::bfloat16;

    constexpr int NT     = XMX_ROWS; // 16
    constexpr int KS_MAX = 32;
    GGML_ASSERT(ncols % QK_K == 0);
    const size_t   n_tiles = (nrows + NT - 1) / NT;
    const int      bpr     = ncols / QK_K;
    int ks = 1;
    while (ks * 2 <= KS_MAX && ks * 2 <= bpr) {
        ks *= 2;
    }
    const int8_t *     qs = (const int8_t *) vx;
    const sycl::half * dh = (const sycl::half *) (qs + (size_t) nrows * ncols);
    const unsigned     pq = (unsigned) ncols - 1u;
    const unsigned     pd = (unsigned) ((ncols / 32) * 2) - 1u;
    const unsigned     hm = (unsigned) nrows - 1u;

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_tiles * (size_t) ks), sycl::range<1>((size_t) ks)),
            sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<128> },
            [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
                constexpr uint32_t slm_bytes = (uint32_t) (KS_MAX * RC * NT * sizeof(float));
                slm_init<slm_bytes>();

                const int tile = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int row0 = tile * NT;

                simd<float, RC * NT> Cf = 0.0f;
                for (int sb = lid; sb < bpr; sb += ks) {
                    simd<uint32_t, 64> du = load_2d<uint32_t, 4, NT, 1, true, false>(
                        (const uint32_t *) dh, pd, hm, pd, sb * 4, row0);
                    simd<sycl::half, 128> dhv = du.template bit_cast_view<sycl::half>();
#pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int blk = sb * 8 + g;
                        simd<sycl::half, NT> sc_h = dhv.template select<NT, 2>((g >> 1) * 32 + (g & 1));
                        simd<float, NT>      sc_f = convert<float>(sc_h);

                        simd<uint32_t, 128> qu = load_2d<uint32_t, 8, NT, 1, true, false>(
                            (const uint32_t *) qs, pq, hm, pq, blk * 8, row0);
                        simd<int8_t, 512> qb = qu.template bit_cast_view<int8_t>();

                        simd<float, RC * NT> Ctmp = 0.0f;
#pragma unroll
                        for (int half_k = 0; half_k < 2; ++half_k) {
                            simd<bf16, 256> B;
#pragma unroll
                            for (int dw = 0; dw < 4; ++dw) {
                                simd<int8_t, 64>   q64   = qb.template select<64, 1>((half_k * 4 + dw) * 64);
                                simd<bf16, 64>     qbf   = convert<bf16>(convert<float>(q64));
                                simd<uint32_t, 32> qbf32 = qbf.template bit_cast_view<uint32_t>();
                                B.template bit_cast_view<uint32_t>().template select<16, 1>((2 * dw + 0) * 16) = qbf32.template select<16, 2>(0);
                                B.template bit_cast_view<uint32_t>().template select<16, 1>((2 * dw + 1) * 16) = qbf32.template select<16, 2>(1);
                            }
                            simd<float, RC * 16> af;
#pragma unroll
                            for (int c = 0; c < RC; ++c) {
                                const int col = (c < ncv) ? c : (ncv - 1);
                                af.template select<16, 1>(c * 16) = block_load<float, 16>(vy + (size_t) col * ncols + (size_t) (blk * 32 + half_k * 16));
                            }
                            Ctmp = xmx::dpas<8, RC, float, float>(Ctmp, B, convert<bf16>(af));
                        }
#pragma unroll
                        for (int c = 0; c < RC; ++c) {
                            Cf.template select<NT, 1>(c * NT) += Ctmp.template select<NT, 1>(c * NT) * sc_f;
                        }
                    }
                }

                if (ks > 1) {
                    const uint32_t stride_b = (uint32_t) (RC * NT * sizeof(float));
                    const uint32_t base0    = (uint32_t) lid * stride_b;
#pragma unroll
                    for (int c = 0; c < RC; ++c) {
                        slm_block_store<float, NT>(base0 + (uint32_t) (c * NT * sizeof(float)), Cf.template select<NT, 1>(c * NT));
                    }
                    barrier();
                    for (int step = ks >> 1; step > 0; step >>= 1) {
                        if (lid < step) {
                            const uint32_t bp = (uint32_t) (lid + step) * stride_b;
#pragma unroll
                            for (int c = 0; c < RC; ++c) {
                                Cf.template select<NT, 1>(c * NT) += slm_block_load<float, NT>(bp + (uint32_t) (c * NT * sizeof(float)));
                            }
                            if (step > 1) {
#pragma unroll
                                for (int c = 0; c < RC; ++c) {
                                    slm_block_store<float, NT>(base0 + (uint32_t) (c * NT * sizeof(float)), Cf.template select<NT, 1>(c * NT));
                                }
                            }
                        }
                        if (step > 1) {
                            barrier();
                        }
                    }
                    if (lid != 0) {
                        return;
                    }
                }

                Cf *= hc_scale;
                if (write_scale) {
                    if (row0 + NT <= nrows && ldd % 4 == 0 && (uintptr_t) scale_dst % 16 == 0) {
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < ncv) {
                                block_store<float, NT>(scale_dst + (size_t) m * ldd + row0, Cf.template select<NT, 1>(m * NT));
                            }
                        }
                    } else {
                        simd<uint32_t, NT> lane(0, 1);
                        simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < ncv) {
                                scatter<float, NT>(scale_dst + (size_t) m * ldd + row0, lane * (uint32_t) sizeof(float),
                                                   Cf.template select<NT, 1>(m * NT), in_rows);
                            }
                        }
                    }
                }
                const int v_end = view_col_off + view_ne0;
                if (row0 < v_end && row0 + NT > view_col_off) {
                    simd<float, RC * NT> Cs = Cf / (1.0f + exp(-Cf));
                    if (row0 >= view_col_off && row0 + NT <= v_end && lds % 4 == 0 && (uintptr_t) silu_dst % 16 == 0) {
                        const int s_off = row0 - view_col_off;
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < ncv) {
                                block_store<float, NT>(silu_dst + (size_t) m * lds + s_off, Cs.template select<NT, 1>(m * NT));
                            }
                        }
                    } else {
                        simd<int, NT>      lane(0, 1);
                        simd<int, NT>      r_idx     = lane + row0;
                        simd_mask<NT>      mask      = (r_idx >= view_col_off) & (r_idx < v_end);
                        simd<uint32_t, NT> byte_offs = convert<uint32_t>(r_idx - view_col_off) * (uint32_t) sizeof(float);
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            if (m < ncv) {
                                scatter<float, NT>(silu_dst + (size_t) m * lds, byte_offs,
                                                   Cs.template select<NT, 1>(m * NT), mask);
                            }
                        }
                    }
                }
            });
    });
}

static void xmx_mul_mat_q8_0_bf16_hc_silu_ncols(
        const void * vx, const float * vy, float * scale_dst, float * silu_dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int ldd, const int lds,
        const float hc_scale, const int view_col_off, const int view_ne0, const bool write_scale,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 2: xmx_mul_mat_q8_0_bf16_hc_silu_launch<2>(vx, vy, scale_dst, silu_dst, ncols, nrows, ncols_dst, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
        case 3: xmx_mul_mat_q8_0_bf16_hc_silu_launch<3>(vx, vy, scale_dst, silu_dst, ncols, nrows, ncols_dst, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
        case 4: xmx_mul_mat_q8_0_bf16_hc_silu_launch<4>(vx, vy, scale_dst, silu_dst, ncols, nrows, ncols_dst, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
        case 5:
        case 6: xmx_mul_mat_q8_0_bf16_hc_silu_launch<6>(vx, vy, scale_dst, silu_dst, ncols, nrows, ncols_dst, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
        default: xmx_mul_mat_q8_0_bf16_hc_silu_launch<8>(vx, vy, scale_dst, silu_dst, ncols, nrows, ncols_dst, ldd, lds, hc_scale, view_col_off, view_ne0, write_scale, stream); break;
    }
}
#endif

// MoE (MUL_MAT_ID) XMX DPAS launcher: reuses xmx_mul_mat<T, 1, ks_max, FUSED> across (tile, slot, tok).
// FUSED=true computes up (vx_base) * act(gate (vg_base)) with glu_op in a single pass.
template <typename T, int KS_MAX, bool FUSED>
ESIMD_INLINE void xmx_mul_mat_id_body(const void *    vx_base,
                                      const void *    vg_base,
                                      const char *    vy_base,
                                      const int32_t * ids_dev,
                                      float *         dst_base,
                                      const int       ncols,
                                      const int       nrows,
                                      const size_t    expert_weight_stride,
                                      const size_t    ids_token_stride,
                                      const size_t    dst_row_stride,
                                      const size_t    dst_token_stride,
                                      const size_t    src1_row_stride,
                                      const size_t    src1_token_stride,
                                      const int       stride_y_bytes,
                                      const int       glu_op,
                                      const int       tile,
                                      const int       lid,
                                      const int       ks,
                                      const int       slot,
                                      const int       tok) {
    using namespace sycl::ext::intel::esimd;
    const int32_t i02      = *(const int32_t *) ((const char *) ids_dev + (size_t) tok * ids_token_stride + (size_t) slot * sizeof(int32_t));
    float *       dst_slot = (float *) ((char *) dst_base + (size_t) tok * dst_token_stride + (size_t) slot * dst_row_stride);
    if (i02 < 0) {
        if (lid == 0) {
            const int row0 = tile * XMX_ROWS;
            if (row0 + XMX_ROWS <= nrows && (uintptr_t) dst_slot % 16 == 0) {
                block_store<float, XMX_ROWS>(dst_slot + row0, simd<float, XMX_ROWS>(0.0f));
            } else {
                simd<uint32_t, XMX_ROWS> lane(0, 1);
                scatter<float, XMX_ROWS>(dst_slot + row0, lane * (uint32_t) sizeof(float),
                                         simd<float, XMX_ROWS>(0.0f), (lane + row0) < (uint32_t) nrows);
            }
        }
        return;
    }
    const void * vx_e = (const char *) vx_base + (size_t) i02 * expert_weight_stride;
    const void * vg_e = FUSED ? ((const char *) vg_base + (size_t) i02 * expert_weight_stride) : vx_e;
    const char * y_e  = vy_base + (size_t) tok * src1_token_stride + (size_t) slot * src1_row_stride;
    xmx_mul_mat<ggml_sycl_xmx::xe2, T, 1, KS_MAX, FUSED>(vx_e, vg_e, y_e, dst_slot, ncols, nrows, 1,
                                     stride_y_bytes, nrows, glu_op, tile, lid, ks);
}

template <typename T, bool FUSED = false>
static void xmx_mul_mat_id_launch(const void *    vx_base,
                                  const void *    vg_base,
                                  const char *    vy_base,
                                  const int32_t * ids_dev,
                                  float *         dst_base,
                                  const int       ncols,
                                  const int       nrows,
                                  const int       n_experts_used,
                                  const int       n_tokens,
                                  const size_t    expert_weight_stride,
                                  const size_t    ids_token_stride,
                                  const size_t    dst_row_stride,
                                  const size_t    dst_token_stride,
                                  const size_t    src1_row_stride,
                                  const size_t    src1_token_stride,
                                  const int       stride_y_bytes,
                                  const int       glu_op,
                                  dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr int ks_max  = xmx_n_split<1>() / (FUSED ? 2 : 1);
    const size_t  n_tiles = (nrows + XMX_ROWS - 1) / XMX_ROWS;
    const int     bpr     = ncols / QK_K;
    const int     rounds  = (bpr + ks_max - 1) / ks_max;
    const int     ks      = (bpr + rounds - 1) / rounds;

    if (n_tokens == 1) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(n_tiles * ks, (size_t) n_experts_used), sycl::range<2>(ks, 1)),
                sycl::ext::oneapi::experimental::properties{
                    sycl::ext::intel::experimental::grf_size<xmx_grf<T, 1, FUSED>()> },
                [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                    xmx_mul_mat_id_body<T, ks_max, FUSED>(
                        vx_base, vg_base, vy_base, ids_dev, dst_base, ncols, nrows,
                        expert_weight_stride, ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, stride_y_bytes, glu_op,
                        (int) it.get_group(0), (int) it.get_local_id(0), ks, (int) it.get_group(1), 0);
                });
        });
    } else {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(n_tiles * ks, (size_t) n_experts_used, (size_t) n_tokens),
                                  sycl::range<3>(ks, 1, 1)),
                sycl::ext::oneapi::experimental::properties{
                    sycl::ext::intel::experimental::grf_size<xmx_grf<T, 1, FUSED>()> },
                [=](sycl::nd_item<3> it) [[intel::sycl_explicit_simd]] {
                    xmx_mul_mat_id_body<T, ks_max, FUSED>(
                        vx_base, vg_base, vy_base, ids_dev, dst_base, ncols, nrows,
                        expert_weight_stride, ids_token_stride, dst_row_stride, dst_token_stride,
                        src1_row_stride, src1_token_stride, stride_y_bytes, glu_op,
                        (int) it.get_group(0), (int) it.get_local_id(0), ks, (int) it.get_group(1), (int) it.get_group(2));
                });
        });
    }
}

// Compact per-expert route group produced by the 1-WG grouping pass for T=2..8 MoE (max 4 cols/group).
struct xmx_moe_group {
    int32_t expert_id;  // >= 0 active expert, -1 skipped-route zero group
    int32_t count;      // 1..4
    int32_t tok[4];
    int32_t slot[4];
};

// Multi-column XMX core for one unique expert serving RC padded columns (1, 2, or 4; ncv <= RC active).
template <typename T, int RC, int KS_MAX, bool FUSED>
ESIMD_INLINE void xmx_mul_mat_id_grouped_core(const void *          vx_e,
                                              const void *          vg_e,
                                              const char *          vy_base,
                                              float *               dst_base,
                                              const xmx_moe_group & grp,
                                              const int             ncols,
                                              const int             nrows,
                                              const int             nrows_weight,
                                              const int             up_row_off,
                                              const int             gate_row_off,
                                              const size_t          dst_row_stride,
                                              const size_t          dst_token_stride,
                                              const size_t          src1_row_stride,
                                              const size_t          src1_token_stride,
                                              const int             glu_op,
                                              const int             tile,
                                              const int             lid,
                                              const int             ks,
                                              const uint32_t        slm_lut_off) {
    using namespace sycl::ext::intel::esimd;

    constexpr int  NT   = XMX_ROWS;
    constexpr bool pair = (RC * 32) % 64 == 0;  // true for RC=2,4; false for RC=1

    const int  bpr  = ncols / QK_K;
    const int  row0 = tile * NT;
    const auto c    = T::make(vx_e, nrows_weight, bpr, row0 + up_row_off);
    const auto cg   = T::make(FUSED ? vg_e : vx_e, nrows_weight, bpr, row0 + gate_row_off);

    simd<uint32_t, NT> rows_u;
    simd<uint32_t, NT> rows_g;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const uint32_t r = (uint32_t) (row0 + n < nrows ? row0 + n : nrows - 1);
        rows_u[n] = r + (uint32_t) up_row_off;
        rows_g[n] = r + (uint32_t) gate_row_off;
    }

    const int ncv = grp.count;
    const char * y_ptrs[RC];
#pragma unroll
    for (int m = 0; m < RC; ++m) {
        const int mc = (m < ncv) ? m : 0;
        y_ptrs[m] = vy_base + (size_t) grp.tok[mc] * src1_token_stride + (size_t) grp.slot[mc] * src1_row_stride;
    }

    simd<float, RC * NT> Cf  = 0.0f;
    simd<float, RC * NT> Cfg = 0.0f;
    simd<int8_t, 512>    Bl  = int8_t(0);
    simd<int8_t, 512>    Bh  = int8_t(0);
    simd<int8_t, 512>    Ol  = int8_t(0);
    if constexpr (T::has_min) {
        Ol = int8_t(1);
    }

    for (int sb = lid; sb < bpr; sb += ks) {
        using HW = ggml_sycl_xmx::xe2;
        auto                 sc = T::template load_scales<HW>(c, sb, rows_u);
        typename T::scales_t scg;
        if constexpr (FUSED) {
            scg = T::template load_scales<HW>(cg, sb, rows_g);
        }

        simd<float, 8 * RC> d8f[1];
#pragma unroll
        for (int m = 0; m < RC; ++m) {
            simd<sycl::half, 16> dh = block_load<sycl::half, 16>(
                (const sycl::half *) (y_ptrs[m] + ncols) + sb * 16, element_aligned_tag{});
            d8f[0].template select<8, 1>(m * 8) = convert<float>(simd<sycl::half, 8>(dh.template select<8, 2>(0)));
        }

#pragma unroll
        for (int part = 0; part < 2; ++part) {
            const auto         pd = T::template load_part<HW>(c, sb, part);
            typename T::part_t pdg;
            if constexpr (FUSED) {
                pdg = T::template load_part<HW>(cg, sb, part);
            }

            simd<uint32_t, 16 * RC> A2[1];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int gi = 4 * part + g;
                if constexpr (pair) {
                    if (g % 2 == 0) {
#pragma unroll
                        for (int m = 0; m < RC; ++m) {
                            simd<uint32_t, 16> y16 = block_load<uint32_t, 16>(
                                (const uint32_t *) (y_ptrs[m] + sb * QK_K + gi * QK8_1), element_aligned_tag{});
                            A2[0].template select<8, 1>(m * 8)          = y16.template select<8, 1>(0);
                            A2[0].template select<8, 1>(RC * 8 + m * 8) = y16.template select<8, 1>(8);
                        }
                    }
                } else {
                    A2[0].template select<8, 1>(0) = block_load<uint32_t, 8>(
                        (const uint32_t *) (y_ptrs[0] + sb * QK_K + gi * QK8_1), element_aligned_tag{});
                }

                xmx_group<T, RC>(Cf, pd, sc, A2, d8f, Bl, Bh, Ol, g, part, slm_lut_off);
                if constexpr (FUSED) {
                    xmx_group<T, RC>(Cfg, pdg, scg, A2, d8f, Bl, Bh, Ol, g, part, slm_lut_off);
                }
            }
        }
    }

    if constexpr (KS_MAX > 1) {
        slm_block_store<float, RC * NT>((uint32_t) lid * RC * NT * sizeof(float), Cf);
        if constexpr (FUSED) {
            slm_block_store<float, RC * NT>((uint32_t) (KS_MAX + lid) * RC * NT * sizeof(float), Cfg);
        }
        barrier();
        if (lid != 0) {
            return;
        }
        Cf  = 0.0f;
        Cfg = 0.0f;
#pragma unroll 4
        for (int j = 0; j < ks; ++j) {
            Cf += slm_block_load<float, RC * NT>((uint32_t) j * RC * NT * sizeof(float));
            if constexpr (FUSED) {
                Cfg += slm_block_load<float, RC * NT>((uint32_t) (KS_MAX + j) * RC * NT * sizeof(float));
            }
        }
    }

    if constexpr (FUSED) {
        Cf *= xmx_glu_act<RC * NT>(Cfg, glu_op);
    }

    const bool full_tile = (row0 + NT <= nrows);
    simd<uint32_t, NT> lane(0, 1);
    simd_mask<NT>      in_rows = (lane + row0) < (uint32_t) nrows;
#pragma unroll
    for (int m = 0; m < RC; ++m) {
        if (m < ncv) {
            float * dst_m = (float *) ((char *) dst_base + (size_t) grp.tok[m] * dst_token_stride +
                                       (size_t) grp.slot[m] * dst_row_stride);
            simd<float, NT> v = Cf.template select<NT, 1>(m * NT);
            if (full_tile && (uintptr_t) dst_m % 16 == 0) {
                block_store<float, NT>(dst_m + row0, v);
            } else {
                scatter<float, NT>(dst_m + row0, lane * (uint32_t) sizeof(float), v, in_rows);
            }
        }
    }
}

template <typename T, int KS_MAX, bool FUSED>
ESIMD_INLINE void xmx_mul_mat_id_grouped_body(const void *          vx_base,
                                              const void *          vg_base,
                                              const char *          vy_base,
                                              const xmx_moe_group * groups_dev,
                                              const uint32_t *      n_groups_dev,
                                              float *               dst_base,
                                              const int             ncols,
                                              const int             nrows,
                                              const int             nrows_weight,
                                              const int             up_row_off,
                                              const int             gate_row_off,
                                              const size_t          expert_weight_stride,
                                              const size_t          dst_row_stride,
                                              const size_t          dst_token_stride,
                                              const size_t          src1_row_stride,
                                              const size_t          src1_token_stride,
                                              const int             glu_op,
                                              const int             tile,
                                              const int             lid,
                                              const int             ks,
                                              const int             grp_idx) {
    using namespace sycl::ext::intel::esimd;
    constexpr int      N_ACC             = FUSED ? 2 : 1;
    constexpr uint32_t slm_red_bytes_max = (KS_MAX > 1) ? (uint32_t) (N_ACC * KS_MAX * 4 * XMX_ROWS * sizeof(float)) : 0u;
    constexpr uint32_t slm_lut_bytes     = (T::slm_lut_kind != 0) ? 1024u : 0u;
    if constexpr (slm_red_bytes_max + slm_lut_bytes > 0) {
        slm_init<slm_red_bytes_max + slm_lut_bytes>();
    }

    if ((uint32_t) grp_idx >= *n_groups_dev) {
        return;
    }
    const xmx_moe_group grp = groups_dev[grp_idx];
    if (grp.expert_id < 0) {
        if (lid == 0) {
            const int row0 = tile * XMX_ROWS;
            const bool full_tile = (row0 + XMX_ROWS <= nrows);
            simd<uint32_t, XMX_ROWS> lane(0, 1);
            simd_mask<XMX_ROWS>      in_rows = (lane + row0) < (uint32_t) nrows;
            simd<float, XMX_ROWS>    z(0.0f);
            for (int m = 0; m < grp.count; ++m) {
                float * dst_m = (float *) ((char *) dst_base + (size_t) grp.tok[m] * dst_token_stride +
                                           (size_t) grp.slot[m] * dst_row_stride);
                if (full_tile && (uintptr_t) dst_m % 16 == 0) {
                    block_store<float, XMX_ROWS>(dst_m + row0, z);
                } else {
                    scatter<float, XMX_ROWS>(dst_m + row0, lane * (uint32_t) sizeof(float), z, in_rows);
                }
            }
        }
        return;
    }

    if constexpr (T::slm_lut_kind == 1) {
        xmx_init_iq4_slm(slm_red_bytes_max, lid, ks);
        barrier();
    } else if constexpr (T::slm_lut_kind == 2) {
        xmx_init_iq3_xxs_slm(slm_red_bytes_max, lid, ks);
        barrier();
    }

    const void * vx_e = (const char *) vx_base + (size_t) grp.expert_id * expert_weight_stride;
    const void * vg_e = FUSED ? ((const char *) vg_base + (size_t) grp.expert_id * expert_weight_stride) : vx_e;

    if (grp.count == 1) {
        xmx_mul_mat_id_grouped_core<T, 1, KS_MAX, FUSED>(
            vx_e, vg_e, vy_base, dst_base, grp, ncols, nrows, nrows_weight, up_row_off, gate_row_off,
            dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
            glu_op, tile, lid, ks, slm_red_bytes_max);
    } else if (grp.count == 2) {
        xmx_mul_mat_id_grouped_core<T, 2, KS_MAX, FUSED>(
            vx_e, vg_e, vy_base, dst_base, grp, ncols, nrows, nrows_weight, up_row_off, gate_row_off,
            dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
            glu_op, tile, lid, ks, slm_red_bytes_max);
    } else {
        xmx_mul_mat_id_grouped_core<T, 4, KS_MAX, FUSED>(
            vx_e, vg_e, vy_base, dst_base, grp, ncols, nrows, nrows_weight, up_row_off, gate_row_off,
            dst_row_stride, dst_token_stride, src1_row_stride, src1_token_stride,
            glu_op, tile, lid, ks, slm_red_bytes_max);
    }
}

template <typename T, int KS_MAX, bool FUSED>
static void xmx_mul_mat_id_grouped_launch_ks(const void *          vx_base,
                                             const void *          vg_base,
                                             const char *          vy_base,
                                             const xmx_moe_group * groups_dev,
                                             const uint32_t *      n_groups_dev,
                                             float *               dst_base,
                                             const int             ncols,
                                             const int             nrows,
                                             const int             nrows_weight,
                                             const int             up_row_off,
                                             const int             gate_row_off,
                                             const int             max_groups,
                                             const size_t          expert_weight_stride,
                                             const size_t          dst_row_stride,
                                             const size_t          dst_token_stride,
                                             const size_t          src1_row_stride,
                                             const size_t          src1_token_stride,
                                             const int             glu_op,
                                             dpct::queue_ptr       stream) {
    const size_t n_tiles = (nrows + XMX_ROWS - 1) / XMX_ROWS;
    const int    bpr     = ncols / QK_K;
    const int    rounds  = (bpr + KS_MAX - 1) / KS_MAX;
    const int    ks      = (bpr + rounds - 1) / rounds;

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tiles * ks, (size_t) max_groups), sycl::range<2>(ks, 1)),
            sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<FUSED ? 256 : 128> },
            [=](sycl::nd_item<2> it) [[intel::sycl_explicit_simd]] {
                xmx_mul_mat_id_grouped_body<T, KS_MAX, FUSED>(
                    vx_base, vg_base, vy_base, groups_dev, n_groups_dev, dst_base,
                    ncols, nrows, nrows_weight, up_row_off, gate_row_off,
                    expert_weight_stride, dst_row_stride, dst_token_stride,
                    src1_row_stride, src1_token_stride, glu_op,
                    (int) it.get_group(0), (int) it.get_local_id(0), ks, (int) it.get_group(1));
            });
    });
}

template <typename T, bool FUSED = false>
static void xmx_mul_mat_id_grouped_launch(const void *          vx_base,
                                          const void *          vg_base,
                                          const char *          vy_base,
                                          const xmx_moe_group * groups_dev,
                                          const uint32_t *      n_groups_dev,
                                          float *               dst_base,
                                          const int             ncols,
                                          const int             nrows,
                                          const int             nrows_weight,
                                          const int             up_row_off,
                                          const int             gate_row_off,
                                          const int             max_groups,
                                          const size_t          expert_weight_stride,
                                          const size_t          dst_row_stride,
                                          const size_t          dst_token_stride,
                                          const size_t          src1_row_stride,
                                          const size_t          src1_token_stride,
                                          const int             glu_op,
                                          dpct::queue_ptr       stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int bpr = ncols / QK_K;
    if (bpr <= 2) {
        xmx_mul_mat_id_grouped_launch_ks<T, 2, FUSED>(
            vx_base, vg_base, vy_base, groups_dev, n_groups_dev, dst_base,
            ncols, nrows, nrows_weight, up_row_off, gate_row_off, max_groups,
            expert_weight_stride, dst_row_stride, dst_token_stride,
            src1_row_stride, src1_token_stride, glu_op, stream);
    } else if (bpr <= 4) {
        xmx_mul_mat_id_grouped_launch_ks<T, 4, FUSED>(
            vx_base, vg_base, vy_base, groups_dev, n_groups_dev, dst_base,
            ncols, nrows, nrows_weight, up_row_off, gate_row_off, max_groups,
            expert_weight_stride, dst_row_stride, dst_token_stride,
            src1_row_stride, src1_token_stride, glu_op, stream);
    } else {
        xmx_mul_mat_id_grouped_launch_ks<T, 16, FUSED>(
            vx_base, vg_base, vy_base, groups_dev, n_groups_dev, dst_base,
            ncols, nrows, nrows_weight, up_row_off, gate_row_off, max_groups,
            expert_weight_stride, dst_row_stride, dst_token_stride,
            src1_row_stride, src1_token_stride, glu_op, stream);
    }
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

} // namespace ggml_sycl_esimd

#endif // GGML_SYCL_ESIMD_HPP
