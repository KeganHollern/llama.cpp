#ifndef GGML_SYCL_HEADS_KERNELS_HPP
#define GGML_SYCL_HEADS_KERNELS_HPP

// The way from the projections of an attention to its kernels, in one launch: RMS norm, rope, Hadamard transform and the store in the cache. One thread computes a head of a token from start to end.
//
// The k-pool indexer also gets its new block keys here: the mean of the raw keys of a block, then the same steps. Raw keys of this batch come from the projection, rounded like in the cache, the others from the cache.

#include "xe2.hpp"

#include "ggml-common.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>

namespace ggml_sycl_heads {

using namespace ggml_sycl_xe2;

static constexpr int MAX_BRANCHES = 10;
static constexpr int MAX_TOKENS   = 8;  // of a batch with new block keys
static constexpr int MAX_MEMBERS  = 8;  // cells of a block
static constexpr int AXES         = 4;  // positions of a token

// How far a pair of dimensions turns for each position, as a fraction of a turn with 64 bits. Integers keep the fraction of a large angle exact.
struct rope_table {
    static constexpr int MAX_PAIRS = 64;

    uint32_t high[MAX_PAIRS];
    uint32_t low[MAX_PAIRS];
    uint32_t axis[MAX_PAIRS];

    void set(int pair, double radians, int of_axis) {
        const double turns = std::fmod(radians / 6.283185307179586476925286766559, 1.0) * 0x1p32;
        high[pair] = (uint32_t) turns;
        low[pair]  = (uint32_t) ((turns - high[pair]) * 0x1p32);
        axis[pair] = of_axis;
    }
};

// a norm if there are weights for it, then a rope if there is a table
struct head_steps {
    const float *      gamma     = nullptr;
    const rope_table * rope      = nullptr;
    const int32_t *    positions = nullptr;  // [n_tokens, axes]
    float              eps       = 0.0f;
    int                n_pairs   = 0;  // dimension i turns with i + n_pairs
    int                n_axes    = 0;
    int                hadamard  = 0;  // size of the transform, 0 if there is none
};

struct head_output {
    uint8_t *       data         = nullptr;
    const int64_t * rows         = nullptr;  // of the tokens, null if they follow each other
    uint32_t        head_stride  = 0;        // bytes
    uint32_t        token_stride = 0;
    ggml_type       type         = GGML_TYPE_F32;  // or F16, Q8_0
};

struct head_branch {
    const float * x            = nullptr;  // [n_dims, n_heads, n_tokens]
    uint32_t      head_stride  = 0;        // floats
    uint32_t      token_stride = 0;
    int           n_dims       = 0;        // 128 or 256
    int           n_heads      = 0;
    int           n_tokens     = 0;
    head_steps    steps;
    head_output   out;

    int n_shares() const { return n_heads * n_tokens; }
};

// the new keys of the blocks, one head with 128 dimensions
struct block_keys {
    static constexpr int N_DIMS = 128;

    int             n_new        = 0;
    int             n_members    = 0;        // cells of a block
    const int32_t * members      = nullptr;  // [n_members, n_new]
    const float *   x            = nullptr;  // the raw keys of this batch
    uint32_t        token_stride = 0;        // floats
    int             n_tokens     = 0;
    const int64_t * cells        = nullptr;  // of these tokens
    const uint8_t * cache        = nullptr;  // the raw keys of all cells
    uint32_t        cell_stride  = 0;        // bytes
    float           scale        = 0.0f;
    head_steps      steps;
    head_output     out;
};

template <int N> static ESIMD_INLINE void sine_and_cosine(simd<uint32_t, N> turns, simd<float, N> & sine, simd<float, N> & cosine) {
    simd<uint32_t, N> quarter = (turns + (1u << 29)) >> 30;
    simd<int32_t, N>  rest    = turns - (quarter << 30);  // up to 1/8 turn
    simd<float, N>    x       = convert<float>(rest) * 1.4629180792671596e-9f;
    simd<float, N>    xx      = x * x;
    simd<float, N>    s       = x + x * xx * (-1.6666654611e-1f + xx * (8.3321608736e-3f + xx * -1.9515295891e-4f));
    simd<float, N>    c       = 1.0f - 0.5f * xx + xx * xx * (4.166664568298827e-2f + xx * (-1.388731625493765e-3f + xx * 2.443315711809948e-5f));
    simd_mask<N>      odd     = (quarter & 1) != 0;
    sine                      = merge(c, s, odd);
    cosine                    = merge(s, c, odd);
    sine                      = merge(simd<float, N>(-sine), sine, simd_mask<N>((quarter & 2) != 0));
    cosine                    = merge(simd<float, N>(-cosine), cosine, simd_mask<N>(((quarter + 1) & 2) != 0));
}

// What the steps of a thread read from the memory. A thread asks for everything before it waits for the first answer.
template <int N> struct step_tables {
    static constexpr int PAIRS = rope_table::MAX_PAIRS;

    simd<float, N>        gamma;
    simd<uint32_t, PAIRS> high, low, axis;
    simd<int32_t, AXES>   position;

    ESIMD_INLINE step_tables(const head_steps & s, int token, int n_tokens) {
        if (s.gamma != nullptr) {
            gamma = load<float, N>(s.gamma);
        }
        if (s.rope != nullptr) {
            high     = load<uint32_t, PAIRS>(s.rope->high);
            low      = load<uint32_t, PAIRS>(s.rope->low);
            axis     = load<uint32_t, PAIRS>(s.rope->axis);
            position = load_some<AXES>(s.positions, token, n_tokens, s.n_axes, 0);
        }
    }
};

template <int PAIRS, int N> static ESIMD_INLINE void turn_pairs(simd<float, N> & v, step_tables<N> & tables) {
    simd<uint32_t, PAIRS> axis     = tables.axis.template select<PAIRS, 1>(0);
    simd<int32_t, PAIRS>  position = tables.position.template replicate_w<PAIRS, 1>(0);
#pragma unroll
    for (int a = 1; a < AXES; ++a) {
        position.merge(tables.position.template replicate_w<PAIRS, 1>(a), axis == (uint32_t) a);
    }
    simd<uint32_t, PAIRS> distance = abs<uint32_t>(position), rest;
    simd<uint32_t, PAIRS> carry    = sycl::ext::intel::experimental::esimd::imul(rest, distance, simd<uint32_t, PAIRS>(tables.low.template select<PAIRS, 1>(0)));
    simd<float, PAIRS>    sine, cosine;
    sine_and_cosine<PAIRS>(distance * tables.high.template select<PAIRS, 1>(0) + carry, sine, cosine);
    sine = merge(simd<float, PAIRS>(-sine), sine, simd_mask<PAIRS>(position < 0));

    simd<float, PAIRS> a = v.template select<PAIRS, 1>(0), b = v.template select<PAIRS, 1>(PAIRS);
    v.template select<PAIRS, 1>(0)     = a * cosine - b * sine;
    v.template select<PAIRS, 1>(PAIRS) = a * sine + b * cosine;
}

template <int N> static ESIMD_INLINE void run_steps(simd<float, N> & v, const head_steps & s, step_tables<N> & tables) {
    if (s.gamma != nullptr) {
        simd<float, 16> squares = sum_rows<N / 16, 16>(simd<float, N>(v * v));
        simd<float, 1>  mean    = reduce<float>(squares, std::plus<>{}) * (1.0f / N) + s.eps;
        v *= tables.gamma * (float) rsqrt(mean)[0];
    }
    if (s.n_pairs == 32) {
        turn_pairs<32>(v, tables);
    } else if (s.n_pairs == 64) {
        turn_pairs<64>(v, tables);
    }
    if (s.hadamard != 0) {
        hadamard(v, s.hadamard);
    }
}

// a block of Q8_0: the quants of 32 values, returns their scale
static ESIMD_INLINE simd<sycl::half, 1> round_block(simd<float, QK8_0> v, simd<int8_t, QK8_0> & quants) {
    const float scale = hmax<float>(simd<float, QK8_0>(abs<float>(v))) / 127.0f;
    const float to_int = scale > 0.0f ? 1.0f / scale : 0.0f;
    quants = convert<int8_t>(simd<int32_t, QK8_0>(convert<int32_t>(simd<float, QK8_0>(rnde<float>(simd<float, QK8_0>(v * to_int))))));
    return convert<sycl::half>(simd<float, 1>(scale));
}

// N values as Q8_0 and back
template <int N> static ESIMD_INLINE simd<float, N> rounded(simd<float, N> v) {
    repeat<N / QK8_0>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int       B = value * QK8_0;
        simd<int8_t, QK8_0> quants;
        simd<float, 1>      scale = convert<float>(round_block(v.template select<QK8_0, 1>(B), quants));
        v.template select<QK8_0, 1>(B) = convert<float>(quants) * (float) scale[0];
    });
    return v;
}

template <int N> static constexpr int Q8_0_WORDS = N / QK8_0 * sizeof(block_q8_0) / 2;  // of 16 bits

// the row of a token
static ESIMD_INLINE simd<int64_t, 1> row_of(const head_output & out, int token) {
    return block_load<int64_t, 1>(out.rows + token, simd_mask<1>(out.rows != nullptr), simd<int64_t, 1>(token));
}

template <int N> static ESIMD_INLINE void write(simd<float, N> v, const head_output & out, int head, size_t row_of_token) {
    uint8_t * to = out.data + head * out.head_stride + row_of_token * out.token_stride;
    if (out.type == GGML_TYPE_F32) {
#pragma unroll
        for (int i = 0; i < N; i += 64) {
            block_store<float, 64>(reinterpret_cast<float *>(to) + i, v.template select<64, 1>(i));
        }
        return;
    }
    if (out.type == GGML_TYPE_F16) {
        simd<sycl::half, N> row = convert<sycl::half>(v);
#pragma unroll
        for (int i = 0; i < N; i += 128) {
            block_store<uint32_t, 64>(reinterpret_cast<uint32_t *>(to) + i / 2, row.template bit_cast_view<uint32_t>().template select<64, 1>(i / 2));
        }
        return;
    }
    simd<uint16_t, Q8_0_WORDS<N>> row;
    repeat<N / QK8_0>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int         B = value, AT = B * sizeof(block_q8_0) / 2;
        simd<int8_t, QK8_0>   quants;
        simd<sycl::half, 1>   scale = round_block(v.template select<QK8_0, 1>(B * QK8_0), quants);
        row[AT]                                 = scale.template bit_cast_view<uint16_t>()[0];
        row.template select<QK8_0 / 2, 1>(AT + 1) = quants.template bit_cast_view<uint16_t>();
    });
    constexpr int DWORDS = Q8_0_WORDS<N> / 2, REST = N / 128 * 2;  // 34 or 68
    auto          words  = row.template bit_cast_view<uint32_t>();
    block_store<uint32_t, DWORDS - REST>(reinterpret_cast<uint32_t *>(to), words.template select<DWORDS - REST, 1>(0));
    block_store<uint32_t, REST>(reinterpret_cast<uint32_t *>(to) + DWORDS - REST, words.template select<REST, 1>(DWORDS - REST));
}

template <int N> static ESIMD_INLINE simd<float, N> from_q8_0(simd<uint32_t, Q8_0_WORDS<N> / 2> data) {
    auto           row = data.template bit_cast_view<uint16_t>();
    simd<float, N> v;
    repeat<N / QK8_0>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int             B      = value, AT = B * sizeof(block_q8_0) / 2;
        simd<uint16_t, 1>         bits   = row.template select<1, 1>(AT);
        simd<uint16_t, QK8_0 / 2> quants = row.template select<QK8_0 / 2, 1>(AT + 1);
        simd<float, 1>            scale  = convert<float>(simd<sycl::half, 1>(bits.template bit_cast_view<sycl::half>()));
        v.template select<QK8_0, 1>(B * QK8_0) = convert<float>(simd<int8_t, QK8_0>(quants.template bit_cast_view<int8_t>())) * (float) scale[0];
    });
    return v;
}

template <int N> static ESIMD_INLINE void run_branch(const head_branch & b, int head, int token) {
    simd<float, N>   v = load<float, N>(b.x + (size_t) token * b.token_stride + head * b.head_stride);
    step_tables<N>   tables(b.steps, token, b.n_tokens);
    simd<int64_t, 1> row = row_of(b.out, token);
    run_steps(v, b.steps, tables);
    write(v, b.out, head, row[0]);
}

static ESIMD_INLINE void run_block_key(const block_keys & k, int block) {
    constexpr int                 N     = block_keys::N_DIMS, WORDS = Q8_0_WORDS<N> / 2;
    simd<int64_t, MAX_TOKENS>     cells = load_some<MAX_TOKENS>(k.cells, 0, 1, k.n_tokens, (int64_t) -1);
    simd<int32_t, MAX_MEMBERS>    cell  = load_some<MAX_MEMBERS>(k.members, block * k.n_members, 1, k.n_members, -1);
    step_tables<N>                tables(k.steps, block, k.n_new);
    simd<int64_t, 1>              slot = row_of(k.out, block);

    simd<uint32_t, WORDS * MAX_MEMBERS> rows;
    repeat<MAX_MEMBERS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int    M    = value, BIG = 32;
        const uint32_t * from = reinterpret_cast<const uint32_t *>(k.cache + (size_t) (int) cell[M] * k.cell_stride);
        rows.template select<BIG, 1>(M * WORDS)               = block_load<uint32_t, BIG>(from, simd_mask<1>(M < k.n_members));
        rows.template select<WORDS - BIG, 1>(M * WORDS + BIG) = block_load<uint32_t, WORDS - BIG>(from + BIG, simd_mask<1>(M < k.n_members));
    });
    simd<float, N> sum = 0.0f;
    repeat<MAX_MEMBERS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int M = value;
        if (M < k.n_members) {
            const uint32_t mine = pack_mask(simd_mask<MAX_TOKENS>(cells == (int64_t) (int) cell[M]));
            if (mine != 0) {
                sum += rounded(load<float, N>(k.x + (size_t) fbl(mine) * k.token_stride));
            } else {
                sum += from_q8_0<N>(rows.template select<WORDS, 1>(M * WORDS));
            }
        }
    });
    sum *= k.scale;
    run_steps(sum, k.steps, tables);
    write(sum, k.out, 0, slot[0]);
}

static sycl::event launch_heads(sycl::queue & q, const head_branch (&branches)[MAX_BRANCHES], const block_keys & keys = {}) {
    struct arguments {
        head_branch branches[MAX_BRANCHES];
        block_keys  keys;
    } a;
    size_t n_threads = keys.n_new;
    for (int b = 0; b < MAX_BRANCHES; ++b) {
        a.branches[b] = branches[b];
        n_threads += branches[b].n_shares();
    }
    a.keys = keys;
    return launch<128>(q, sycl::range<1>(n_threads), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        int i = it.get_global_id(0);
        if (i < a.keys.n_new) {
            run_block_key(a.keys, i);
            return;
        }
        i -= a.keys.n_new;
        const head_branch branch = take_share(a.branches, i);
        const int         token = divide(i, branch.n_heads), head = i - token * branch.n_heads;
        if (branch.n_dims == 256) {
            run_branch<256>(branch, head, token);
        } else {
            run_branch<128>(branch, head, token);
        }
    });
}

}  // namespace ggml_sycl_heads

#endif  // GGML_SYCL_HEADS_KERNELS_HPP
