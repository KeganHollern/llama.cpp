#ifndef GGML_SYCL_DENSE_KERNELS_HPP
#define GGML_SYCL_DENSE_KERNELS_HPP

// Dense weights times the inputs of up to 8 tokens, in FP32 arithmetic.
//
// For so few tokens the memory of the GPU is the limit. The vector units have the time to turn each weight into a float and to multiply it with the inputs of all tokens, so the inputs need no conversion and no launch for it.

#include "xe2.hpp"

namespace ggml_sycl_dense {

using namespace ggml_sycl_xe2;

static constexpr int MAX_TOKENS = 8;
static constexpr int ROWS       = 4;   // of a thread
static constexpr int BLOCK      = 32;  // inputs with one scale in Q8_0
static constexpr int MAX_TEAM   = 32;  // threads that share the inputs of a row

// Q8_0 in the reordered layout: the quants of all rows, then the scales of all rows
struct q8_0_matrix {
    static constexpr int INPUT_BYTES = 1;

    const int8_t *     quants   = nullptr;
    const sycl::half * scales   = nullptr;
    int                n_inputs = 0;
    int                n_rows   = 0;

    q8_0_matrix() = default;

    q8_0_matrix(const void * data, int n_inputs, int n_rows)
        : quants(static_cast<const int8_t *>(data)), scales(reinterpret_cast<const sycl::half *>(quants + (size_t) n_inputs * n_rows)), n_inputs(n_inputs), n_rows(n_rows) {}
};

struct bf16_bits {
    uint16_t bits;
};

template <typename value_t> struct float_matrix {
    static constexpr int INPUT_BYTES = sizeof(value_t);

    const value_t * values;
    int             n_inputs;
    int             n_rows;

    float_matrix(const void * data, int n_inputs, int n_rows) : values(static_cast<const value_t *>(data)), n_inputs(n_inputs), n_rows(n_rows) {}
};

// ROWS rows of a matrix, N inputs from `input` on, in stages of STAGE inputs. The next row is `step` rows behind the one before.
template <typename matrix_t, int ROWS, int N, int STAGE> struct matrix_rows;

template <int ROWS, int N, int STAGE> struct matrix_rows<q8_0_matrix, ROWS, N, STAGE> {
    static constexpr int PER_ROW   = N / BLOCK;
    static constexpr int PER_STAGE = STAGE / BLOCK;

    struct stage {
        simd<int8_t, ROWS * STAGE>    quants;
        simd<float, ROWS * PER_STAGE> scales;

        template <int R, int I> ESIMD_INLINE simd<float, 16> weights() {
            simd<float, 16> q = convert<float>(simd<int8_t, 16>(quants.template select<16, 1>(R * STAGE + I)));
            return q * (float) scales[R * PER_STAGE + I / BLOCK];
        }
    };

    const int8_t *                   from;
    size_t                           stride;
    simd<sycl::half, ROWS * PER_ROW> scales;

    ESIMD_INLINE matrix_rows(const q8_0_matrix & m, int row, int input, int step = 1) : from(m.quants + (size_t) row * m.n_inputs + input), stride((size_t) step * m.n_inputs) {
        const sycl::half * s = m.scales + ((size_t) row * m.n_inputs + input) / BLOCK;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            simd<uint32_t, PER_ROW / 2> part                = load_weights<PER_ROW / 2>(s + r * (stride / BLOCK));
            scales.template select<PER_ROW, 1>(r * PER_ROW) = part.template bit_cast_view<sycl::half>();
        }
    }

    ESIMD_INLINE void read(stage & to, int at) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            simd<uint32_t, STAGE / 4> part                 = load_weights<STAGE / 4>(from + r * stride + at);
            to.quants.template select<STAGE, 1>(r * STAGE) = part.template bit_cast_view<int8_t>();
        }
    }

    // before the first use of a stage
    ESIMD_INLINE void prepare(stage & to, int at) {
        simd<sycl::half, ROWS * PER_STAGE> s;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            s.template select<PER_STAGE, 1>(r * PER_STAGE) = scales.template select<PER_STAGE, 1>(r * PER_ROW + at / BLOCK);
        }
        to.scales = convert<float>(s);
    }
};

template <typename value_t, int ROWS, int N, int STAGE> struct matrix_rows<float_matrix<value_t>, ROWS, N, STAGE> {
    static constexpr int WORDS = STAGE * sizeof(value_t) / 4;  // of a row

    struct stage {
        simd<uint32_t, ROWS * WORDS> data;

        template <int R, int I> ESIMD_INLINE simd<float, 16> weights() {
            if constexpr (std::is_same_v<value_t, float>) {
                return data.template bit_cast_view<float>().template select<16, 1>(R * STAGE + I);
            } else if constexpr (std::is_same_v<value_t, sycl::half>) {
                return convert<float>(simd<sycl::half, 16>(data.template bit_cast_view<sycl::half>().template select<16, 1>(R * STAGE + I)));
            } else {
                simd<uint32_t, 16> bits = data.template bit_cast_view<uint16_t>().template select<16, 1>(R * STAGE + I);
                bits <<= 16;
                return bits.template bit_cast_view<float>();
            }
        }
    };

    const value_t * from;
    size_t          stride;

    ESIMD_INLINE matrix_rows(const float_matrix<value_t> & m, int row, int input, int step = 1) : from(m.values + (size_t) row * m.n_inputs + input), stride((size_t) step * m.n_inputs) {}

    ESIMD_INLINE void read(stage & to, int at) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            to.data.template select<WORDS, 1>(r * WORDS) = load_weights<WORDS>(from + r * stride + at);
        }
    }

    ESIMD_INLINE void prepare(stage &, int) {}
};

// The inputs of T tokens from `input` on, COLUMNS at a time: [token][column]. The lanes without a token repeat the last one.
template <int T, int COLUMNS> struct token_columns {
    simd<uint64_t, T> token;

    ESIMD_INLINE token_columns(const token_inputs & x, int input) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            token[t] = reinterpret_cast<uint64_t>(x.data + (t < x.n_tokens ? t : x.n_tokens - 1) * x.stride + input);
        }
    }

    ESIMD_INLINE void read(simd<float, T * COLUMNS> & to, int at) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            to.template select<COLUMNS, 1>(t * COLUMNS) = block_load<float, COLUMNS>(reinterpret_cast<const float *>((uint64_t) token[t]) + at);
        }
    }

    // before the first use of the columns
    ESIMD_INLINE void prepare(simd<float, T * COLUMNS> &) {}
};

// The dot products of ROWS rows with T tokens over N inputs, as 16 partial sums each: [row][token][16].
// The weights of a stage and the inputs of COLUMNS columns are on their way while the ones in front of them are used.
template <int ROWS, int T, int N, int STAGE, int COLUMNS, typename rows_t, typename columns_t>
static ESIMD_INLINE void dot_rows(rows_t & rows, columns_t & x, simd<float, ROWS * T * 16> & sums) {
    static_assert(STAGE / COLUMNS % 2 == 0);

    typename rows_t::stage   w[2];
    simd<float, T * COLUMNS> columns[2];

    const auto use = [&](typename rows_t::stage & stage, int at) SYCL_ESIMD_FUNCTION {
        rows.prepare(stage, at);
        repeat<STAGE / COLUMNS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int P = value;
            if (at + (P + 1) * COLUMNS < N) {
                x.read(columns[(P + 1) % 2], at + (P + 1) * COLUMNS);
            }
            x.prepare(columns[P % 2]);
            repeat<COLUMNS / 16>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int I = value * 16;
                repeat<ROWS>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int   R       = value;
                    simd<float, 16> weights = stage.template weights<R, P * COLUMNS + I>();
#pragma unroll
                    for (int t = 0; t < T; ++t) {
                        sums.template select<16, 1>((R * T + t) * 16) += weights * columns[P % 2].template select<16, 1>(t * COLUMNS + I);
                    }
                });
            });
        });
    };

    rows.read(w[0], 0);
    x.read(columns[0], 0);
#pragma unroll 1
    for (int at = 0; at < N; at += 2 * STAGE) {
        if (at + STAGE < N) {
            rows.read(w[1], at + STAGE);
        }
        use(w[0], at);
        if (at + STAGE < N) {
            if (at + 2 * STAGE < N) {
                rows.read(w[0], at + 2 * STAGE);
            }
            use(w[1], at + STAGE);
        }
    }
}

// adds up v over a team, returns true in the thread that has the sum
template <int COUNT> static ESIMD_INLINE bool team_sum(sycl::nd_item<1> it, simd<float, COUNT> & v) {
    constexpr int BYTES = COUNT * sizeof(float);
    const int     team = it.get_local_range(0), member = it.get_local_id(0);
    if (team == 1) {
        return true;
    }
    if (member != 0) {
        slm_block_store<float, COUNT>(member * BYTES, v);
    }
    barrier();
    if (member != 0) {
        return false;
    }
    for (int m = 1; m < team; ++m) {
        v += slm_block_load<float, COUNT>(m * BYTES);
    }
    return true;
}

template <typename matrix_t, int N> struct stages {
    static constexpr int BYTES   = N * matrix_t::INPUT_BYTES > 256 ? 256 : 128;  // of a row, as many as the registers of a thread
    static constexpr int INPUTS  = BYTES / matrix_t::INPUT_BYTES;
    static constexpr int COLUMNS = INPUTS > 64 && matrix_t::INPUT_BYTES == 1 ? INPUTS / 4 : INPUTS / 2;
};

// out[token][row] = m[row] . x[token] for ROWS rows. The threads of a team have N inputs each.
template <int T, int N, int ROWS, typename matrix_t>
static ESIMD_INLINE void mul_rows(sycl::nd_item<1> it, const matrix_t & m, int row, const token_inputs & x, float * out, size_t out_stride) {
    using stage     = stages<matrix_t, N>;
    const int input = it.get_local_id(0) * N;

    matrix_rows<matrix_t, ROWS, N, stage::INPUTS> rows(m, row, input);
    token_columns<T, stage::COLUMNS>              columns(x, input);
    simd<float, ROWS * T * 16>                    sums = 0.0f;
    dot_rows<ROWS, T, N, stage::INPUTS, stage::COLUMNS>(rows, columns, sums);
    simd<float, ROWS * T> y = sum_neighbours<ROWS * T, 16>(sums);  // [row][token]
    if (team_sum(it, y)) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < x.n_tokens) {
                simd<float, ROWS> of_token = y.template select<ROWS, T>(t);
                block_store<float, ROWS>(out + t * out_stride + row, of_token);
            }
        }
    }
}

template <int T, int N, typename matrix_t> static sycl::event launch_mul_mat(sycl::queue & q, const matrix_t & m, const token_inputs & x, float * out, size_t out_stride) {
    const uint32_t team = m.n_inputs / N;
    return launch<stages<matrix_t, N>::BYTES>(q, sycl::nd_range<1>((size_t) m.n_rows / ROWS * team, team), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<MAX_TEAM * ROWS * T * sizeof(float)>();
        mul_rows<T, N, ROWS>(it, m, it.get_group(0) * ROWS, x, out, out_stride);
    });
}

// Several matrices with the same inputs. Weights of 2 bytes get half as many rows in a team, so all teams read the same number of bytes.
struct matrix_job {
    const void * data       = nullptr;
    float *      out        = nullptr;
    uint32_t     out_stride = 0;
    int          n_rows     = 0;
    bool         is_bf16    = false;  // or Q8_0

    int n_shares() const { return n_rows / (is_bf16 ? ROWS / 2 : ROWS); }
};

static constexpr int MAX_JOBS = 10;

struct matrix_jobs {
    matrix_job job[MAX_JOBS];
    int        n_inputs = 0;
};

template <int T, int N> static sycl::event launch_mul_mats(sycl::queue & q, const matrix_jobs & jobs, const token_inputs & x) {
    const uint32_t team    = jobs.n_inputs / N;
    size_t         n_teams = 0;
    for (const matrix_job & job : jobs.job) {
        n_teams += job.n_shares();
    }
    return launch<256>(q, sycl::nd_range<1>(n_teams * team, team), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<MAX_TEAM * ROWS * T * sizeof(float)>();
        int              share = it.get_group(0);
        const matrix_job job   = take_share(jobs.job, share);
        if (job.is_bf16) {
            mul_rows<T, N, ROWS / 2>(it, float_matrix<bf16_bits>(job.data, jobs.n_inputs, job.n_rows), share * (ROWS / 2), x, job.out, job.out_stride);
        } else {
            mul_rows<T, N, ROWS>(it, q8_0_matrix(job.data, jobs.n_inputs, job.n_rows), share * ROWS, x, job.out, job.out_stride);
        }
    });
}

}  // namespace ggml_sycl_dense

#endif  // GGML_SYCL_DENSE_KERNELS_HPP
