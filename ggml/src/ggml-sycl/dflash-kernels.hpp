#ifndef GGML_SYCL_DFLASH_KERNELS_HPP
#define GGML_SYCL_DFLASH_KERNELS_HPP

// The layers of a DFlash-2 drafter for a block of up to 8 tokens, with the weights in tiles (tiles.hpp).
//
// The attention and the FFN of a layer have the same frame: an RMS norm, a projection to the weights of two convolutions over neighbour tokens, the first convolution, then the block itself, the second convolution and the sum with the input. The launches are cut where all channels of a token must come together:
//
//   front        norm, projection, first convolution
//   projections  q, k and v, the steps of each head and the store in the cache
//   gated        silu(gate . x) * (up . x)
//   back         the last matrix of the block, second convolution, sum with the input
//
// The memory of the GPU is the limit, so all launches follow the same scheme. A group of threads has some tiles. A thread keeps one block of the inputs of all tokens in its registers and multiplies its tiles with it. Then the group adds up its partial sums in the local memory, and does the steps that follow in the graph on them.
// The launches hand their outputs over as integers, so the next one can start with its dot products.

#include "heads-kernels.hpp"
#include "moe-tiles-kernels.hpp"

namespace ggml_sycl_dflash {

using namespace ggml_sycl_tiles;
namespace xmx = ggml_sycl_xmx::esimd;
using ggml_sycl_heads::head_output;
using ggml_sycl_heads::head_steps;

static constexpr int TOKENS = 8;   // of a set, the lanes without a token repeat the last one
static constexpr int GROUP  = 32;  // threads of a core
static constexpr int WIDTH  = 8;   // blocks of the hidden state
static constexpr int LANES  = GROUP / WIDTH;

static constexpr int MAX_FEATURE_BLOCKS = 48;  // of the hidden states of the target, a multiple of 8
static constexpr int MAX_HIDDEN_BLOCKS  = 24;  // of a FFN, a multiple of 8

// 256 activations with one scale for each segment
struct packed_segments {
    int8_t  bytes[SEGMENTS][2][SEGMENT];  // [segment][high, low]
    int32_t sum[SEGMENTS];                // of the integers
    float   scale[SEGMENTS];
};

static_assert(sizeof(packed_segments) == 576);

// v * to_int as integers of 16 bits: [high, low]. Returns their sum.
static ESIMD_INLINE int32_t to_bytes(simd<float, SEGMENT> v, float to_int, simd<int8_t, 2 * SEGMENT> & bytes) {
    simd<int32_t, SEGMENT> i       = convert<int32_t>(simd<float, SEGMENT>(rnde<float>(simd<float, SEGMENT>(v * to_int))));
    simd<int32_t, SEGMENT> rounded = i + 128;
    bytes.template select<SEGMENT, 1>(0)       = rounded.template bit_cast_view<int8_t>().template select<SEGMENT, 4>(1);
    bytes.template select<SEGMENT, 1>(SEGMENT) = i.template bit_cast_view<int8_t>().template select<SEGMENT, 4>(0);
    return reduce<int32_t>(i, std::plus<>{});
}

static ESIMD_INLINE void pack_segment(simd<float, SEGMENT> v, int segment, packed_segments * to) {
    const float               peak = peak_of<SEGMENT>(v);
    simd<int8_t, 2 * SEGMENT> bytes;
    const int32_t             sum = to_bytes(v, peak > 0.0f ? INT16_PEAK / peak : 0.0f, bytes);
    block_store<uint32_t, 16>(reinterpret_cast<uint32_t *>(to->bytes[segment]), bytes.template bit_cast_view<uint32_t>());
    block_store<int32_t, 1>(to->sum + segment, simd<int32_t, 1>(sum));
    block_store<float, 1>(to->scale + segment, simd<float, 1>(peak * (1.0f / INT16_PEAK)));
}

// packed_segments in registers
struct segment_registers {
    simd<int8_t, 2 * QK_K> bytes;
    simd<int32_t, 16>      side;  // the sums, then the scales

    ESIMD_INLINE explicit segment_registers(simd<float, QK_K> v) {
        simd<float, SEGMENTS> peak   = max_neighbours<SEGMENTS, SEGMENT>(simd<float, QK_K>(abs<float>(v)));
        simd<float, SEGMENTS> to_int = (float) INT16_PEAK / peak;
        to_int.merge(simd<float, SEGMENTS>(0.0f), simd_mask<SEGMENTS>(peak == 0.0f));
        repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int             S = value;
            simd<int8_t, 2 * SEGMENT> of_segment;
            side[S] = to_bytes(v.template select<SEGMENT, 1>(S * SEGMENT), to_int[S], of_segment);
            bytes.template select<2 * SEGMENT, 1>(S * 2 * SEGMENT) = of_segment;
        });
        side.template bit_cast_view<float>().template select<SEGMENTS, 1>(SEGMENTS) = peak * (1.0f / INT16_PEAK);
    }

    ESIMD_INLINE void store_slm(uint32_t at) {
        slm_block_store<uint64_t, 64>(at, bytes.template bit_cast_view<uint64_t>());
        slm_block_store<int32_t, 16>(at + 2 * QK_K, side);
    }

    ESIMD_INLINE void store(packed_segments * to) {
        block_store<uint64_t, 64>(reinterpret_cast<uint64_t *>(to->bytes), bytes.template bit_cast_view<uint64_t>());
        block_store<int32_t, 16>(to->sum, side);
    }
};

// one block of the inputs of all tokens
struct block_of_tokens {
    simd<int8_t, 2 * QK_K> bytes[TOKENS];
    simd<float, 16>        factor[TOKENS];  // the sums of the activations of the segments, then the scales

    // x: [token][n_blocks]
    ESIMD_INLINE void read(const packed_segments * x, int n_tokens, int n_blocks, int block) {
        simd<int32_t, 16> side[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            const packed_segments * p = x + (t < n_tokens ? t : n_tokens - 1) * n_blocks + block;
            bytes[t]                  = load<int8_t, 2 * QK_K>(p->bytes);
            side[t]                   = block_load<int32_t, 16>(p->sum);
        }
        finish(side);
    }

    ESIMD_INLINE void read_slm(uint32_t at, int n_blocks, int block) {
        simd<int32_t, 16> side[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            const uint32_t     of_token = at + (t * n_blocks + block) * sizeof(packed_segments);
            simd<uint64_t, 64> words    = slm_block_load<uint64_t, 64>(of_token);
            bytes[t]                    = words.template bit_cast_view<int8_t>();
            side[t]                     = slm_block_load<int32_t, 16>(of_token + 2 * QK_K);
        }
        finish(side);
    }

  private:
    ESIMD_INLINE void finish(simd<int32_t, 16> (&side)[TOKENS]) {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            simd<float, SEGMENTS> scale                    = side[t].template bit_cast_view<float>().template select<SEGMENTS, 1>(SEGMENTS);
            simd<int32_t, SEGMENTS> sum                    = side[t].template select<SEGMENTS, 1>(0);
            factor[t].template select<SEGMENTS, 1>(0)        = convert<float>(sum) * scale;
            factor[t].template select<SEGMENTS, 1>(SEGMENTS) = scale;
        }
    }
};

// the dot products of segment S with all tokens: use(token, dots)
template <int S, typename F> static ESIMD_INLINE void dot_segment(simd<int8_t, SEGMENT * ROWS> w, block_of_tokens & x, const F & use) {
    repeat<TOKENS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int             M   = value;
        simd<int8_t, 2 * SEGMENT> a   = x.bytes[M].template select<2 * SEGMENT, 1>(S * 2 * SEGMENT);
        simd<int32_t, 2 * ROWS>   r   = xmx::dpas<8, 2, int32_t>(w, a);
        simd<int32_t, ROWS>       dot = r.template select<ROWS, 1>(0) * 256 + r.template select<ROWS, 1>(ROWS);
        simd<float, ROWS>         f   = convert<float>(dot) * (float) x.factor[M][SEGMENTS + S];
        use(value, f);
    });
}

// y[token][row] = the dot products of a block of a tile
template <typename block_q_t> static ESIMD_INLINE void multiply(tile_q45_k<block_q_t> & w, block_of_tokens & x, simd<float, TOKENS * ROWS> & y) {
    simd<uint32_t, SEGMENTS * ROWS> scale, min;
    simd<float, TOKENS * ROWS>      mins = 0.0f;
    y                                    = 0.0f;
    w.codes(scale, min);
    repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int     S = value;
        simd<float, ROWS> s = convert<float>(simd<uint32_t, ROWS>(scale.template select<ROWS, 1>(S * ROWS)));
        simd<float, ROWS> k = convert<float>(simd<uint32_t, ROWS>(min.template select<ROWS, 1>(S * ROWS)));
        dot_segment<S>(w.template quants<S>(), x, [&](auto token, simd<float, ROWS> dot) SYCL_ESIMD_FUNCTION {
            constexpr int M = token;
            y.template select<ROWS, 1>(M * ROWS) += dot * s;
            mins.template select<ROWS, 1>(M * ROWS) += k * (float) x.factor[M][S];
        });
    });
    simd<float, ROWS> d = w.block_scale(0), dmin = w.block_scale(1);
    repeat<TOKENS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int     M  = value;
        simd<float, ROWS> of = y.template select<ROWS, 1>(M * ROWS) * d;
        y.template select<ROWS, 1>(M * ROWS) = of - mins.template select<ROWS, 1>(M * ROWS) * dmin;
    });
}

static ESIMD_INLINE void multiply(tile_q6_k & w, block_of_tokens & x, simd<float, TOKENS * ROWS> & y) {
    // the bytes of the first half of a segment, each half has its own scale
    simd<uint32_t, SEGMENT / 2> first = 0;
    first.template select<4, 1>(0)    = ~0u;
    first.template select<4, 1>(8)    = ~0u;
    y                                 = 0.0f;
    repeat<SEGMENTS>([&](auto segment) SYCL_ESIMD_FUNCTION {
        constexpr int                S  = segment;
        simd<int8_t, SEGMENT * ROWS> q  = w.quants<S>() - int8_t(32);
        simd<int16_t, ROWS>          s0 = w.scale(2 * S), s1 = w.scale(2 * S + 1);
        repeat<TOKENS>([&](auto token) SYCL_ESIMD_FUNCTION {
            constexpr int               M    = token;
            simd<uint32_t, SEGMENT / 2> both = x.bytes[M].template bit_cast_view<uint32_t>().template select<SEGMENT / 2, 1>(S * SEGMENT / 2);
            simd<uint32_t, SEGMENT>     a;
            a.template select<SEGMENT / 2, 1>(0)           = both & first;
            a.template select<SEGMENT / 2, 1>(SEGMENT / 2) = both & ~first;
            simd<int8_t, 4 * SEGMENT> halves               = a.template bit_cast_view<int8_t>();
            simd<int32_t, 4 * ROWS>   r                    = xmx::dpas<8, 4, int32_t>(q, halves);
            simd<int32_t, ROWS>       high                 = r.template select<ROWS, 1>(0 * ROWS) * s0 + r.template select<ROWS, 1>(2 * ROWS) * s1;
            simd<int32_t, ROWS>       low                  = r.template select<ROWS, 1>(1 * ROWS) * s0 + r.template select<ROWS, 1>(3 * ROWS) * s1;
            simd<float, ROWS>         dot                  = convert<float>(high) * 256.0f + convert<float>(low);
            y.template select<ROWS, 1>(M * ROWS) += dot * (float) x.factor[M][SEGMENTS + S];
        });
    });
    simd<float, ROWS> d = convert<float>(w.block_scale);
    repeat<TOKENS>([&](auto token) SYCL_ESIMD_FUNCTION {
        constexpr int M = token;
        y.template select<ROWS, 1>(M * ROWS) *= d;
    });
}

static ESIMD_INLINE void multiply(tile_q8_0 & w, block_of_tokens & x, simd<float, TOKENS * ROWS> & y) {
    y = 0.0f;
    repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int     S = value;
        simd<float, ROWS> s = w.template scale<S>();
        dot_segment<S>(w.template quants<S>(), x, [&](auto token, simd<float, ROWS> dot) SYCL_ESIMD_FUNCTION {
            constexpr int M = token;
            y.template select<ROWS, 1>(M * ROWS) += dot * s;
        });
    });
}

// The dot products of the tiles of a group with each block of the inputs, in the local memory: [token][tile][block][ROWS]. The number of blocks is a multiple of 8.
struct partial_sums {
    uint32_t start;  // bytes
    int      n_tiles;
    int      n_blocks;

    static constexpr uint32_t size(int n_tiles, int n_blocks) { return TOKENS * n_tiles * n_blocks * ROWS * sizeof(float); }

    ESIMD_INLINE uint32_t at(int token, int tile, int block) const { return start + ((token * n_tiles + tile) * n_blocks + block) * ROWS * sizeof(float); }

    ESIMD_INLINE void put(int tile, int block, simd<float, TOKENS * ROWS> & y) const {
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            slm_block_store<float, ROWS>(at(t, tile, block), y.template select<ROWS, 1>(t * ROWS));
        }
    }

    ESIMD_INLINE simd<float, ROWS> get(int token, int tile) const {
        simd<float, ROWS> sum = 0.0f;
#pragma unroll 1
        for (int b = 0; b < n_blocks; b += 8) {
            simd<uint64_t, 4 * ROWS> words = slm_block_load<uint64_t, 4 * ROWS>(at(token, tile, b));
            sum += sum_rows<8, ROWS>(simd<float, 8 * ROWS>(words.template bit_cast_view<float>()));
        }
        return sum;
    }
};

// What a thread does in the product of the tiles of its group: `rounds` blocks of the inputs, for each of them `own` tiles. With more than one round it is an even number of tiles.
struct share {
    int block;        // the first one
    int next_block;   // distance to the one of the next round
    int rounds;
    int tile;         // the first one, within the group
    int own;
};

// Puts the products of a thread in the sums. address(i) is tile i of the group. Loads the first weights, then calls start(), and has the next weights on their way while it computes.
template <typename tile_t, typename A, typename S, typename I>
static ESIMD_INLINE void multiply_tiles(const share & mine, const partial_sums & sums, const A & address, const S & start, const I & read_inputs) {
    tile_t     a, b;
    int        coming_round = 0, coming = 0;
    const auto read_next = [&](tile_t & w) SYCL_ESIMD_FUNCTION {
        if (coming_round < mine.rounds) {
            w.read(address(mine.tile + coming), sums.n_blocks, mine.block + coming_round * mine.next_block);
            if (++coming == mine.own) {
                coming = 0;
                ++coming_round;
            }
        }
    };
    read_next(a);
    read_next(b);
    start();
#pragma unroll 1
    for (int round = 0; round < mine.rounds; ++round) {
        const int       block = mine.block + round * mine.next_block;
        block_of_tokens x;
        read_inputs(x, block);
        const auto use = [&](tile_t & w, int i) SYCL_ESIMD_FUNCTION {
            simd<float, TOKENS * ROWS> y;
            multiply(w, x, y);
            sums.put(mine.tile + i, block, y);
        };
#pragma unroll 1
        for (int i = 0; i < mine.own; i += 2) {
            use(a, i);
            read_next(a);
            if (i + 1 < mine.own) {
                use(b, i + 1);
                read_next(b);
            }
        }
    }
}

// 1 / rms of n values, from the sums of their squares
template <int N> static ESIMD_INLINE float rms_factor(simd<float, N> squares, int n, float eps) {
    simd<float, 1> mean = reduce<float>(squares, std::plus<>{}) / n + eps;
    return rsqrt(mean)[0];
}

struct conv_front {
    expert_tiles      projection;  // rows [channel group, tap, side]
    const float *     x        = nullptr;  // [channels, n_tokens]
    const float *     gamma    = nullptr;  // of the norm
    const float *     base     = nullptr;  // [channels, tap, side]
    float *           dynamic  = nullptr;  // [rows of the projection, n_tokens]
    packed_segments * out      = nullptr;  // [WIDTH, n_tokens]
    float             eps      = 0.0f;
    int               n_tokens = 0;
};

// A group computes the convolution of 256 channels, so it needs a tile of the projection for each tap and side. Every tile needs all channels.
template <typename tile_t> static sycl::event launch_front(sycl::queue & q, const conv_front & c) {
    constexpr int      TILES    = LANES, CHANNELS = WIDTH * QK_K, PART = QK_K / LANES;
    constexpr uint32_t FLOATS   = sizeof(float);
    constexpr uint32_t SQUARES  = TOKENS * WIDTH * sizeof(packed_segments);  // [token][block], behind the packed inputs
    constexpr uint32_t WEIGHTS  = SQUARES + TOKENS * WIDTH * FLOATS;         // [tile][token][ROWS]
    constexpr uint32_t SUMS     = WEIGHTS + TILES * TOKENS * ROWS * FLOATS;
    return launch<256>(q, sycl::nd_range<1>(WIDTH * GROUP, GROUP), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<SUMS + partial_sums::size(TILES, WIDTH)>();
        const int          channels = it.get_group(0), member = it.get_local_id(0), column = member % WIDTH, lane = member / WIDTH;
        const partial_sums sums{ SUMS, TILES, WIDTH };

        tile_t w;
        w.read(c.projection.tile(0, lane * WIDTH + channels), WIDTH, column);

        // what the thread needs in the end: PART channels of one token and of the one before
        const int          token = column, first = channels * QK_K + lane * PART;
        const float *      row   = c.x + (token < c.n_tokens ? token : 0) * CHANNELS + first;
        simd<float, PART> gamma = block_load<float, PART>(c.gamma + first), base0 = block_load<float, PART>(c.base + first), base1 = block_load<float, PART>(c.base + CHANNELS + first);
        simd<float, PART> now = block_load<float, PART>(row), before = block_load<float, PART>(row - (token > 0 && token < c.n_tokens ? CHANNELS : 0));

        // the normed inputs as integers, without the factor of the token
        simd<float, QK_K> of_block = load_block(c.gamma + column * QK_K);
        repeat<TOKENS / LANES>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int     K = value;
            const int         t = lane * (TOKENS / LANES) + K, at = t * WIDTH + column;
            simd<float, QK_K> v = load_block(c.x + (t < c.n_tokens ? t : c.n_tokens - 1) * CHANNELS + column * QK_K);
            slm_block_store<float, 1>(SQUARES + at * FLOATS, simd<float, 1>(reduce<float>(simd<float, QK_K>(v * v), std::plus<>{})));
            segment_registers(simd<float, QK_K>(v * of_block)).store_slm(at * sizeof(packed_segments));
        });
        barrier();

        block_of_tokens            x;
        simd<float, TOKENS * ROWS> y;
        x.read_slm(0, WIDTH, column);
        multiply(w, x, y);
        sums.put(lane, column, y);
        simd<float, WIDTH> squares_now    = slm_block_load<float, WIDTH>(SQUARES + token * WIDTH * FLOATS);
        simd<float, WIDTH> squares_before = slm_block_load<float, WIDTH>(SQUARES + (token > 0 ? token - 1 : 0) * WIDTH * FLOATS);
        const float        factor         = rms_factor(squares_now, CHANNELS, c.eps);
        const float        factor_before  = token > 0 ? rms_factor(squares_before, CHANNELS, c.eps) : 0.0f;
        barrier();

        simd<float, ROWS> weights = sums.get(token, lane) * factor;
        slm_block_store<float, ROWS>(WEIGHTS + (lane * TOKENS + token) * ROWS * FLOATS, weights);
        barrier();
        if (token >= c.n_tokens) {
            return;
        }
        block_store<float, ROWS>(c.dynamic + ((size_t) token * c.projection.n_tiles + lane * WIDTH + channels) * ROWS, weights);

        constexpr int      IN_PART = PART / ROWS;  // channel groups
        const uint32_t     at      = WEIGHTS + (token * ROWS + lane * IN_PART) * FLOATS;
        simd<float, IN_PART> tap0 = slm_block_load<float, IN_PART>(at), tap1 = slm_block_load<float, IN_PART>(at + TOKENS * ROWS * FLOATS);
        base0 += tap0.template replicate_vs_w_hs<IN_PART, 1, ROWS, 0>(0);
        base1 += tap1.template replicate_vs_w_hs<IN_PART, 1, ROWS, 0>(0);
        simd<float, PART> out = now * gamma * factor * base0 + before * gamma * factor_before * base1;
        packed_segments * to  = c.out + token * WIDTH + channels;
        repeat<PART / SEGMENT>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I = value;
            pack_segment(out.template select<SEGMENT, 1>(I * SEGMENT), lane * (PART / SEGMENT) + I, to);
        });
    });
}

// a matrix from the hidden state to heads of 128 values
struct head_projection {
    static constexpr int DIM = 128, TILES = DIM / ROWS;

    expert_tiles w;
    head_steps   steps;
    head_output  out;
    int32_t      n_heads = 0;
    int32_t      is_q8_0 = 0;

    int n_shares() const { return n_heads; }
};

// packed inputs [WIDTH, n_tokens]. With squares they still need the factor of an RMS norm: [WIDTH * SEGMENTS, n_tokens], the sums of the squares of each segment.
struct packed_inputs {
    const packed_segments * data;
    int                     n_tokens;
    const float *           squares = nullptr;
    float                   eps     = 0.0f;
};

// a group for each head and each set of tokens
template <typename tile_t, int N> static sycl::event launch_projections(sycl::queue & q, const head_projection (&jobs)[N], const packed_inputs & x) {
    struct arguments {
        head_projection jobs[N];
    } a;
    size_t n_heads = 0;
    for (int j = 0; j < N; ++j) {
        a.jobs[j] = jobs[j];
        n_heads += jobs[j].n_heads;
    }
    const size_t n_sets = (x.n_tokens + TOKENS - 1) / TOKENS;
    return launch<256>(q, sycl::nd_range<2>({ n_sets, n_heads * GROUP }, { 1, GROUP }), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        constexpr int DIM = head_projection::DIM, TILES = head_projection::TILES;
        slm_init<partial_sums::size(TILES, WIDTH)>();
        const int          first = it.get_group(0) * TOKENS, member = it.get_local_id(1), token = first + member;
        int                head = it.get_group(1);
        const head_projection p = take_share(a.jobs, head);
        const partial_sums    sums{ 0, TILES, WIDTH };
        const share           mine{ member % WIDTH, 0, 1, member / WIDTH * (TILES / LANES), TILES / LANES };
        const auto         address = [&](int i) SYCL_ESIMD_FUNCTION { return p.w.tile(0, head * TILES + i); };
        const auto         inputs  = [&](block_of_tokens & to, int block) SYCL_ESIMD_FUNCTION { to.read(x.data + first * WIDTH, x.n_tokens - first, WIDTH, block); };
        const auto         none    = []() SYCL_ESIMD_FUNCTION {};
        if (p.is_q8_0) {
            multiply_tiles<tile_q8_0>(mine, sums, address, none, inputs);
        } else {
            multiply_tiles<tile_t>(mine, sums, address, none, inputs);
        }
        barrier();
        if (member >= TOKENS || token >= x.n_tokens) {
            return;
        }

        ggml_sycl_heads::step_tables<DIM> tables(p.steps, token, x.n_tokens);
        simd<int64_t, 1>                  row = ggml_sycl_heads::row_of(p.out, token);
        simd<float, DIM>                  v;
        repeat<TILES>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I = value;
            v.template select<ROWS, 1>(I * ROWS) = sums.get(member, I);
        });
        if (x.squares != nullptr) {
            constexpr int N_SQUARES = WIDTH * SEGMENTS;
            v *= rms_factor(load<float, N_SQUARES>(x.squares + token * N_SQUARES), WIDTH * QK_K, x.eps);
        }
        ggml_sycl_heads::run_steps(v, p.steps, tables);
        ggml_sycl_heads::write(v, p.out, head, row[0]);
    });
}

// out: [blocks of the rows, n_tokens]. A group has `n_tiles` tiles of the gate and the same ones of up, a multiple of LANES and an even number.
template <typename tile_t>
static sycl::event launch_gated(sycl::queue & q, const expert_tiles & gate, const expert_tiles & up, int n_tiles, const packed_segments * x, int n_tokens, packed_segments * out) {
    constexpr int MAX_TILES = 12;
    return launch<256>(q, sycl::nd_range<1>((size_t) gate.n_tiles / n_tiles * GROUP, GROUP), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<partial_sums::size(2 * MAX_TILES, WIDTH)>();
        const int          member = it.get_local_id(0), first = it.get_group(0) * n_tiles;
        const partial_sums sums{ 0, 2 * n_tiles, WIDTH };  // the tiles of gate and up take turns
        const int          own = 2 * n_tiles / LANES;
        multiply_tiles<tile_t>(share{ member % WIDTH, 0, 1, member / WIDTH * own, own }, sums,
                               [&](int i) SYCL_ESIMD_FUNCTION {
                                   const uint8_t * of_gate = gate.tile(0, first + i / 2), * of_up = up.tile(0, first + i / 2);
                                   return i % 2 == 0 ? of_gate : of_up;
                               },
                               []() SYCL_ESIMD_FUNCTION {},
                               [&](block_of_tokens & to, int block) SYCL_ESIMD_FUNCTION { to.read(x, n_tokens, WIDTH, block); });
        barrier();
        const int n_segments = n_tiles / 2;  // of the output
#pragma unroll 1
        for (int unit = member; unit < n_segments * TOKENS; unit += GROUP) {
            const int token = unit % TOKENS, i = unit / TOKENS, segment = first / 2 + i;
            if (token < n_tokens) {
                simd<float, SEGMENT> g, u;
                repeat<SEGMENT / ROWS>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int R = value;
                    g.template select<ROWS, 1>(R * ROWS) = sums.get(token, 4 * i + 2 * R);
                    u.template select<ROWS, 1>(R * ROWS) = sums.get(token, 4 * i + 2 * R + 1);
                });
                pack_segment(swiglu<SEGMENT>(g, u), segment % SEGMENTS, out + token * (gate.n_tiles / HALVES) + segment / SEGMENTS);
            }
        }
    });
}

struct conv_back {
    expert_tiles            w;                    // a tile for each channel group
    const packed_segments * packed   = nullptr;   // [w.n_blocks, n_tokens], or
    const float *           x        = nullptr;   // [WIDTH * QK_K, n_tokens]
    const float *           dynamic  = nullptr;   // [channel group, tap, side, n_tokens]
    const float *           base     = nullptr;   // [channels, tap, side]
    const float *           residual = nullptr;   // [channels, n_tokens]
    float *                 out      = nullptr;   // [channels, n_tokens]
    int                     n_tokens = 0;
};

// The group has 4 tiles. For wide inputs each thread multiplies all of them with its block, else the lanes take one each.
template <typename tile_t> static sycl::event launch_back(sycl::queue & q, const conv_back & c) {
    constexpr int      TILES = LANES;
    constexpr uint32_t SUMS  = TOKENS * WIDTH * sizeof(packed_segments);  // behind the inputs that the group packs
    const int          team  = c.w.n_blocks == WIDTH ? GROUP : c.w.n_blocks;
    return launch<256>(q, sycl::nd_range<1>((size_t) c.w.n_tiles / TILES * team, team), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<SUMS + partial_sums::size(TILES, MAX_HIDDEN_BLOCKS)>();
        const int          member = it.get_local_id(0), first = it.get_group(0) * TILES, n_blocks = c.w.n_blocks;
        const partial_sums sums{ SUMS, TILES, n_blocks };
        const bool         has_lanes = n_blocks == WIDTH;
        const share        mine{ has_lanes ? member % WIDTH : member, 0, 1, has_lanes ? member / WIDTH : 0, has_lanes ? 1 : TILES };
        const auto         pack_inputs = [&]() SYCL_ESIMD_FUNCTION {
            if (c.x != nullptr) {
#pragma unroll 1
                for (int i = member; i < TOKENS * WIDTH; i += GROUP) {
                    const int t = i / WIDTH, block = i % WIDTH;
                    segment_registers(load_block(c.x + ((t < c.n_tokens ? t : c.n_tokens - 1) * WIDTH + block) * QK_K)).store_slm(i * sizeof(packed_segments));
                }
                barrier();
            }
        };
        const auto read_inputs = [&](block_of_tokens & to, int block) SYCL_ESIMD_FUNCTION {
            if (c.x != nullptr) {
                to.read_slm(0, WIDTH, block);
            } else {
                to.read(c.packed, c.n_tokens, n_blocks, block);
            }
        };
        multiply_tiles<tile_t>(mine, sums, [&](int i) SYCL_ESIMD_FUNCTION { return c.w.tile(0, first + i); }, pack_inputs, read_inputs);

        // two tokens of a tile
        const int token = member % (TOKENS / 2) * 2, i = member / (TOKENS / 2), group = first + i, n_groups = c.w.n_tiles, channels = n_groups * ROWS;
        if (i >= TILES || token >= c.n_tokens) {
            barrier();
            return;
        }
        const float *         base = c.base + (2 * n_groups + group) * ROWS;  // of the second side
        const float *         rest = c.residual + (size_t) token * channels + group * ROWS;
        const bool            two  = token + 1 < c.n_tokens;
        simd<float, ROWS>     base0 = block_load<float, ROWS>(base), base1 = block_load<float, ROWS>(base + channels);
        simd<float, 2 * ROWS> y;
        y.template select<ROWS, 1>(0)    = block_load<float, ROWS>(rest);
        y.template select<ROWS, 1>(ROWS) = block_load<float, ROWS>(rest + channels, simd_mask<1>(two));
        simd<float, 4> weights = load_some<4>(c.dynamic + (size_t) token * 4 * n_groups, 2 * n_groups + group, n_groups, 2, 0.0f);
        simd<float, 4> weights_next = load_some<4>(c.dynamic + (size_t) (token + (two ? 1 : 0)) * 4 * n_groups, 2 * n_groups + group, n_groups, 2, 0.0f);
        barrier();
        simd<float, ROWS> before = 0.0f, now = sums.get(token, i), next = sums.get(token + 1, i);
        if (token > 0) {
            before = sums.get(token - 1, i);
        }
        y.template select<ROWS, 1>(0) += now * (base0 + (float) weights[0]) + before * (base1 + (float) weights[1]);
        y.template select<ROWS, 1>(ROWS) += next * (base0 + (float) weights_next[0]) + now * (base1 + (float) weights_next[1]);
        float * to = c.out + (size_t) token * channels + group * ROWS;
        block_store<float, ROWS>(to, y.template select<ROWS, 1>(0));
        block_store<float, ROWS>(to + channels, y.template select<ROWS, 1>(ROWS), simd_mask<1>(two));
    });
}

// rows of x as integers, a thread for each block: out [n_blocks, n_tokens]
static sycl::event launch_pack_rows(sycl::queue & q, const float * x, size_t stride, const int32_t * rows, int n_tokens, int n_blocks, packed_segments * out) {
    return launch<128>(q, sycl::range<2>(n_tokens, n_blocks), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        const int token = it.get_group(0), block = it.get_group(1);
        segment_registers(load_block(x + (size_t) load_one(rows + token) * stride + block * QK_K)).store(out + token * n_blocks + block);
    });
}

// The features of the target to the hidden state: w . x and the first steps of an RMS norm. The rest of the norm needs all channels: the sums of the squares go to the next launch.
template <typename tile_t>
static sycl::event launch_features(sycl::queue & q, const expert_tiles & w, const packed_segments * x, int n_tokens, const float * gamma, packed_segments * out, float * squares) {
    constexpr int TILES = 4;
    const int     rounds = (w.n_blocks + GROUP - 1) / GROUP, team = w.n_blocks / rounds;
    const size_t  n_sets = (n_tokens + TOKENS - 1) / TOKENS;
    return launch<256>(q, sycl::nd_range<2>({ n_sets, (size_t) w.n_tiles / TILES * team }, { 1, (size_t) team }), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        slm_init<partial_sums::size(TILES, MAX_FEATURE_BLOCKS)>();
        const int          start = it.get_group(0) * TOKENS, first = it.get_group(1) * TILES, member = it.get_local_id(1);
        const partial_sums sums{ 0, TILES, w.n_blocks };
        multiply_tiles<tile_t>(share{ member, team, rounds, 0, TILES }, sums,
                               [&](int i) SYCL_ESIMD_FUNCTION { return w.tile(0, first + i); },
                               []() SYCL_ESIMD_FUNCTION {},
                               [&](block_of_tokens & to, int block) SYCL_ESIMD_FUNCTION { to.read(x + (size_t) start * w.n_blocks, n_tokens - start, w.n_blocks, block); });
        barrier();
        constexpr int IN_GROUP = TILES * ROWS / SEGMENT;
#pragma unroll 1
        for (int unit = member; unit < IN_GROUP * TOKENS; unit += team) {
            const int t = unit % TOKENS, i = unit / TOKENS, segment = first / 2 + i, token = start + t;
            if (token < n_tokens) {
                simd<float, SEGMENT> v;
                v.template select<ROWS, 1>(0)    = sums.get(t, 2 * i);
                v.template select<ROWS, 1>(ROWS) = sums.get(t, 2 * i + 1);
                block_store<float, 1>(squares + (size_t) token * (w.n_tiles / 2) + segment, simd<float, 1>(reduce<float>(simd<float, SEGMENT>(v * v), std::plus<>{})));
                v *= block_load<float, SEGMENT>(gamma + segment * SEGMENT);
                pack_segment(v, segment % SEGMENTS, out + (size_t) token * (w.n_tiles / HALVES) + segment / SEGMENTS);
            }
        }
    });
}

// The scores of all pairs of a candidate and the one before it: sum over r of next[r] * previous[r] * gate[r], plus the logit of the candidate.
struct selector {
    const int32_t * tokens           = nullptr;  // the first one of a block comes before the candidates of position 1
    const int32_t * candidates       = nullptr;  // [K, n_tokens]
    const float *   logits           = nullptr;  // [K, n_tokens]
    const float *   gate             = nullptr;  // [RANK, n_tokens]
    const uint8_t * previous         = nullptr;  // rows of Q8_0, [RANK, vocabulary]
    const uint8_t * next             = nullptr;
    float *         out              = nullptr;  // [width, n_positions, n_blocks]: the candidates, then the scores [K next, K previous], then zeros. The row of the first token is empty.
    int             width            = 0;
    int             n_blocks         = 0;
    int             n_positions      = 0;        // of a block that have a row in the output
    int             tokens_per_block = 0;
    int             pos_per_block    = 0;        // rows per block in candidates/logits/gate
    int             pos_off          = 0;        // 1 when anchor position 0 is omitted from candidates/logits/gate
};

// a team for each position, a thread for each candidate of the position before
template <int K, int RANK> static sycl::event launch_selector(sycl::queue & q, const selector & s) {
    constexpr int WORDS = ggml_sycl_heads::Q8_0_WORDS<RANK> / 2, USED = K + K * K;
    constexpr int CHUNK = K <= 16 ? K : 8;
    static_assert(K % CHUNK == 0);
    return launch<256>(q, sycl::nd_range<3>({ (size_t) s.n_blocks, (size_t) s.n_positions, K }, { 1, 1, K }), [=](sycl::nd_item<3> it) SYCL_ESIMD_FUNCTION {
        const int block = it.get_group(0), position = it.get_group(1), member = it.get_local_id(2);
        const int first = block * s.tokens_per_block;
        const int row_cur = block * s.pos_per_block + (position - s.pos_off);
        float *   row   = s.out + (size_t) (block * s.n_positions + position) * s.width;
#pragma unroll 1
        for (int at = (position > 0 ? USED : 0) + member * 16; at < s.width; at += K * 16) {
            block_store<float, 16>(row + at, simd<float, 16>(0.0f));
        }
        if (position == 0) {
            return;
        }
        const auto read_row = [&](const uint8_t * table, int id) SYCL_ESIMD_FUNCTION { return load<uint32_t, WORDS>(table + (size_t) id * WORDS * 4); };

        simd<int32_t, K>    ids    = block_load<int32_t, K>(s.candidates + row_cur * K);
        simd<int32_t, 1>    before = block_load<int32_t, 1>(position > 1 ? s.candidates + (row_cur - 1) * K + member : s.tokens + first);
        simd<float, RANK>   gate   = load<float, RANK>(s.gate + row_cur * RANK);
        simd<float, K>      scores = block_load<float, K>(s.logits + row_cur * K);
        simd<uint32_t, WORDS>     mine = read_row(s.previous, before[0]);
        gate *= ggml_sycl_heads::from_q8_0<RANK>(mine);
        repeat<K / CHUNK>([&](auto chunk_val) SYCL_ESIMD_FUNCTION {
            constexpr int BASE = chunk_val * CHUNK;
            simd<uint32_t, CHUNK * WORDS> rows;
            repeat<CHUNK>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int I = value;
                rows.template select<WORDS, 1>(I * WORDS) = read_row(s.next, ids[BASE + I]);
            });
            repeat<CHUNK>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int     I        = value;
                simd<float, RANK> products = ggml_sycl_heads::from_q8_0<RANK>(rows.template select<WORDS, 1>(I * WORDS)) * gate;
                scores[BASE + I] += reduce<float>(products, std::plus<>{});
            });
        });
        if (member == 0) {
            block_store<float, K>(row, convert<float>(ids));
        }
        block_store<float, K>(row + K + member * K, scores);
    });
}

}  // namespace ggml_sycl_dflash

#endif  // GGML_SYCL_DFLASH_KERNELS_HPP
