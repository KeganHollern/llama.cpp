#ifndef GGML_SYCL_HYPER_CONNECTION_KERNELS_HPP
#define GGML_SYCL_HYPER_CONNECTION_KERNELS_HPP

// Hyper-connections for up to 8 tokens: from the output of a block to the input of the next one. The residual has 4 streams s:
//
//   x[s]  = residual[s] + factor * sigmoid(post[s]) * out
//   xn[s] = gamma[s] * x[s] / rms(x[s])
//   low   = scale * down . xn
//   mixed = scale * the sum of xn[s] * sigmoid(up[s] . silu(low)) over the streams
//
// `down` can have 4 rows more than `up` has inputs. Their results are `post` of the next connection.
//
// This takes two launches. The weights are in tiles. A thread asks for its weights first and prepares the inputs while they are on the way. A launch that computes leaves the memory idle, so it already brings the first weights of the next launch into the L2.

#include "tiles.hpp"

namespace ggml_sycl_hyper_connection {

using namespace ggml_sycl_tiles;

static constexpr int MAX_TOKENS = 8;
static constexpr int STREAMS    = 4;
static constexpr int N_EMBD     = 2048;
static constexpr int N_LOW      = QK_K;            // inputs of `up`
static constexpr int N_REST     = REST;            // rows of `down` behind these, one for each stream
static constexpr int PARTS      = N_EMBD / QK_K;   // blocks of a stream
static constexpr int BLOCKS     = STREAMS * PARTS;
static constexpr int LOW_TILES  = N_LOW / ROWS;
static constexpr int LOW_STRIDE = N_LOW + ROWS;
static constexpr int TILE_BYTES = tile_q8_0::WORDS * ROWS * sizeof(uint32_t);  // of one block

// A team of launch_down() has one stream and 4 tiles, a thread for each block of them. So it reads and packs its inputs only once.
static constexpr int TEAM_TILES = 4;
static constexpr int DOWN_TEAM  = TEAM_TILES * PARTS;

// A team of launch_up() has 4 tiles of each stream, a thread for each of them
static constexpr int UP_PARTS  = 4;
static constexpr int UP_TEAM   = UP_PARTS * STREAMS;
static constexpr int UP_GROUPS = STREAMS * N_EMBD / ROWS / UP_TEAM;

static constexpr size_t FETCH_UP = 1536 << 10;  // bytes of `up` that launch_down() brings into the L2, more of them slow it down

struct hyper_connection {
    int           n_tokens;
    const float * residual;  // [N_EMBD, STREAMS, n_tokens]
    const float * out;       // [N_EMBD, n_tokens], null: x is the residual
    size_t        out_stride;
    const float * post;      // [STREAMS, n_tokens]
    size_t        post_stride;
    float         factor;
    float *       x;         // [N_EMBD, STREAMS, n_tokens], must not overlap the inputs

    const float *   gamma;   // [N_EMBD, STREAMS]
    float           eps;
    float           scale;
    const uint8_t * down;    // tiles of N_LOW rows, then the tile of the rest
    bool            has_rest;
    const uint8_t * up;      // tiles
    float *         low;     // [N_LOW + N_REST, n_tokens], null if nothing else reads it
    size_t          low_stride;
    float *         mixed;   // [N_EMBD, n_tokens]
    size_t          mixed_stride;

    // from the first launch to the second one
    float * inverse_rms;  // [STREAMS, n_tokens]
    float * low_sums;     // [LOW_STRIDE, STREAMS, n_tokens]: `low` with the inputs of one stream

    // weights of the launch behind these two
    const uint8_t * next;
    size_t          next_bytes;
};

// brings weights into the L2, a part of them for each of n threads
static ESIMD_INLINE void fetch(const uint8_t * weights, size_t n_bytes, int thread, int n_threads) {
    constexpr int SIZE = 256;
    for (size_t at = (size_t) thread * SIZE; at + SIZE <= n_bytes; at += (size_t) n_threads * SIZE) {
        prefetch<uint64_t, SIZE / 8>(reinterpret_cast<const uint64_t *>(weights + at), properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> });
    }
}

static ESIMD_INLINE float sum_of_squares(simd<float, QK_K> v) {
    simd<float, 16> sums = 0.0f;
#pragma unroll
    for (int i = 0; i < QK_K; i += 16) {
        sums += v.template select<16, 1>(i) * v.template select<16, 1>(i);
    }
    return reduce<float>(sums, std::plus<>{});
}

// x of a token for the channels of a block. Several teams compute the same ones, one of them stores the result.
static ESIMD_INLINE simd<float, QK_K> updated(const hyper_connection & hc, int token, int stream, int block, bool store) {
    const size_t      at = (size_t) (token * STREAMS + stream) * N_EMBD + block * QK_K;
    simd<float, QK_K> x  = load_block(hc.residual + at);
    if (hc.out != nullptr) {
        simd<float, QK_K> out    = load_block(hc.out + token * hc.out_stride + block * QK_K);
        simd<float, 1>    weight = sigmoid<1>(block_load<float, 1>(hc.post + token * hc.post_stride + stream)) * hc.factor;
        x += out * (float) weight[0];
        if (store) {
#pragma unroll
            for (int i = 0; i < QK_K; i += 64) {
                block_store<float, 64>(hc.x + at + i, x.template select<64, 1>(i));
            }
        }
    }
    return x;
}

// The local memory of launch_down(). It starts with the packed inputs [token][block], the places of the others are in floats.
struct down_memory {
    static constexpr int SQUARES = MAX_TOKENS * PARTS * sizeof(packed_block) / sizeof(float);  // [token][block]
    static constexpr int SUMS    = SQUARES + MAX_TOKENS * PARTS;                               // [token][tile][block][row]
    static constexpr int SIZE    = SUMS + MAX_TOKENS * DOWN_TEAM * ROWS;

    static int sums(int token, int tile, int block) { return SUMS + ((token * TEAM_TILES + tile) * PARTS + block) * ROWS; }
};

template <int T> static sycl::event launch_down(sycl::queue & q, const hyper_connection & hc) {
    const int n_tiles = LOW_TILES + hc.has_rest, n_teams = (n_tiles + TEAM_TILES - 1) / TEAM_TILES;  // for each stream
    return launch<256>(q, sycl::nd_range<2>(sycl::range<2>(n_teams, STREAMS * DOWN_TEAM), sycl::range<2>(1, DOWN_TEAM)), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        using local = down_memory;
        slm_init<local::SIZE * sizeof(float)>();
        const int team = it.get_group(0), stream = it.get_group(1), tile = it.get_local_id(1) / PARTS, block = it.get_local_id(1) % PARTS;
        const int i_tile = team * TEAM_TILES + tile;  // the last team can have less than TEAM_TILES tiles

        tile_q8_0 w;
        if (i_tile < LOW_TILES) {
            w.read(hc.down + (size_t) i_tile * BLOCKS * TILE_BYTES, BLOCKS, stream * PARTS + block);
        } else if (i_tile < n_tiles) {
            w.read_rest(hc.down + (size_t) LOW_TILES * BLOCKS * TILE_BYTES, stream * PARTS + block);
        }

        simd<float, QK_K> gamma = load_block(hc.gamma + stream * N_EMBD + block * QK_K);
        for (int t = tile; t < T; t += TEAM_TILES) {
            simd<float, QK_K> x = updated(hc, t, stream, block, team == 0);
            pack_slm(x * gamma, t * PARTS + block);
            slm_block_store<float, 1>((local::SQUARES + t * PARTS + block) * sizeof(float), simd<float, 1>(sum_of_squares(x)));
        }
        fetch(hc.up, FETCH_UP, it.get_global_linear_id(), n_teams * STREAMS * DOWN_TEAM);
        barrier();
        if (i_tile >= n_tiles) {
            barrier();
            return;
        }

        block_input<T>        in;
        simd<float, T * ROWS> y = 0.0f;
        in.read_slm(PARTS, block);
        w.template add<T>(in, y);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            store_slm<ROWS>(local::sums(t, tile, block), simd<float, ROWS>(y.template select<ROWS, 1>(t * ROWS)));
        }
        barrier();

        // a thread for each tile and token
        if (block < T) {
            simd<float, ROWS>  sum     = sum_rows<PARTS, ROWS>(load_slm<PARTS * ROWS>(local::sums(block, tile, 0)));
            simd<float, PARTS> squares = load_slm<PARTS>(local::SQUARES + block * PARTS);
            simd<float, 1>     inverse = rsqrt(simd<float, 1>(reduce<float>(squares, std::plus<>{}) * (1.0f / N_EMBD) + hc.eps));
            block_store<float, ROWS>(hc.low_sums + (block * STREAMS + stream) * LOW_STRIDE + i_tile * ROWS, sum * (hc.scale * (float) inverse[0]));
            if (i_tile == 0) {
                block_store<float, 1>(hc.inverse_rms + block * STREAMS + stream, inverse);
            }
        }
    });
}

template <int T> static sycl::event launch_up(sycl::queue & q, const hyper_connection & hc) {
    static_assert(MAX_TOKENS <= UP_TEAM);
    return launch<256>(q, sycl::nd_range<1>(UP_GROUPS * UP_TEAM, UP_TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        // behind the packed inputs of `up`: the summands of the mix, [token][part][stream][ROWS] floats
        constexpr int SUMMANDS = MAX_TOKENS * sizeof(packed_block) / sizeof(float);
        slm_init<(SUMMANDS + MAX_TOKENS * UP_TEAM * ROWS) * sizeof(float)>();
        const int  group = it.get_group(0), member = it.get_local_id(0), stream = member / UP_PARTS, part = member % UP_PARTS;
        const int  channel  = (group * UP_PARTS + part) * ROWS;
        const auto summands = [&](int token, int stream) SYCL_ESIMD_FUNCTION { return SUMMANDS + ((token * UP_PARTS + part) * STREAMS + stream) * ROWS; };

        tile_q8_0 w;
        w.read(hc.up + (size_t) ((stream * N_EMBD + channel) / ROWS) * TILE_BYTES, 1, 0);
        simd<float, ROWS>        gamma   = block_load<float, ROWS>(hc.gamma + stream * N_EMBD + channel);
        simd<float, T * STREAMS> inverse = load<float, T * STREAMS>(hc.inverse_rms);
        simd<float, T * ROWS>    x;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            x.template select<ROWS, 1>(t * ROWS) = block_load<float, ROWS>(hc.x + (size_t) (t * STREAMS + stream) * N_EMBD + channel);
        }

        if (member < T) {
            simd<float, LOW_STRIDE> low = 0.0f;
#pragma unroll
            for (int s = 0; s < STREAMS; ++s) {
                low += load<float, LOW_STRIDE>(hc.low_sums + (member * STREAMS + s) * LOW_STRIDE);
            }
            if (group == 0 && hc.low != nullptr) {
                float * to = hc.low + member * hc.low_stride;
#pragma unroll
                for (int i = 0; i < N_LOW; i += 64) {
                    block_store<float, 64>(to + i, low.template select<64, 1>(i));
                }
                if (hc.has_rest) {
                    block_store<float, N_REST>(to + N_LOW, low.template select<N_REST, 1>(N_LOW));
                }
            }
            simd<float, N_LOW> v = low.template select<N_LOW, 1>(0);
            pack_slm(v * sigmoid<N_LOW>(v), member);
        }
        barrier();
        fetch(hc.next, hc.next_bytes, it.get_global_id(0), UP_GROUPS * UP_TEAM);

        block_input<T>        in;
        simd<float, T * ROWS> gate = 0.0f;
        in.read_slm(1, 0);
        w.template add<T>(in, gate);
        x *= sigmoid<T * ROWS>(gate);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            store_slm<ROWS>(summands(t, stream), simd<float, ROWS>(x.template select<ROWS, 1>(t * ROWS) * gamma * (float) inverse[t * STREAMS + stream]));
        }
        barrier();
        for (int t = stream; t < T; t += STREAMS) {
            simd<float, ROWS> sum = sum_rows<STREAMS, ROWS>(load_slm<STREAMS * ROWS>(summands(t, 0)));
            block_store<float, ROWS>(hc.mixed + t * hc.mixed_stride + channel, sum * hc.scale);
        }
    });
}

}  // namespace ggml_sycl_hyper_connection

#endif  // GGML_SYCL_HYPER_CONNECTION_KERNELS_HPP
