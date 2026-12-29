#ifndef GGML_SYCL_MOE_TILES_KERNELS_HPP
#define GGML_SYCL_MOE_TILES_KERNELS_HPP

// The kernels of a MoE block with its expert weights in tiles (tiles.hpp):
//
//   start  the activations as integers, and which experts a small batch uses
//   glu    silu(gate . x) * (up . x) for each pair of a token and an expert slot, packed again
//   down   down . hidden for each pair, or summed over the experts of a token
//
// The memory of the GPU is the limit, so an expert is read once for up to 8 pairs that use it, a chunk.
//
// A small batch can have a shared expert: all tokens use it, and its result is scaled by sigmoid(scale . x) of the token. It is one more expert in the launches of the other ones.

#include "tiles.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>

#ifdef small
#undef small
#endif

namespace ggml_sycl_tiles {

static constexpr int     MAX_CHUNK         = 8;   // pairs
static constexpr int     MAX_TOKENS        = 8;   // of a small batch
static constexpr int     MAX_PAIRS         = 64;  // of a small batch
static constexpr int     MAX_ROUTED        = 256; // experts that the router of a small batch can choose from
static constexpr int     MAX_USED          = 8;   // experts of a token that it chooses
static constexpr int     MAX_SHARED_BLOCKS = 32;  // of the inputs of a shared expert
static constexpr int     MAX_SHARED_HIDDEN = 4;   // blocks of its hidden activations
static constexpr uint8_t NO_PAIR           = 0xff;

// weights [n_blocks * QK_K, n_tiles * ROWS, experts]
struct expert_tiles {
    const uint8_t * data         = nullptr;
    size_t          expert_bytes = 0;
    size_t          tile_bytes   = 0;
    int             n_tiles      = 0;
    int             n_blocks     = 0;

    const uint8_t * tile(uint32_t expert, int i) const { return data + expert * expert_bytes + i * tile_bytes; }
};

// the experts of each token, -1 is a skipped slot. A pair is token * n_used + slot.
struct expert_ids {
    const int32_t * data;
    size_t          stride;  // from token to token
    int             n_used;
    int             n_tokens;

    int n_pairs() const { return n_used * n_tokens; }
};

// rows [n, n_rows, n_tokens] of floats
struct token_rows {
    uint8_t * data;
    size_t    row_stride;
    size_t    token_stride;
    int       n_rows;

    float * row(int token, int i) const { return reinterpret_cast<float *>(data + token * token_stride + i * row_stride); }
};

// index / n for an index up to MAX_PAIRS: the integer division of the GPU is slow
struct pair_divisor {
    uint32_t factor;

    pair_divisor(int n) : factor(65536 / n + 1) {}

    template <int N> ESIMD_INLINE simd<uint32_t, N> operator()(simd<uint32_t, N> index) const { return (index * factor) >> 16; }
};

// The chunks of a small batch. Entry i is empty, or it is a chunk that starts with pair i.
struct chunk_table {
    uint8_t pair[MAX_PAIRS][MAX_CHUNK];            // NO_PAIR behind the last one
    int32_t expert[MAX_PAIRS];                     // of pair i
    float   weight[MAX_PAIRS];                     // of pair i
    float   scale[MAX_SHARED_BLOCKS][MAX_TOKENS];  // of the shared expert: scale . x for each block of x
};

struct shared_expert {
    using tile_t = tile_of<block_q8_0>::type;

    expert_tiles        gate;
    expert_tiles        up;
    expert_tiles        down;
    const chunk_table * table    = nullptr;
    packed_halves *     hidden   = nullptr;
    int                 n_tokens = 0;  // 0 if there is no shared expert

    ESIMD_INLINE simd<float, MAX_TOKENS> scales() const {
        simd<float, MAX_TOKENS> sum = 0.0f;
        for (int b = 0; b < gate.n_blocks; ++b) {
            sum += block_load<float, MAX_TOKENS>(table->scale[b]);
        }
        simd<float, MAX_TOKENS> p = exp2(simd<float, MAX_TOKENS>(sum * -LOG2_E));
        return 1.0f / (1.0f + p);
    }
};

// a chunk in registers
struct chunk {
    simd<uint32_t, MAX_CHUNK> pair;
    simd<uint32_t, MAX_CHUNK> token;
    simd<float, MAX_CHUNK>    weight;
    uint32_t                  expert;
    int                       n_pairs;
};

struct small_batch {
    const chunk_table * table;
    int                 n_chunks;  // one for each pair, most are empty
    pair_divisor        token_of;

    small_batch(const chunk_table * table, const expert_ids & ids) : table(table), n_chunks(ids.n_pairs()), token_of(ids.n_used) {}

    ESIMD_INLINE chunk read(int i) const {
        simd<uint32_t, 2>        pair   = block_load<uint32_t, 2>(reinterpret_cast<const uint32_t *>(table->pair[i]));
        simd<int32_t, 1>         expert = block_load<int32_t, 1>(table->expert + i);
        simd<float, MAX_PAIRS>   weight = block_load<float, MAX_PAIRS>(table->weight);
        simd<uint8_t, MAX_CHUNK> index  = pair.template bit_cast_view<uint8_t>();
        chunk                    c;
        c.pair    = convert<uint32_t>(index);
        c.token   = token_of(c.pair);
        c.weight  = weight.iselect(simd<uint16_t, MAX_CHUNK>(convert<uint16_t>(index) & (MAX_PAIRS - 1)));
        c.expert  = (int32_t) expert[0];
        c.n_pairs = cbit(pack_mask(index != NO_PAIR));
        return c;
    }
};

// The chunks of a large batch from ggml_sycl_build_mmid_schedule(): {expert, first pair, last pair + 1} of each chunk, and {slot, token} of the pairs in the order of the experts. There must be room for MAX_CHUNK more pairs.
struct large_batch {
    const int32_t * chunks;
    const int32_t * pairs;
    int             n_chunks;
    int             n_used;

    ESIMD_INLINE chunk read(int i) const {
        simd<int32_t, 3>             c3 = block_load<int32_t, 3>(chunks + 3 * i);
        simd<int32_t, 2 * MAX_CHUNK> at = block_load<int32_t, 2 * MAX_CHUNK>(pairs + 2 * (int32_t) c3[1]);
        chunk                        c;
        c.token   = at.template select<MAX_CHUNK, 2>(1);
        c.pair    = c.token * (uint32_t) n_used + at.template select<MAX_CHUNK, 2>(0);
        c.weight  = 1.0f;
        c.expert  = (int32_t) c3[0];
        c.n_pairs = (int32_t) c3[2] - (int32_t) c3[1];
        return c;
    }
};

// a thread for each block of the activations
template <typename packed_t> static sycl::event launch_pack(sycl::queue & q, const token_rows & x, int n_tokens, int n_blocks, packed_t * packed) {
    return launch<128>(q, sycl::range<3>(n_tokens, x.n_rows, n_blocks), [=](sycl::nd_item<3> it) SYCL_ESIMD_FUNCTION {
        const int token = it.get_group(0), row = it.get_group(1), block = it.get_group(2);
        pack(load_block(x.row(token, row) + block * QK_K), packed + (token * x.n_rows + row) * n_blocks + block);
    });
}

// Each token uses the experts with the largest logits. A softmax over the logits of these experts gives their weights.
struct expert_router {
    const float * logits    = nullptr;  // [n_experts, n_tokens], null if other kernels have chosen the experts
    size_t        stride    = 0;        // floats from token to token
    int           n_experts = 0;        // a multiple of 64
};

// The n largest values and where they are, in descending order. The first one of equal values comes first.
template <int N> static ESIMD_INLINE void find_largest(simd<float, N> v, int n, simd<uint32_t, MAX_USED> & at, simd<float, MAX_USED> & value) {
    constexpr int         ROW = 16;
    simd<float, N / ROW> peak = max_neighbours<N / ROW, ROW>(v);  // of each row of values
    for (int k = 0; k < n; ++k) {
        const float      top    = max_neighbours<1, N / ROW>(peak)[0];
        const uint32_t   row    = fbl(pack_mask(simd_mask<N / ROW>(peak == top)));
        simd<float, ROW> values = v.template select<ROW, 1>(row * ROW);
        const uint32_t   column = fbl(pack_mask(simd_mask<ROW>(values == top)));
        at[k]                   = row * ROW + column;
        value[k]                = top;
        values[column]          = -INFINITY;
        peak[row]               = max_neighbours<1, ROW>(values)[0];
        v.template select<ROW, 1>(row * ROW) = values;
    }
}

// the experts of a token and their weights, into the local memory
static ESIMD_INLINE void route(const expert_router & router, int token, int n_used, uint32_t experts_at, uint32_t weights_at) {
    simd<float, MAX_ROUTED> logits = -INFINITY;
    repeat<MAX_ROUTED / 64>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int FIRST = value * 64;
        if (FIRST < router.n_experts) {
            simd<float, 64> part = block_load<float, 64>(router.logits + token * router.stride + FIRST);
            logits.template select<64, 1>(FIRST) = max<float>(part, simd<float, 64>(-FLT_MAX));  // replaces NaN, too
        }
    });
    simd<uint32_t, MAX_USED> expert = 0u;
    simd<float, MAX_USED>    logit  = -INFINITY;
    find_largest(logits, n_used, expert, logit);
    simd<float, MAX_USED> p = exp2(simd<float, MAX_USED>((logit - (float) logit[0]) * LOG2_E));
    p /= reduce<float>(p, std::plus<>{});
    slm_block_store<uint32_t, MAX_USED>(experts_at, expert);
    slm_block_store<float, MAX_USED>(weights_at, p);
}

// The chunk that starts with pair i: the pairs from i on with the same expert. All NO_PAIR if i has no expert or is in the middle of a chunk.
static ESIMD_INLINE simd<uint8_t, MAX_CHUNK> chunk_from(simd<int32_t, MAX_PAIRS> & expert, int i) {
    simd<uint8_t, MAX_CHUNK> pairs = NO_PAIR;
    const int32_t            mine  = expert[i];
    if (mine < 0) {
        return pairs;
    }
    uint32_t       low         = pack_mask(simd_mask<32>(expert.template select<32, 1>(0) == mine));
    uint32_t       high        = pack_mask(simd_mask<32>(expert.template select<32, 1>(32) == mine));
    const uint32_t before_low  = i < 32 ? (1u << i) - 1 : ~0u;
    const uint32_t before_high = i < 32 ? 0u : (1u << (i - 32)) - 1;
    if ((cbit(low & before_low) + cbit(high & before_high)) % MAX_CHUNK != 0) {
        return pairs;
    }
    int n = 0;
    for (low &= ~before_low; low != 0 && n < MAX_CHUNK; low &= low - 1) {
        pairs[n++] = (uint8_t) fbl(low);
    }
    for (high &= ~before_high; high != 0 && n < MAX_CHUNK; high &= high - 1) {
        pairs[n++] = (uint8_t) (32 + fbl(high));
    }
    return pairs;
}

// The first launch of a small batch. One team writes the table, the other teams pack the activations of a token.
// The experts come from the router, or from ids and weights if it has no logits. scale is null if there is no shared expert.
static sycl::event launch_start(sycl::queue & q, const token_rows & x, int n_blocks, packed_block * packed, const expert_router & router, const expert_ids & ids, const float * weights, const float * scale, chunk_table * table) {
    constexpr int      TEAM    = 32;                        // threads that search the chunks
    constexpr int      PART    = MAX_PAIRS / TEAM;          // pairs of such a thread
    constexpr uint32_t ROW     = MAX_USED * sizeof(float);  // of the local memory: a token
    constexpr uint32_t WEIGHTS = MAX_TOKENS * ROW;          // the weights are behind the experts
    const pair_divisor token_of(ids.n_used);
    const size_t       team = std::max(TEAM, n_blocks);
    return launch<128>(q, sycl::nd_range<2>({ (size_t) 1 + ids.n_tokens, team }, { 1, team }), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        slm_init<2 * WEIGHTS>();
        const int member = it.get_local_id(1);
        if (it.get_group(0) > 0) {
            const int token = (int) it.get_group(0) - 1;
            if (member < n_blocks) {
                simd<float, QK_K> v = load_block(x.row(token, 0) + member * QK_K);
                if (scale != nullptr) {
                    simd<float, QK_K> products = v * load_block(scale + member * QK_K);
                    block_store<float, 1>(&table->scale[member][token], simd<float, 1>(reduce<float>(products, std::plus<>{})));
                }
                pack(v, packed + token * n_blocks + member);
            }
            return;
        }

        const bool has_router = router.logits != nullptr;
        if (has_router) {
            if (member < ids.n_tokens) {
                route(router, member, ids.n_used, member * ROW, WEIGHTS + member * ROW);
            }
            barrier();
        }
        if (member >= TEAM) {
            return;
        }
        simd<int32_t, MAX_PAIRS> expert;
        simd<float, MAX_PAIRS>   weight;
        repeat<2>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int        FIRST = value * 32;
            simd<uint32_t, 32>   pair(FIRST, 1), token = token_of(pair), slot = pair - token * (uint32_t) ids.n_used;
            const simd_mask<32>  used = pair < (uint32_t) ids.n_pairs();
            simd<int32_t, 32>    e    = -1;
            simd<float, 32>      w    = 0.0f;
            if (has_router) {
                simd<uint32_t, 32> at = token * ROW + slot * 4u;
                e = slm_gather<int32_t, 32>(at, used, e);
                w = slm_gather<float, 32>(simd<uint32_t, 32>(at + WEIGHTS), used, w);
            } else {
                e = gather<int32_t, 32>(ids.data, simd<uint32_t, 32>(token * (uint32_t) ids.stride + slot * 4u), used, e);
                w = gather<float, 32>(weights, simd<uint32_t, 32>(pair * 4u), used, w);
            }
            expert.template select<32, 1>(FIRST) = e;
            weight.template select<32, 1>(FIRST) = w;
        });
        if (member == 0) {
            block_store<int32_t, MAX_PAIRS>(table->expert, expert);
            block_store<float, MAX_PAIRS>(table->weight, weight);
        }
        simd<uint8_t, PART * MAX_CHUNK> chunks;
        repeat<PART>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int K = value;
            chunks.template select<MAX_CHUNK, 1>(K * MAX_CHUNK) = chunk_from(expert, member * PART + K);
        });
        block_store<uint32_t, PART * MAX_CHUNK / 4>(reinterpret_cast<uint32_t *>(table->pair[member * PART]), chunks.template bit_cast_view<uint32_t>());
    });
}

template <int N> static ESIMD_INLINE simd<float, N> swiglu(simd<float, N> gate, simd<float, N> up) {
    simd<float, N> p = exp2(simd<float, N>(gate * -LOG2_E));
    return gate / (1.0f + p) * up;
}

// 16 rows of silu(gate . x) * (up . x) for T tokens. The next block is on its way while one is computed.
template <typename tile_t, int T>
static ESIMD_INLINE void glu_rows(const uint8_t * gate, const uint8_t * up, const packed_block * x, simd<uint32_t, MAX_CHUNK> token, int n_blocks,
                                  simd<float, MAX_CHUNK * ROWS> & y) {
    simd<float, T * ROWS> g = 0.0f, u = 0.0f;
    tile_t                tile_g, tile_u;
    tile_g.read(gate, n_blocks, 0);
    for (int b = 0; b < n_blocks; ++b) {
        block_input<T> in;
        tile_u.read(up, n_blocks, b);
        in.read(x, token.template select<T, 1>(0), n_blocks, b);
        tile_g.template add<T>(in, g);
        if (b + 1 < n_blocks) {
            tile_g.read(gate, n_blocks, b + 1);
        }
        tile_u.template add<T>(in, u);
    }
    y.template select<T * ROWS, 1>(0) = swiglu<T * ROWS>(g, u);
}

// The same rows of the shared expert, from a team of 2 threads that share the inputs: its weights are larger than the ones of the other experts, and no thread should run longer than the others.
static ESIMD_INLINE void shared_glu_rows(const shared_expert & shared, const packed_block * x, int i, int member) {
    const int       n_blocks = shared.gate.n_blocks, n_tokens = shared.n_tokens;
    const uint8_t * gate = shared.gate.tile(0, i);
    const uint8_t * up   = shared.up.tile(0, i);
    with_constant<MAX_TOKENS>(n_tokens, [&](auto lanes) SYCL_ESIMD_FUNCTION {
        constexpr int T = lanes;
        simd<uint32_t, T>     token(0, 1);
        simd<float, T * ROWS> g = 0.0f, u = 0.0f;
        for (int b = member * n_blocks / 2; b < (member + 1) * n_blocks / 2; ++b) {
            shared_expert::tile_t w;
            block_input<T>        in;
            w.read(gate, n_blocks, b);
            in.read(x, token, n_blocks, b);
            w.template add<T>(in, g);
            w.read(up, n_blocks, b);
            w.template add<T>(in, u);
        }
        constexpr int BYTES = ROWS * sizeof(float);
        if (member == 1) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                slm_block_store<float, ROWS>(t * BYTES, g.template select<ROWS, 1>(t * ROWS));
                slm_block_store<float, ROWS>((T + t) * BYTES, u.template select<ROWS, 1>(t * ROWS));
            }
        }
        barrier();
        if (member == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t) {
                g.template select<ROWS, 1>(t * ROWS) += slm_block_load<float, ROWS>(t * BYTES);
                u.template select<ROWS, 1>(t * ROWS) += slm_block_load<float, ROWS>((T + t) * BYTES);
            }
            simd<float, T * ROWS>   y     = swiglu<T * ROWS>(g, u);
            simd<float, MAX_TOKENS> scale = shared.scales();
            for (int t = 0; t < n_tokens; ++t) {
                pack_half(y.template select<ROWS, 1>(t * ROWS), i % HALVES, scale[t], shared.hidden + t * shared.down.n_blocks + i / HALVES);
            }
        }
    });
}

// a thread for each tile of each chunk, behind the threads of the shared expert
template <typename tile_t, typename batch_t>
static sycl::event launch_glu(sycl::queue & q, const expert_tiles & gate, const expert_tiles & up, const packed_block * x, const batch_t & batch, packed_halves * hidden, const shared_expert & shared = {}) {
    const int    n_blocks = gate.n_blocks, hidden_blocks = gate.n_tiles / HALVES;
    const size_t team = shared.n_tokens > 0 ? 2 : 1;
    const int    n_shared = team == 2 ? 2 * shared.gate.n_tiles / gate.n_tiles : 0;  // rows of the range
    return launch<256>(q, sycl::nd_range<2>({ (size_t) n_shared + batch.n_chunks, (size_t) gate.n_tiles }, { 1, team }), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        slm_init<2 * MAX_TOKENS * ROWS * sizeof(float)>();
        const int row = it.get_global_id(0), i = it.get_global_id(1);
        if (row < n_shared) {
            shared_glu_rows(shared, x, row * (gate.n_tiles / 2) + i / 2, i % 2);
            return;
        }
        chunk c = batch.read(row - n_shared);
        if (c.n_pairs == 0) {
            return;
        }
        simd<float, MAX_CHUNK * ROWS> y;
        with_constant<MAX_CHUNK>(c.n_pairs, [&](auto lanes) SYCL_ESIMD_FUNCTION { glu_rows<tile_t, lanes>(gate.tile(c.expert, i), up.tile(c.expert, i), x, c.token, n_blocks, y); });
        for (int m = 0; m < c.n_pairs; ++m) {
            packed_halves * to = hidden + (uint32_t) c.pair[m] * hidden_blocks + i / HALVES;
            pack_half(y.template select<ROWS, 1>(m * ROWS), i % HALVES, c.weight[m], to);
        }
    });
}

// the dot products of 16 rows with one block of n rows of activations, two at a time to spare registers
template <typename tile_t>
static ESIMD_INLINE void add_rows(tile_t & w, const packed_halves * x, simd<uint32_t, MAX_CHUNK> row, int n, int n_blocks, int block,
                                  simd<float, MAX_CHUNK * ROWS> & acc) {
    int m = 0;
    for (; m + 2 <= n; m += 2) {
        halves_input<2>       in;
        simd<float, 2 * ROWS> sum = acc.template select<2 * ROWS, 1>(m * ROWS);
        in.read(x, row.template select<2, 1>(m), n_blocks, block);
        w.template add<2>(in, sum);
        acc.template select<2 * ROWS, 1>(m * ROWS) = sum;
    }
    if (m < n) {
        halves_input<1>   in;
        simd<float, ROWS> sum = acc.template select<ROWS, 1>(m * ROWS);
        in.read(x, row.template select<1, 1>(m), n_blocks, block);
        w.template add<1>(in, sum);
        acc.template select<ROWS, 1>(m * ROWS) = sum;
    }
}

// use(tile, item, block) for all blocks of the tiles of n items one after the other, with the next block on its way: read(tile, item, block)
template <typename tile_t, typename R, typename U> static ESIMD_INLINE void stream(int n, int n_blocks, const R & read, const U & use) {
    struct position {
        int item = 0, block = 0;

        ESIMD_INLINE void advance(int n_blocks) {
            if (++block == n_blocks) {
                block = 0;
                ++item;
            }
        }
    };

    tile_t   a, b;
    position coming, now;
    const auto read_next = [&](tile_t & w) SYCL_ESIMD_FUNCTION {
        if (coming.item < n) {
            read(w, coming.item, coming.block);
            coming.advance(n_blocks);
        }
    };
    const auto use_next = [&](tile_t & w) SYCL_ESIMD_FUNCTION {
        if (now.item < n) {
            use(w, now.item, now.block);
            now.advance(n_blocks);
        }
    };
    read_next(a);
    while (now.item < n) {
        read_next(b);
        use_next(a);
        read_next(a);
        use_next(b);
    }
}

// a thread for each tile of each chunk
template <typename tile_t, typename batch_t>
static sycl::event launch_down(sycl::queue & q, const expert_tiles & down, const packed_halves * x, int x_rows, const batch_t & batch, int n_used, const token_rows & out) {
    const int n_blocks = down.n_blocks;
    return launch<256>(q, sycl::range<2>(batch.n_chunks, down.n_tiles), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        const int i = it.get_group(1);
        chunk     c = batch.read(it.get_group(0));
        if (c.n_pairs == 0) {
            return;
        }
        const uint8_t *               tile = down.tile(c.expert, i);
        simd<uint32_t, MAX_CHUNK>     slot = c.pair - c.token * (uint32_t) n_used;
        simd<uint32_t, MAX_CHUNK>     row  = c.token * (uint32_t) x_rows + (x_rows == n_used ? slot : slot % (uint32_t) x_rows);
        simd<float, MAX_CHUNK * ROWS> acc  = 0.0f;
        stream<tile_t>(1, n_blocks,
                       [&](tile_t & w, int, int b) SYCL_ESIMD_FUNCTION { w.read(tile, n_blocks, b); },
                       [&](tile_t & w, int, int b) SYCL_ESIMD_FUNCTION { add_rows(w, x, row, c.n_pairs, n_blocks, b, acc); });
        for (int m = 0; m < c.n_pairs; ++m) {
            block_store<float, ROWS>(out.row((uint32_t) c.token[m], (uint32_t) slot[m]) + i * ROWS, acc.template select<ROWS, 1>(m * ROWS));
        }
    });
}

// A team of 8 threads computes one tile of the output of all tokens. Each thread takes every 8th chunk, then it adds up the experts of one token in the order of their slots. The first threads also take a block of the shared expert.
template <typename tile_t>
static sycl::event launch_down_sum(sycl::queue & q, const expert_tiles & down, const packed_halves * x, const chunk_table * table, const expert_ids & ids, float * out, const shared_expert & shared = {}) {
    constexpr int TEAM     = MAX_TOKENS;
    constexpr int SLOT     = ROWS * sizeof(float);  // of the local memory: a result for each pair
    constexpr int GROUP    = 4;                     // slots in one load
    constexpr int SHARED   = MAX_PAIRS + GROUP;     // the first slot of the shared expert: a result for each block and token
    const int     n_tiles  = down.n_tiles, n_blocks = down.n_blocks, n_used = ids.n_used, n_tokens = ids.n_tokens, n_pairs = ids.n_pairs();
    const int     n_shared = shared.n_tokens > 0 ? shared.down.n_blocks : 0;
    return launch<256>(q, sycl::nd_range<1>(n_tiles * TEAM, TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<(SHARED + MAX_SHARED_HIDDEN * MAX_TOKENS) * SLOT>();
        const int i = it.get_group(0), member = it.get_local_id(0);
        if (member < n_shared) {
            shared_expert::tile_t          w;
            simd<uint32_t, MAX_CHUNK>      token(0, 1);
            simd<float, MAX_TOKENS * ROWS> acc = 0.0f;
            w.read(shared.down.tile(0, i), n_shared, member);
            add_rows(w, shared.hidden, token, n_tokens, n_shared, member, acc);
            for (int t = 0; t < n_tokens; ++t) {
                slm_block_store<float, ROWS>((SHARED + member * MAX_TOKENS + t) * SLOT, acc.template select<ROWS, 1>(t * ROWS));
            }
        }

        simd<uint8_t, MAX_PAIRS * MAX_CHUNK> pairs  = load<uint8_t, MAX_PAIRS * MAX_CHUNK>(table->pair);
        simd<int32_t, MAX_PAIRS>             expert = block_load<int32_t, MAX_PAIRS>(table->expert);
        simd<uint8_t, MAX_PAIRS>             first  = pairs.template select<MAX_PAIRS, MAX_CHUNK>(0);
        simd_mask<MAX_PAIRS>                 used   = first != NO_PAIR;
        used &= simd<int, MAX_PAIRS>(0, 1) < n_pairs;
        simd<uint32_t, MAX_PAIRS / TEAM> mine;
        int                              n_mine = 0, n_chunks = n_shared;
        repeat<2>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int H = value;
            for (uint32_t left = pack_mask(simd_mask<32>(used.template select<32, 1>(H * 32))); left != 0; left &= left - 1) {
                if (n_chunks++ % TEAM == member) {
                    mine[n_mine++] = H * 32 + fbl(left);
                }
            }
        });

        simd<uint32_t, MAX_CHUNK>     pair;
        simd<float, MAX_CHUNK * ROWS> acc;
        int                           n = 0;
        stream<tile_t>(n_mine, n_blocks,
                       [&](tile_t & w, int k, int b) SYCL_ESIMD_FUNCTION { w.read(down.tile((int32_t) expert[(uint32_t) mine[k]], i), n_blocks, b); },
                       [&](tile_t & w, int k, int b) SYCL_ESIMD_FUNCTION {
                           if (b == 0) {
                               simd<uint8_t, MAX_CHUNK> index = pairs.template select<MAX_CHUNK, 1>((uint32_t) mine[k] * MAX_CHUNK);
                               pair                           = convert<uint32_t>(index);
                               n                              = cbit(pack_mask(index != NO_PAIR));
                               acc                            = 0.0f;
                           }
                           add_rows(w, x, pair, n, n_blocks, b, acc);
                           for (int m = 0; b == n_blocks - 1 && m < n; ++m) {
                               slm_block_store<float, ROWS>((uint32_t) pair[m] * SLOT, acc.template select<ROWS, 1>(m * ROWS));
                           }
                       });

        const int slot0 = member * n_used;
        if (member < n_tokens) {
            for (int p = slot0; p < slot0 + n_used; ++p) {
                if (expert[p] < 0) {
                    slm_block_store<float, ROWS>(p * SLOT, simd<float, ROWS>(0.0f));
                }
            }
        }
        barrier();
        if (member < n_tokens) {
            simd<float, ROWS> sum = 0.0f;
            for (int slot = 0; slot < n_used; slot += GROUP) {
                simd<float, GROUP * ROWS> part = slm_block_load<float, GROUP * ROWS>((slot0 + slot) * SLOT);
                repeat<GROUP>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int K = value;
                    if (slot + K < n_used) {
                        sum += part.template select<ROWS, 1>(K * ROWS);
                    }
                });
            }
            for (int b = 0; b < n_shared; ++b) {
                sum += slm_block_load<float, ROWS>((SHARED + b * MAX_TOKENS + member) * SLOT);
            }
            block_store<float, ROWS>(out + ((size_t) member * n_tiles + i) * ROWS, sum);
        }
    });
}

// A weight without experts: out[token][row]. A thread for each tile and each 8 tokens. With has_rest there is a tile of REST rows behind the others.
template <typename tile_t> static sycl::event launch_mul_mat(sycl::queue & q, const expert_tiles & w, bool has_rest, const packed_block * x, int n_tokens, const token_rows & out) {
    const int n_blocks = w.n_blocks;
    return launch<256>(q, sycl::range<2>((n_tokens + MAX_CHUNK - 1) / MAX_CHUNK, w.n_tiles + has_rest), [=](sycl::nd_item<2> it) SYCL_ESIMD_FUNCTION {
        const int  first = it.get_group(0) * MAX_CHUNK, i = it.get_group(1);
        const bool is_rest = i == w.n_tiles;
        with_constant<MAX_CHUNK>(n_tokens - first < MAX_CHUNK ? n_tokens - first : MAX_CHUNK, [&](auto lanes) SYCL_ESIMD_FUNCTION {
            constexpr int T = lanes;
            simd<uint32_t, T>     token(first, 1);
            simd<float, T * ROWS> y = 0.0f;
            for (int b = 0; b < n_blocks; ++b) {
                tile_t         tile;
                block_input<T> in;
                if constexpr (std::is_same_v<tile_t, tile_q8_0>) {
                    if (is_rest) {
                        tile.read_rest(w.tile(0, i), b);
                    } else {
                        tile.read(w.tile(0, i), n_blocks, b);
                    }
                } else {
                    tile.read(w.tile(0, i), n_blocks, b);
                }
                in.read(x, token, n_blocks, b);
                tile.template add<T>(in, y);
            }
            for (int t = 0; t < T; ++t) {
                float * to = out.row(first + t, 0) + i * ROWS;
                if (is_rest) {
                    block_store<float, REST>(to, y.template select<REST, 1>(t * ROWS));
                } else {
                    block_store<float, ROWS>(to, y.template select<ROWS, 1>(t * ROWS));
                }
            }
        });
    });
}

}  // namespace ggml_sycl_tiles

#endif  // GGML_SYCL_MOE_TILES_KERNELS_HPP
