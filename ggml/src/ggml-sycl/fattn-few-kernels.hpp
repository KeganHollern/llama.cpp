#ifndef GGML_SYCL_FATTN_FEW_KERNELS_HPP
#define GGML_SYCL_FATTN_FEW_KERNELS_HPP

// Softmax attention of a few tokens over the live cells of a KV cache.
//
// A work group has one token, HEADS of its heads that share a head of K and V, and a part of the entries. So it reads a row of K and V once for all these heads.
//  - Scores: a thread compares BATCH cells at once with the queries on the systolic array, then the team exchanges its maxima.
//  - Values: the two threads of a pair read the same cells, each adds up one half of the dimensions.
//  - The team adds up its sums. Each part has a maximum of its own, so a second launch joins the parts.
// Entries without a live cell are left out, so the unused part of a cache costs little.

#include "tiles.hpp"

namespace ggml_sycl_fattn_few {

using namespace ggml_sycl_xe2;
namespace xmx = ggml_sycl_xmx::esimd;

static constexpr int TEAM  = 32;
static constexpr int PAIRS = TEAM / 2;
static constexpr int LANES = 16;         // of a dpas
static constexpr int WORDS = 8;          // of a segment: the bytes of a row that one dpas takes
static constexpr int BATCH = 8;          // entries that a thread compares at once
static constexpr int TILE  = 2 * BATCH;  // entries of a pair in one step
static constexpr int STEPS = 5;

static constexpr int ENTRIES_OF_PART = STEPS * PAIRS * TILE;  // at most
static constexpr int MAX_PARTS       = 32;

struct attention {
    int n_tokens;
    int n_heads;
    int n_kv_heads;
    int n_entries;  // a multiple of TILE
    int n_parts;

    const float * q;  // [dim, n_heads, n_tokens]
    size_t        q_head;  // floats from head to head
    size_t        q_token;
    float         scale;

    const uint8_t * k;  // [dim, n_kv_heads, cells], less than 4 GiB
    uint32_t        k_head;  // bytes from head to head
    uint32_t        k_cell;
    const uint8_t * v;
    uint32_t        v_head;
    uint32_t        v_cell;

    const int32_t *    cells;  // [n_entries, lists]: the cell of an entry, negative for none. nullptr: entry i is cell i
    int                tokens_of_list;
    size_t             q_list;  // floats from the first token of a list to the one of the next
    const sycl::half * mask;    // [n_entries, n_tokens]: is added to the scores, -inf for a dead entry

    float * out;    // [dim, n_heads, n_tokens]
    float * parts;  // [part_size(dim), n_parts, 4, n_heads, n_tokens] for launch_join, or nullptr

    // what launch_join does with the output
    int           hadamard;  // size of the transform, 0 for none
    const float * gate;      // [dim, n_heads, n_tokens], the output is multiplied with the sigmoid of it
    size_t        gate_head;
    size_t        gate_token;
};

// the output of a part is stored in slices, a quarter of the dimensions of one head, with the maximum and the sum of the weights in front
static constexpr int part_size(int dim) {
    return LANES + dim / 4;
}

// A row of a cell is a sequence of segments. A segment of Q8_0 is a block with its scale in front.
template <int D> struct q8_0_row {
    static constexpr int DIM      = D;
    static constexpr int DIMS     = 32;  // of a segment
    static constexpr int SEGMENTS = DIM / DIMS;
    static constexpr int STRIDE   = 34;  // bytes from segment to segment
    static constexpr int FIRST    = 2;   // the first byte of a segment behind its scale
    static constexpr int ALIGN    = 4;
};

template <int D> struct f16_row {
    static constexpr int DIM      = D;
    static constexpr int DIMS     = 16;
    static constexpr int SEGMENTS = DIM / DIMS;
    static constexpr int STRIDE   = 32;
    static constexpr int FIRST    = 0;
    static constexpr int ALIGN    = 8;
};

template <typename row_t> static constexpr bool HAS_SCALES = row_t::FIRST > 0;

// SEGMENTS segments of COUNT cells, each cell starts in a register of its own
template <typename row_t, int SEGMENTS, int COUNT> struct cell_rows {
    static constexpr int ROW  = SEGMENTS * row_t::STRIDE / 4;  // words
    static constexpr int SLOT = (ROW + LANES - 1) / LANES * LANES;

    simd<uint32_t, COUNT * SLOT> data;

    ESIMD_INLINE void read(const uint8_t * from, uint32_t stride, simd<int32_t, COUNT> cell) {
        simd<uint32_t, COUNT> at = simd<uint32_t, COUNT>(cell) * stride;
        repeat<COUNT>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int C = value;
            load_words<ROW>(data, C * SLOT, from + (uint32_t) at[C], properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<row_t::ALIGN> });
        });
    }

    // N values of cell C, from value FROM of segment S on
    template <typename T, int N, int C, int S, int FROM = 0> ESIMD_INLINE simd<T, N> values() {
        return data.template bit_cast_view<T>().template select<N, 1>((C * SLOT * 4 + S * row_t::STRIDE + row_t::FIRST) / sizeof(T) + FROM);
    }

    template <int S> ESIMD_INLINE simd<sycl::half, COUNT> scales() {
        simd<sycl::half, COUNT> s;
        repeat<COUNT>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int C = value;
            s.template select<1, 1>(C) = data.template bit_cast_view<sycl::half>().template select<1, 1>((C * SLOT * 4 + S * row_t::STRIDE) / 2);
        });
        return s;
    }
};

// The rows of the steps in a set of bits. FLYING of them are on their way at once.
template <typename rows_t, int FLYING> struct row_stream {
    const uint8_t * from;
    uint32_t        stride;  // bytes from cell to cell
    uint32_t        steps;   // without the ones that are on their way
    rows_t          rows[FLYING];
    int             step[FLYING];

    ESIMD_INLINE row_stream(const uint8_t * from, uint32_t stride, uint32_t steps) : from(from), stride(stride), steps(steps) {}

    template <typename F> ESIMD_INLINE void start(const F & cells_of) {
        repeat<FLYING>([&](auto i) SYCL_ESIMD_FUNCTION { read<i>(cells_of); });
    }

    template <typename F, typename G> ESIMD_INLINE void run(const F & cells_of, const G & use) {
#pragma unroll 1
        while (step[0] >= 0) {
            repeat<FLYING>([&](auto i) SYCL_ESIMD_FUNCTION {
                if (step[i] >= 0) {
                    use(step[i], rows[i]);
                    read<i>(cells_of);
                }
            });
        }
    }

  private:
    template <int I, typename F> ESIMD_INLINE void read(const F & cells_of) {
        step[I] = -1;
        if (steps != 0) {
            step[I] = fbl(steps);
            steps &= steps - 1;
            rows[I].read(from, stride, cells_of(step[I]));
        }
    }
};

// places in the local memory, in words
template <typename row_t, int HEADS> struct local_memory {
    static constexpr int SENT    = HEADS * row_t::DIM / 4;                          // the sums of a thread for a quarter of the dimensions
    static constexpr int QUERY   = 0;                                               // [segment][word][lane]
    static constexpr int SCALES  = QUERY + row_t::SEGMENTS * WORDS * LANES;         // [head]
    static constexpr int PEAKS   = SCALES + HEADS;                                  // [thread][head]
    static constexpr int TOTALS  = PEAKS + TEAM * HEADS;                            // [thread][head]
    static constexpr int WEIGHTS = TOTALS + TEAM * HEADS;                           // [step][pair][head][cell], 2 of them in a word
    static constexpr int SUMS    = WEIGHTS + ENTRIES_OF_PART * HEADS / 2;           // [thread][SENT]
    static constexpr int SIZE    = SUMS + TEAM * SENT;
};

static constexpr float LOWEST = -1.0e30f;  // below the score of every live cell

// The entries of a pair: the pairs of all parts take turns, one tile each. An entry without a cell is dead in the mask too, it takes any cell.
static ESIMD_INLINE void read_entries(const attention & a, int token, int turn, simd<int32_t, STEPS * TILE> & cells, simd<sycl::half, STEPS * TILE> & mask) {
    constexpr auto props = properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached>, alignment<4> };
    mask                 = -std::numeric_limits<float>::infinity();
    repeat<STEPS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int S     = value;
        const int     entry = (S * a.n_parts * PAIRS + turn) * TILE;
        if (entry < a.n_entries) {
            mask.template select<TILE, 1>(S * TILE) = load<sycl::half, TILE>(a.mask + (size_t) token * a.n_entries + entry, props);
            if (a.cells != nullptr) {
                cells.template select<TILE, 1>(S * TILE) = load<int32_t, TILE>(a.cells + (size_t) divide(token, a.tokens_of_list) * a.n_entries + entry, props);
            } else {
                cells.template select<TILE, 1>(S * TILE) = simd<int32_t, TILE>(entry, 1);
            }
        }
    });
    cells = max<int32_t>(cells, simd<int32_t, STEPS * TILE>(0));
}

// One query for the systolic array. For Q8_0 it has integers of 16 bits: the high bytes are in the lane of the head, the low ones HEADS lanes further on.
template <typename row_t, int HEADS> static ESIMD_INLINE void prepare_query(const attention & a, int token, int head, int lane) {
    using local           = local_memory<row_t, HEADS>;
    constexpr int N       = row_t::SEGMENTS * WORDS;
    const auto    to_lane = [](int to, simd<uint32_t, N> words) SYCL_ESIMD_FUNCTION {
        repeat<N / 32>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I = value * 32;
            slm_scatter<uint32_t, 32>(simd<uint32_t, 32>((local::QUERY + I * LANES + to) * 4, LANES * 4), simd<uint32_t, 32>(words.template select<32, 1>(I)));
        });
    };
    const int               list  = divide(token, a.tokens_of_list);
    simd<float, row_t::DIM> x     = load<float, row_t::DIM>(a.q + list * a.q_list + (token - list * a.tokens_of_list) * a.q_token + head * a.q_head, properties{ alignment<4> }) * a.scale;
    float                   scale = 1.0f;
    if constexpr (HAS_SCALES<row_t>) {
        const float              peak = ggml_sycl_tiles::peak_of<row_t::DIM>(x);
        simd<int8_t, row_t::DIM> high, low;
        ggml_sycl_tiles::split<row_t::DIM>(x, peak, high, low);
        to_lane(lane, high.template bit_cast_view<uint32_t>());
        to_lane(lane + HEADS, low.template bit_cast_view<uint32_t>());
        scale = peak / ggml_sycl_tiles::INT16_PEAK;
    } else {
        simd<sycl::half, row_t::DIM> v = convert<sycl::half>(x);
        to_lane(lane, v.template bit_cast_view<uint32_t>());
    }
    slm_block_store<float, 1>((local::SCALES + lane) * 4, simd<float, 1>(scale));
}

// the dot products of BATCH cells with the queries: [cell][head]
template <typename row_t, int HEADS, typename query_t, typename rows_t> static ESIMD_INLINE simd<float, BATCH * HEADS> compare(query_t & query, rows_t & rows) {
    using value_t                  = std::conditional_t<HAS_SCALES<row_t>, int8_t, sycl::half>;
    constexpr int              N   = 32 / sizeof(value_t);  // of a segment
    simd<float, BATCH * LANES> sum = 0.0f;
    repeat<row_t::SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int             S        = value;
        simd<value_t, LANES * N>  of_heads = query.template select<WORDS * LANES, 1>(S * WORDS * LANES).template bit_cast_view<value_t>();
        simd<value_t, BATCH * N>  of_cells;
        repeat<BATCH>([&](auto cell) SYCL_ESIMD_FUNCTION {
            constexpr int C = cell;
            of_cells.template select<N, 1>(C * N) = rows.template values<value_t, N, C, S>();
        });
        if constexpr (HAS_SCALES<row_t>) {
            simd<float, BATCH * LANES> dot   = convert<float>(xmx::dpas<WORDS, BATCH, int32_t>(of_heads, of_cells));
            simd<float, BATCH>         scale = convert<float>(rows.template scales<S>());
            repeat<BATCH>([&](auto cell) SYCL_ESIMD_FUNCTION {
                constexpr int C = cell;
                sum.template select<LANES, 1>(C * LANES) += dot.template select<LANES, 1>(C * LANES) * (float) scale[C];
            });
        } else {
            sum = xmx::dpas<WORDS, BATCH, float>(sum, of_heads, of_cells);
        }
    });
    simd<float, BATCH * HEADS> y;
    repeat<BATCH>([&](auto cell) SYCL_ESIMD_FUNCTION {
        constexpr int      C       = cell;
        simd<float, HEADS> of_cell = sum.template select<HEADS, 1>(C * LANES);
        if constexpr (HAS_SCALES<row_t>) {
            of_cell = of_cell * 256.0f + sum.template select<HEADS, 1>(C * LANES + HEADS);
        }
        y.template select<HEADS, 1>(C * HEADS) = of_cell;
    });
    return y;
}

// sums [block of 16 dimensions][head][lane] += weight [head][cell] * the values of a tile
template <typename row_t, int HEADS, typename rows_t, int N> static ESIMD_INLINE void add_values(rows_t & rows, simd<sycl::half, HEADS * TILE> & weight, simd<float, N> & sums) {
    repeat<row_t::SEGMENTS / 2>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int                  S = value;
        simd<sycl::half, HEADS * TILE> w = weight;
        if constexpr (HAS_SCALES<row_t>) {
            w *= rows.template scales<S>().template replicate<HEADS>();
        }
        repeat<row_t::DIMS / LANES>([&](auto block) SYCL_ESIMD_FUNCTION {
            constexpr int                  B = block;
            simd<sycl::half, TILE * LANES> x;  // [pair of cells][lane][cell of the pair]
            repeat<TILE>([&](auto cell) SYCL_ESIMD_FUNCTION {
                constexpr int C = cell, TO = C / 2 * 2 * LANES + C % 2;
                if constexpr (HAS_SCALES<row_t>) {
                    // the bits of the half 1664 + x are 0x6680 + x, this needs less instructions than a conversion
                    x.template bit_cast_view<int16_t>().template select<LANES, 2>(TO) = convert<int16_t>(rows.template values<int8_t, LANES, C, S, B * LANES>()) + (int16_t) 0x6680;
                } else {
                    x.template select<LANES, 2>(TO) = rows.template values<sycl::half, LANES, C, S>();
                }
            });
            if constexpr (HAS_SCALES<row_t>) {
                x -= sycl::half(1664.0f);
            }
            constexpr int     SIZE = HEADS * LANES, TO = (S * row_t::DIMS / LANES + B) * SIZE;
            simd<float, SIZE> sum           = sums.template select<SIZE, 1>(TO);
            sums.template select<SIZE, 1>(TO) = xmx::dpas<WORDS, HEADS, float>(sum, x, w);
        });
    });
}

template <typename row_t, int HEADS> static sycl::event launch_attention(sycl::queue & queue, const attention & a) {
    using local            = local_memory<row_t, HEADS>;
    constexpr int SEGMENTS = row_t::SEGMENTS, QUARTER = row_t::DIM / 4, SENT = local::SENT;
    static_assert(SEGMENTS / 2 * row_t::STRIDE % row_t::ALIGN == 0, "the second half of a row must be aligned");
    const sycl::range<3> groups(a.n_tokens, a.n_heads / HEADS, a.n_parts), team(1, 1, TEAM);
    return launch<256>(queue, sycl::nd_range<3>(groups * team, team), [=](sycl::nd_item<3> it) SYCL_ESIMD_FUNCTION {
        slm_init<local::SIZE * 4>();
        const int token = it.get_group(0), first_head = it.get_group(1) * HEADS, part = it.get_group(2), member = it.get_local_id(2);
        const int kv_head = divide(first_head * a.n_kv_heads, a.n_heads);
        const int pair = member % PAIRS, half = member / PAIRS;

        simd<int32_t, STEPS * TILE>    cells;
        simd<sycl::half, STEPS * TILE> mask;
        read_entries(a, token, pair * a.n_parts + part, cells, mask);
        if (member < HEADS) {
            prepare_query<row_t, HEADS>(a, token, first_head + member, member);
        }

        simd<float, STEPS * BATCH * HEADS> scores;  // [step][cell][head]
        uint32_t                           live = 0, live_batches = 0;  // steps with a live entry of the pair, and of the thread
        repeat<STEPS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int       S       = value;
            simd<float, TILE>   of_tile = convert<float>(simd<sycl::half, TILE>(mask.template select<TILE, 1>(S * TILE)));
            simd<float, BATCH>  mine    = of_tile.template select<BATCH, 1>(half * BATCH);
            live |= (uint32_t) (of_tile > LOWEST).any() << S;
            live_batches |= (uint32_t) (mine > LOWEST).any() << S;
            scores.template select<BATCH * HEADS, 1>(S * BATCH * HEADS) = mine.template replicate_vs_w_hs<BATCH, 1, HEADS, 0>(0);
        });

        simd<float, HEADS> peak = LOWEST;
        {
            // two batches of long rows do not fit
            row_stream<cell_rows<row_t, SEGMENTS, BATCH>, (SEGMENTS > 8 ? 1 : 2)> keys{ a.k + kv_head * a.k_head, a.k_cell, live_batches };
            const auto cells_of = [&](int step) SYCL_ESIMD_FUNCTION { return simd<int32_t, BATCH>(cells.template select<BATCH, 1>(step * TILE + half * BATCH)); };
            keys.start(cells_of);
            barrier();
            simd<uint32_t, SEGMENTS * WORDS * LANES> query = load_slm<SEGMENTS * WORDS * LANES, uint32_t>(local::QUERY);
            simd<float, HEADS>                       scale = load_slm<HEADS>(local::SCALES);
            keys.run(cells_of, [&](int step, auto & rows) SYCL_ESIMD_FUNCTION {
                simd<float, BATCH * HEADS> y = compare<row_t, HEADS>(query, rows) * scale.template replicate<BATCH>() + scores.template select<BATCH * HEADS, 1>(step * BATCH * HEADS);
                scores.template select<BATCH * HEADS, 1>(step * BATCH * HEADS) = y;
                peak                                                          = max<float>(peak, max_rows<BATCH, HEADS>(y));
            });
        }
        slm_block_store<float, HEADS>((local::PEAKS + member * HEADS) * 4, peak);

        // the first values are on their way while the team computes the weights
        row_stream<cell_rows<row_t, SEGMENTS / 2, TILE>, 2> values{ a.v + kv_head * a.v_head + half * (SEGMENTS / 2 * row_t::STRIDE), a.v_cell, live };
        const auto cells_of = [&](int step) SYCL_ESIMD_FUNCTION { return simd<int32_t, TILE>(cells.template select<TILE, 1>(step * TILE)); };
        values.start(cells_of);
        barrier();

        peak                     = max_rows<TEAM, HEADS>(load_slm<TEAM * HEADS>(local::PEAKS));
        simd<float, HEADS> total = 0.0f;
#pragma unroll 1
        for (uint32_t steps = live; steps != 0; steps &= steps - 1) {
            const int                  step = fbl(steps);
            simd<float, BATCH * HEADS> p    = scores.template select<BATCH * HEADS, 1>(step * BATCH * HEADS);
            p                               = exp2(simd<float, BATCH * HEADS>((p - peak.template replicate<BATCH>()) * LOG2_E));
            total += sum_rows<BATCH, HEADS>(p);
            simd<sycl::half, BATCH * HEADS> weight = convert<sycl::half>(p), sorted;  // sorted: [group of 4 cells][head][cell]
            repeat<BATCH>([&](auto cell) SYCL_ESIMD_FUNCTION {
                constexpr int C = cell;
                sorted.template select<HEADS, 4>(C / 4 * HEADS * 4 + C % 4) = weight.template select<HEADS, 1>(C * HEADS);
            });
            simd<uint32_t, HEADS> at(local::WEIGHTS * 4 + ((step * PAIRS + pair) * HEADS * TILE + half * BATCH) * 2, TILE * 2);
            slm_scatter<uint64_t, HEADS * 2, 2>(at, simd<uint64_t, HEADS * 2>(sorted.template bit_cast_view<uint64_t>()));
        }
        barrier();

        simd<float, 2 * SENT> sums = 0.0f;  // [block of 16 dimensions][head][lane]
        values.run(cells_of, [&](int step, auto & rows) SYCL_ESIMD_FUNCTION {
            simd<uint32_t, HEADS * TILE / 2> words  = load_slm<HEADS * TILE / 2, uint32_t>(local::WEIGHTS + (step * PAIRS + pair) * HEADS * TILE / 2);
            simd<sycl::half, HEADS * TILE>   weight = words.template bit_cast_view<sycl::half>();
            add_values<row_t, HEADS>(rows, weight, sums);
        });

        // first two pairs add up their sums, each thread sends a quarter of the dimensions to its partner
        const int side = pair / (PAIRS / 2), partner = member ^ (PAIRS / 2);
        slm_block_store<float, HEADS>((local::TOTALS + member * HEADS) * 4, total);
        store_slm<SENT>(local::SUMS + member * SENT, simd<float, SENT>(sums.template select<SENT, 1>((1 - side) * SENT)));
        barrier();
        simd<float, SENT> mine = sums.template select<SENT, 1>(side * SENT);
        mine += load_slm<SENT>(local::SUMS + partner * SENT);
        // only this thread has read the place of the partner, so it is free now
        repeat<HEADS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int        H = value;
            simd<float, QUARTER> of_head;
            repeat<QUARTER / LANES>([&](auto block) SYCL_ESIMD_FUNCTION {
                constexpr int B = block;
                of_head.template select<LANES, 1>(B * LANES) = mine.template select<LANES, 1>((B * HEADS + H) * LANES);
            });
            slm_block_store<float, QUARTER>((local::SUMS + partner * SENT + H * QUARTER) * 4, of_head);
        });
        barrier();

        // then each thread adds up a slice of the output
        const int quarter = member / HEADS, head = member % HEADS;
        if (quarter >= 4) {
            return;
        }
        total                  = sum_rows<TEAM, HEADS>(load_slm<TEAM * HEADS>(local::TOTALS));
        simd<float, QUARTER> y = 0.0f;
#pragma unroll
        for (int i = 0; i < PAIRS / 2; ++i) {
            const int from = quarter / 2 * PAIRS + (1 - quarter % 2) * (PAIRS / 2) + i;
            y += slm_block_load<float, QUARTER>((local::SUMS + from * SENT + head * QUARTER) * 4);
        }
        const float  weight = total[head];
        const size_t slice  = (size_t) (token * a.n_heads + first_head + head) * 4 + quarter;
        if (a.parts != nullptr) {
            float *            to    = a.parts + (slice * a.n_parts + part) * part_size(row_t::DIM);
            simd<float, LANES> front = 0.0f;
            front[0]                 = peak[head];
            front[1]                 = weight;
            block_store<float, LANES>(to, front);
            block_store<float, QUARTER>(to + LANES, y);
        } else {
            y *= weight > 0.0f ? 1.0f / weight : 0.0f;
            block_store<float, QUARTER>(a.out + slice * QUARTER, y);
        }
    });
}

// the weights of a part are relative to its own maximum
template <int DIM> static sycl::event launch_join(sycl::queue & queue, const attention & a) {
    return launch<256>(queue, sycl::range<3>(a.n_tokens, a.n_heads, 4), [=](sycl::nd_item<3> it) SYCL_ESIMD_FUNCTION {
        constexpr int   QUARTER = DIM / 4, SIZE = part_size(DIM);
        const int       token = it.get_global_id(0), head = it.get_global_id(1), quarter = it.get_global_id(2);
        const size_t    slice   = (size_t) (token * a.n_heads + head) * 4 + quarter;
        const float *   parts   = a.parts + slice * a.n_parts * SIZE;
        simd<float, MAX_PARTS * QUARTER> of_parts;
        repeat<MAX_PARTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int P = value;
            of_parts.template select<QUARTER, 1>(P * QUARTER) = block_load<float, QUARTER>(parts + P * SIZE + LANES, simd_mask<1>(P < a.n_parts), simd<float, QUARTER>(0.0f), properties{ cache_hint_L1<cache_hint::cached>, cache_hint_L2<cache_hint::cached> });
        });
        simd_mask<MAX_PARTS>       is_part = simd<int32_t, MAX_PARTS>(0, 1) < a.n_parts;
        simd<uint32_t, MAX_PARTS>  at(0, SIZE * 4);
        simd<float, 2 * MAX_PARTS> none;
        none.template select<MAX_PARTS, 1>(0)         = LOWEST;
        none.template select<MAX_PARTS, 1>(MAX_PARTS) = 0.0f;
        simd<float, 2 * MAX_PARTS> front  = gather<float, 2 * MAX_PARTS, 2>(parts, at, is_part, none);  // the maxima, then the sums of the weights
        simd<float, MAX_PARTS>     peaks  = front.template select<MAX_PARTS, 1>(0), totals = front.template select<MAX_PARTS, 1>(MAX_PARTS);
        simd<float, MAX_PARTS>     factor = exp2(simd<float, MAX_PARTS>((peaks - hmax<float>(peaks)) * LOG2_E));
        const float                total  = reduce<float>(simd<float, MAX_PARTS>(totals * factor), std::plus<>());
        simd<float, QUARTER>       y      = 0.0f;
        repeat<MAX_PARTS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int P = value;
            y += of_parts.template select<QUARTER, 1>(P * QUARTER) * (float) factor[P];
        });
        y *= total > 0.0f ? 1.0f / total : 0.0f;
        if (a.hadamard != 0) {
            hadamard(y, a.hadamard);
        }
        if (a.gate != nullptr) {
            y *= sigmoid<QUARTER>(load<float, QUARTER>(a.gate + token * a.gate_token + head * a.gate_head + quarter * QUARTER, properties{ alignment<4> }));
        }
        block_store<float, QUARTER>(a.out + slice * QUARTER, y);
    });
}

}  // namespace ggml_sycl_fattn_few

#endif  // GGML_SYCL_FATTN_FEW_KERNELS_HPP
