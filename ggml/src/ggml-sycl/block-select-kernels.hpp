#ifndef GGML_SYCL_BLOCK_SELECT_KERNELS_HPP
#define GGML_SYCL_BLOCK_SELECT_KERNELS_HPP

// The blocks of a KV cache that the sparse attention of a few tokens reads, in two launches:
//  - score: sum over the heads of max(query * key, 0) * weight, for each token and block, and the maximum of each chunk of 16 blocks. The keys are Q8_0 and the queries become 16-bit integers, so the systolic array computes the dot products of each segment without rounding.
//  - select: a work group lists the cells of the best blocks of one token. The n best blocks are in the n chunks with the best maxima, so the group first finds these chunks and then compares only their scores.

#include "tiles.hpp"

namespace ggml_sycl_block_select {

using namespace ggml_sycl_xe2;
using ggml_sycl_tiles::INT16_PEAK;
namespace xmx = ggml_sycl_xmx::esimd;

static constexpr int DIM        = 128;  // of a key
static constexpr int HEADS      = 4;
static constexpr int SEGMENT    = 32;   // values with one scale
static constexpr int SEGMENTS   = DIM / SEGMENT;
static constexpr int CELLS      = 4;    // of a block: block b has the cells 4 * b ... 4 * b + 3
static constexpr int MAX_TOKENS = 8;
static constexpr int MAX_BEST   = 512;

// The blocks are cut into chunks, and the chunks into regions, one for each thread that computes scores.
static constexpr int CHUNK      = 16;    // blocks
static constexpr int REGIONS    = 1024;
static constexpr int MAX_SLOTS  = 16;    // chunks of a region
static constexpr int MAX_BLOCKS = REGIONS * MAX_SLOTS * CHUNK;

template <typename T> static ESIMD_INLINE T first_chunk(int n_chunks, T region) {
    return region * n_chunks / REGIONS;
}

struct selection {
    int n_tokens;
    int n_blocks;   // a multiple of CHUNK
    int n_best;     // blocks for each token, a multiple of BATCH
    int n_cells;    // of the cache
    int n_extra;    // cells of each token behind the ones of its blocks
    int n_entries;  // of a list, a multiple of BATCH * CELLS

    const float *   q;  // [DIM, HEADS, n_tokens]
    size_t          q_head;  // floats from head to head
    size_t          q_token;
    const float *   weight;    // [HEADS, n_tokens]
    const uint8_t * keys;      // Q8_0 [DIM, n_blocks]
    const int32_t * visible;   // [2, n_tokens], the first block that a token sees and the end
    const int32_t * extra;     // [n_extra, n_tokens]

    float *      scores;  // [n_blocks, n_tokens], -inf for a block that the token does not see
    float *      maxima;  // [MAX_SLOTS, MAX_TOKENS, REGIONS], -inf for no chunk
    int32_t *    list;    // [n_entries, n_tokens], -1 for no cell
    sycl::half * mask;    // [n_entries, n_tokens], 0 or -inf
};

static constexpr float NONE = -std::numeric_limits<float>::infinity();

// ---- score ----

static constexpr int LANES = 16;  // of a dpas
static constexpr int WORDS = 8;   // of a segment
static constexpr int KEYS  = 8;   // of a step, the rows of a dpas
static constexpr int STEPS = CHUNK / KEYS;
static constexpr int TEAM  = 32;

// The queries in the local memory: words [group of lanes][high, low][segment][word][lane], then scales [group of lanes][lane]. A group of lanes has the heads of 4 tokens.
static constexpr int GROUP_TOKENS = LANES / HEADS;
static constexpr int GROUP_WORDS  = 2 * SEGMENTS * WORDS * LANES;

template <int GROUPS> static ESIMD_INLINE void store_query(const selection & s, int token, int head) {
    simd<int8_t, DIM> high = 0, low = 0;
    float             scale = 0.0f;
    if (token < s.n_tokens) {
        simd<float, DIM> x    = load<float, DIM>(s.q + token * s.q_token + head * s.q_head, properties{ alignment<4> });
        const float      peak = ggml_sycl_tiles::peak_of<DIM>(x);
        ggml_sycl_tiles::split<DIM>(x, peak, high, low);
        scale = peak / INT16_PEAK * (float) block_load<float, 1>(s.weight + token * HEADS + head)[0];
    }
    const int                           lane = token % GROUP_TOKENS * HEADS + head, group = token / GROUP_TOKENS;
    simd<uint32_t, SEGMENTS * WORDS> at((group * GROUP_WORDS + lane) * 4, LANES * 4);
    slm_scatter<uint32_t, SEGMENTS * WORDS>(at, high.template bit_cast_view<uint32_t>());
    slm_scatter<uint32_t, SEGMENTS * WORDS>(at + SEGMENTS * WORDS * LANES * 4, low.template bit_cast_view<uint32_t>());
    slm_block_store<float, 1>((GROUPS * GROUP_WORDS + group * LANES + lane) * 4, simd<float, 1>(scale));
}

struct block_keys {
    static constexpr int BLOCK = sizeof(block_q8_0) / 2;  // 16-bit words, the scale comes first
    static constexpr int ROW   = SEGMENTS * BLOCK;

    simd<uint32_t, KEYS * ROW / 2> data;

    ESIMD_INLINE void read(const uint8_t * keys, int step) {
        data = load<uint32_t, KEYS * ROW / 2>(keys + (size_t) step * KEYS * ROW * 2, properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<8> });
    }

    template <int S> ESIMD_INLINE simd<int8_t, KEYS * SEGMENT> segment() {
        simd<uint16_t, KEYS * SEGMENT / 2> v;
        repeat<KEYS>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int K = value;
            v.template select<SEGMENT / 2, 1>(K * SEGMENT / 2) = data.template bit_cast_view<uint16_t>().template select<SEGMENT / 2, 1>(K * ROW + S * BLOCK + 1);
        });
        return v.template bit_cast_view<int8_t>();
    }

    template <int S> ESIMD_INLINE simd<float, KEYS> scales() {
        return convert<float>(simd<sycl::half, KEYS>(data.template bit_cast_view<sycl::half>().template select<KEYS, ROW>(S * BLOCK)));
    }
};

template <int GROUPS> static sycl::event launch_scores(sycl::queue & queue, const selection & s) {
    constexpr int TOKENS = GROUPS * GROUP_TOKENS;
    static_assert(TOKENS * HEADS <= TEAM);
    return launch<256>(queue, sycl::nd_range<1>(REGIONS, TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<GROUPS *(GROUP_WORDS + LANES) * 4>();
        const int member = it.get_local_id(0), region = it.get_global_id(0), n_chunks = s.n_blocks / CHUNK;
        const int first = first_chunk(n_chunks, region), end = first_chunk(n_chunks, region + 1);

        block_keys next;
        if (first < end) {
            next.read(s.keys, first * STEPS);
        }
        if (member < TOKENS * HEADS) {
            store_query<GROUPS>(s, member / HEADS, member % HEADS);
        }
        simd<int32_t, 2 * TOKENS> visible = 0;
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t < s.n_tokens) {
                visible.template select<2, 1>(2 * t) = block_load<int32_t, 2>(s.visible + 2 * t);
            }
        }
        barrier();
        simd<uint32_t, GROUPS * GROUP_WORDS> query = load_slm<GROUPS * GROUP_WORDS, uint32_t>(0);
        simd<float, GROUPS * LANES>          scale = load_slm<GROUPS * LANES>(GROUPS * GROUP_WORDS);

        simd<float, MAX_SLOTS * TOKENS> maxima = NONE;  // [slot][token]
        for (int chunk = first; chunk < end; ++chunk) {
            simd<float, CHUNK * TOKENS> score;  // [block][group][token of the group]
            repeat<STEPS>([&](auto step) SYCL_ESIMD_FUNCTION {
                block_keys keys = next;
                if (step + 1 < STEPS || chunk + 1 < end) {
                    next.read(s.keys, chunk * STEPS + step + 1);
                }
                simd<float, GROUPS * KEYS * LANES> sum = 0.0f;
                repeat<SEGMENTS>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int S = value;
                    simd<int8_t, KEYS * SEGMENT> of_keys = keys.template segment<S>();
                    simd<float, KEYS>            of_scale = keys.template scales<S>();
                    repeat<GROUPS>([&](auto group) SYCL_ESIMD_FUNCTION {
                        constexpr int G = group, AT = G * GROUP_WORDS + S * WORDS * LANES;
                        simd<int8_t, WORDS * LANES * 4> high = query.template select<WORDS * LANES, 1>(AT).template bit_cast_view<int8_t>();
                        simd<int8_t, WORDS * LANES * 4> low  = query.template select<WORDS * LANES, 1>(AT + GROUP_WORDS / 2).template bit_cast_view<int8_t>();
                        simd<int32_t, KEYS * LANES>     dot  = xmx::dpas<WORDS, KEYS, int32_t>(high, of_keys);
                        dot <<= 8;
                        dot                       = xmx::dpas<WORDS, KEYS, int32_t>(dot, low, of_keys);
                        simd<float, KEYS * LANES> v = convert<float>(dot);
#pragma unroll
                        for (int k = 0; k < KEYS; ++k) {
                            sum.template select<LANES, 1>((G * KEYS + k) * LANES) += v.template select<LANES, 1>(k * LANES) * (float) of_scale[k];
                        }
                    });
                });
                repeat<GROUPS>([&](auto group) SYCL_ESIMD_FUNCTION {
                    constexpr int G = group;
                    simd<float, KEYS * LANES> of_heads = max<float>(simd<float, KEYS * LANES>(sum.template select<KEYS * LANES, 1>(G * KEYS * LANES)), simd<float, KEYS * LANES>(0.0f));
                    simd<float, LANES>        of_lanes = scale.template select<LANES, 1>(G * LANES);
                    of_heads *= of_lanes.template replicate<KEYS>();
                    simd<float, KEYS * GROUP_TOKENS> of_tokens = sum_neighbours<KEYS * GROUP_TOKENS, HEADS>(of_heads);  // [key][token]
#pragma unroll
                    for (int k = 0; k < KEYS; ++k) {
                        score.template select<GROUP_TOKENS, 1>((step * KEYS + k) * TOKENS + G * GROUP_TOKENS) = of_tokens.template select<GROUP_TOKENS, 1>(k * GROUP_TOKENS);
                    }
                });
            });
#pragma unroll
            for (int t = 0; t < TOKENS; ++t) {
                if (t < s.n_tokens) {
                    const int          from = visible[2 * t], to = visible[2 * t + 1], at = chunk * CHUNK;
                    simd<float, CHUNK> v = score.template select<CHUNK, TOKENS>(t);
                    if (at < from || at + CHUNK > to) {
                        simd<int32_t, CHUNK> block(at, 1);
                        v.merge(simd<float, CHUNK>(NONE), (block < from) | (block >= to));
                        score.template select<CHUNK, TOKENS>(t) = v;
                    }
                    block_store<float, CHUNK>(s.scores + (size_t) t * s.n_blocks + at, v);
                }
            }
            maxima.template select<TOKENS, 1>((chunk - first) * TOKENS) = max_rows<CHUNK, TOKENS>(score);
        }
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
            if (t < s.n_tokens) {
                block_store<float, MAX_SLOTS>(s.maxima + (region * MAX_TOKENS + t) * MAX_SLOTS, simd<float, MAX_SLOTS>(maxima.template select<MAX_SLOTS, TOKENS>(t)));
            }
        }
    });
}

static inline sycl::event launch_scores(sycl::queue & queue, const selection & s) {
    return s.n_tokens <= GROUP_TOKENS ? launch_scores<1>(queue, s) : launch_scores<2>(queue, s);
}

// ---- select ----

static constexpr int MEMBERS = 32;                  // threads for one token, member m has the regions m, m + MEMBERS, ...
static constexpr int OWN     = REGIONS / MEMBERS;   // regions of a member
static constexpr int SHARE   = MAX_BEST / MEMBERS;  // chunks of a member that can hold the best blocks
static constexpr int BATCH   = 16;                  // blocks whose cells a member writes at once
static constexpr int BITS    = 4;                   // of the keys that a pass compares
static constexpr int VALUES  = 1 << BITS;

// The order of the scores as integers. A NaN counts as a score of -inf.
static constexpr int32_t KEY_INF  = 0x7f800000;
static constexpr int32_t KEY_DEAD = (int32_t) 0x807fffff;  // -inf
static constexpr int32_t KEY_LOW  = KEY_DEAD + 1;

template <int N> static ESIMD_INLINE simd<int32_t, N> key_of(simd<float, N> v) {
    simd<int32_t, N> bits = v.template bit_cast_view<int32_t>();
    simd<int32_t, N> key  = bits ^ ((bits >> 31) & 0x7fffffff);
    key.merge(simd<int32_t, N>(KEY_DEAD), (key > KEY_INF) | (key < KEY_DEAD));
    return key;
}

static ESIMD_INLINE uint32_t distance(int32_t from, int32_t to) {
    return (uint32_t) to - (uint32_t) from;
}

// the sum of the values in front of each one
template <int N> static ESIMD_INLINE simd<int32_t, N> sums_before(simd<int32_t, N> v) {
    simd<int32_t, N> sum = 0;
    sum.template select<N - 1, 1>(1) = v.template select<N - 1, 1>(0);
    repeat<5>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int STEP = 1 << value;
        if constexpr (STEP < N) {
            simd<int32_t, N - STEP> moved = sum.template select<N - STEP, 1>(0);
            sum.template select<N - STEP, 1>(STEP) += moved;
        }
    });
    return sum;
}

// The keys [row][lane] of a member in a search, as one bit for each: above the searched range, or inside of it.
template <int ROWS, int LANES> struct compared_keys {
    static constexpr int WORDS = ROWS * LANES / 32;

    simd<uint32_t, ROWS * LANES> place;  // of a key in the range
    simd<uint32_t, WORDS>        above = 0, inside;
    simd<uint32_t, BITS * WORDS> digit;  // the bits of the last count

    ESIMD_INLINE void set_range(simd<int32_t, ROWS * LANES> key, int32_t from, uint32_t width) {
        place = key.template bit_cast_view<uint32_t>();
        place -= (uint32_t) from;
        repeat<WORDS>([&](auto word) SYCL_ESIMD_FUNCTION {
            constexpr int W = word;
            inside.template select<1, 1>(W) = pack_mask(simd_mask<32>(place.template select<32, 1>(W * 32) <= width));
        });
    }

    // the keys inside for each value of the BITS bits from `bit` on
    ESIMD_INLINE simd<uint16_t, VALUES> count(int bit) {
        simd<uint32_t, VALUES * WORDS> sets;
        sets.template select<WORDS, 1>(0) = inside;
        repeat<BITS>([&](auto index) SYCL_ESIMD_FUNCTION {
            constexpr int  D    = index, HALF = WORDS << D;  // each bit splits the sets of the lower ones
            const uint32_t mask = 1u << (bit + D);
            repeat<WORDS>([&](auto word) SYCL_ESIMD_FUNCTION {
                constexpr int W = word;
                digit.template select<1, 1>(D * WORDS + W) = pack_mask(simd_mask<32>((place.template select<32, 1>(W * 32) & mask) != 0));
            });
            simd<uint32_t, WORDS> ones = digit.template select<WORDS, 1>(D * WORDS);
            simd<uint32_t, HALF>  both = sets.template select<HALF, 1>(0);
            simd<uint32_t, HALF>  set  = both & ones.template replicate<1 << D>();
            sets.template select<HALF, 1>(0)    = both ^ set;
            sets.template select<HALF, 1>(HALF) = set;
        });
        simd<uint32_t, VALUES * WORDS> ones = cbit(sets);
        return convert<uint16_t>(sum_neighbours<VALUES, WORDS, uint32_t>(ones));
    }

    // Only the keys with this value of the bits stay inside, the ones with a larger value go above.
    ESIMD_INLINE void keep(uint32_t value) {
        repeat<BITS>([&](auto index) SYCL_ESIMD_FUNCTION {
            constexpr int         D    = BITS - 1 - index;
            const uint32_t        want = 0u - (value >> D & 1);
            simd<uint32_t, WORDS> ones = inside & digit.template select<WORDS, 1>(D * WORDS);
            above |= ones & ~want;
            inside = (ones & want) | ((inside ^ ones) & ~want);
        });
    }

    // the marked keys of each lane, one bit for each row
    static ESIMD_INLINE simd<uint32_t, LANES> columns(simd<uint32_t, WORDS> marked) {
        simd<uint32_t, LANES> column = 0;
        repeat<ROWS>([&](auto row) SYCL_ESIMD_FUNCTION {
            constexpr int  R    = row;
            const uint32_t bits = (uint32_t) marked[R * LANES / 32] >> R * LANES % 32;
            column.merge(simd<uint32_t, LANES>(column | 1u << R), unpack_mask<LANES>(bits));
        });
        return column;
    }
};

// The members of a group that search the best keys together. The result is a list in the local memory.
struct search_team {
    static constexpr int TABLE = MEMBERS * std::max(OWN, VALUES) * 2;  // bytes
    static constexpr int LIST  = 2 * TABLE;
    static constexpr int BYTES = LIST + MAX_BEST * 4;

    int member;
    int turn;  // two tables take turns, because a slower member can still read the last one

    // each member gives a row of N values and gets the rows of all
    template <typename T, int N> ESIMD_INLINE simd<T, MEMBERS * N> exchange(simd<T, N> row) {
        constexpr int WORDS = N * sizeof(T) / 4;
        const int     table = turn * TABLE;
        turn ^= 1;
        simd<uint32_t, WORDS> words = row.template bit_cast_view<uint32_t>();
        slm_block_store<uint32_t, WORDS>(table + member * WORDS * 4, words);
        barrier();
        simd<uint32_t, MEMBERS * WORDS> all = load_slm<MEMBERS * WORDS, uint32_t>(table / 4);
        return all.template bit_cast_view<T>();
    }

    // How many of the counted keys are in front of each lane, in the order [lane][member]. `total` gets the number of all.
    template <int LANES> ESIMD_INLINE simd<int32_t, LANES> places(simd<uint32_t, LANES> count, int & total) {
        simd<uint16_t, MEMBERS * LANES> all   = exchange<uint16_t, LANES>(convert<uint16_t>(count));
        simd<uint16_t, LANES>           front = 0;
#pragma unroll
        for (int m = 0; m < MEMBERS; ++m) {
            if (m < member) {
                front += all.template select<LANES, 1>(m * LANES);
            }
        }
        simd<int32_t, LANES> sum    = convert<int32_t>(sum_rows<MEMBERS, LANES, uint16_t>(all));
        simd<int32_t, LANES> before = sums_before<LANES>(sum);
        total                       = (int) before[LANES - 1] + (int) sum[LANES - 1];
        return before + convert<int32_t>(front);
    }

    // Lists first[lane] + row for the n_best largest keys of all members, or for all above KEY_DEAD if there are not more. The list has the order [lane][member][row], and so have equal keys. Returns its length.
    // No key is above `highest`, and n_best keys reach `limit` if it is not KEY_LOW. The limit of the list replaces it.
    template <int ROWS, int LANES> ESIMD_INLINE int list_best(simd<int32_t, ROWS * LANES> key, simd<int32_t, LANES> first, int n_keys, int n_best, int32_t highest, int32_t & limit) {
        compared_keys<ROWS, LANES> keys;
        int                        need = n_best, n_inside = 0;
        if (n_keys <= n_best) {
            keys.set_range(key, KEY_LOW, distance(KEY_LOW, KEY_INF));
        } else {
            // the two octaves below the highest key, then wider ranges below them
            uint32_t span  = (1u << 24) - 1;
            int32_t  to    = highest;
            bool     found = false;
#pragma unroll 1
            while (!found) {
                const int32_t  from  = distance(limit, to) <= span ? limit : (int32_t) ((uint32_t) to - span);
                const uint32_t width = distance(from, to);
                uint32_t       place = 0;
                keys.set_range(key, from, width);
#pragma unroll 1
                for (int bit = width < VALUES ? 0 : 32 - BITS - (int) fbh(width);; bit = std::max(bit - BITS, 0)) {
                    simd<int32_t, VALUES> count  = convert<int32_t>(sum_rows<MEMBERS, VALUES, uint16_t>(exchange<uint16_t, VALUES>(keys.count(bit))));
                    simd<int32_t, VALUES> before = sums_before<VALUES>(count);
                    const int             total  = (int) before[VALUES - 1] + (int) count[VALUES - 1];
                    if (total < need) {  // only possible for the first bits
                        keys.above |= keys.inside;
                        need -= total;
                        n_inside = 0;
                        found    = from == KEY_LOW;
                        to       = (int32_t) ((uint32_t) from - 1);
                        span     = span << 4 | 15;
                        break;
                    }
                    // the values up to this one hold more keys than the ones that are not needed
                    const uint32_t value = cbit(pack_mask(simd_mask<VALUES>(before <= total - need))) - 1;
                    keys.keep(value);
                    need -= total - (int) before[value] - (int) count[value];
                    n_inside = count[value];
                    place    = (place >> bit >> BITS << BITS | value) << bit;
                    if (n_inside <= need || bit == 0) {
                        found = true;
                        break;
                    }
                }
                if (found) {
                    limit = (int32_t) ((uint32_t) from + place);
                }
            }
        }

        simd<uint32_t, LANES> open = keys.columns(keys.inside), chosen = keys.columns(keys.above);
        int                   total;
        if (n_inside > need) {
            // equal keys: the first ones
            simd<int32_t, LANES> left = need - places<LANES>(cbit(open), total);
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                simd<uint32_t, LANES> lowest = open & (0u - open);
                chosen.merge(simd<uint32_t, LANES>(chosen | lowest), left > r);
                open ^= lowest;
            }
        } else {
            chosen |= open;
        }
        simd<int32_t, LANES> place = places<LANES>(cbit(chosen), total);
        repeat<ROWS>([&](auto row) SYCL_ESIMD_FUNCTION {
            constexpr int         R      = row;
            simd<uint32_t, LANES> is_one = chosen >> R & 1u;
            simd<uint32_t, LANES> at     = place * 4 + LIST;
            slm_scatter<int32_t, LANES>(at, simd<int32_t, LANES>(first + R), is_one != 0);
            place += is_one;
        });
        barrier();
        return total;
    }
};

// The cells of a list and their mask, dead ones are -1 and -inf.
static ESIMD_INLINE void store_cells(const selection & s, int token, int at, simd<int32_t, BATCH * CELLS> cell) {
    simd_mask<BATCH * CELLS>      dead = (cell < 0) | (cell >= s.n_cells);
    simd<uint16_t, BATCH * CELLS> mask = 0;
    cell.merge(simd<int32_t, BATCH * CELLS>(-1), dead);
    mask.merge(simd<uint16_t, BATCH * CELLS>(0xfc00), dead);
    const size_t to = (size_t) token * s.n_entries + at;
    block_store<int32_t, BATCH * CELLS>(s.list + to, cell);
    block_store<uint32_t, BATCH * CELLS / 2>(reinterpret_cast<uint32_t *>(s.mask + to), mask.template bit_cast_view<uint32_t>());
}

template <int SLOTS> static sycl::event launch_select(sycl::queue & queue, const selection & s) {
    return launch<256>(queue, sycl::nd_range<1>(s.n_tokens * MEMBERS, MEMBERS), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        slm_init<search_team::BYTES>();
        const int     token = it.get_group(0), member = it.get_local_id(0), n_chunks = s.n_blocks / CHUNK;
        const float * scores = s.scores + (size_t) token * s.n_blocks;
        search_team   team{ member, 0 };

        simd<int32_t, OWN>       region(member, MEMBERS);
        simd<float, SLOTS * OWN> maxima = NONE;  // [slot][region]
        repeat<SLOTS / 8>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int       I  = value * 8;
            simd<uint32_t, OWN> at = ((region * MAX_TOKENS + token) * MAX_SLOTS + I) * 4;
            maxima.template select<8 * OWN, 1>(I * OWN) = gather<float, 8 * OWN, 8>(s.maxima, at, properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached> });
        });
        // the entries behind the ones of the blocks
#pragma unroll 1
        for (int at = (s.n_best + member * BATCH) * CELLS; at < s.n_entries; at += MEMBERS * BATCH * CELLS) {
            simd<int32_t, BATCH * CELLS> cell = -1, number(at - s.n_best * CELLS, 1);
            if ((int) number[0] < s.n_extra) {
                simd<uint32_t, BATCH * CELLS> from = (token * s.n_extra + number) * 4;
                cell = gather<int32_t, BATCH * CELLS>(s.extra, from, number < s.n_extra, cell);
            }
            store_cells(s, token, at, cell);
        }

        simd<int32_t, SLOTS * OWN> top     = key_of<SLOTS * OWN>(maxima);
        const int32_t              highest = hmax<int32_t>(team.exchange<int32_t, 1>(hmax<int32_t>(top)));
        int                        n_found = 0;
        if (highest > KEY_DEAD) {
            int32_t   limit    = KEY_LOW;
            const int n_listed = team.list_best<SLOTS, OWN>(top, first_chunk(n_chunks, region), n_chunks, s.n_best, highest, limit);
            if (n_listed < s.n_best) {
                limit = KEY_LOW;
            }

            simd<int32_t, SHARE>       number(member, MEMBERS);
            simd_mask<SHARE>           is_listed = number < n_listed;
            simd<int32_t, SHARE>       block     = slm_gather<int32_t, SHARE>(simd<uint32_t, SHARE>(number * 4 + search_team::LIST)) * CHUNK;
            simd<float, CHUNK * SHARE> score;  // [block][chunk]
            repeat<CHUNK / 8>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int         I  = value * 8;
                simd<uint32_t, SHARE> at = (block + I) * 4;
                score.template select<8 * SHARE, 1>(I * SHARE) = gather<float, 8 * SHARE, 8>(scores, at, is_listed, simd<float, 8 * SHARE>(NONE));
            });
            n_found = team.list_best<CHUNK, SHARE>(key_of<CHUNK * SHARE>(score), block, n_listed * CHUNK, s.n_best, highest, limit);
        }

        if (member * BATCH < s.n_best) {
            simd<int32_t, BATCH> number(member * BATCH, 1);
            simd<int32_t, BATCH> block = slm_block_load<int32_t, BATCH>(search_team::LIST + member * BATCH * 4);
            block.merge(simd<int32_t, BATCH>(-1), number >= n_found);
            simd<int32_t, BATCH * CELLS> cell;
#pragma unroll
            for (int c = 0; c < CELLS; ++c) {
                cell.template select<BATCH, CELLS>(c) = block * CELLS + c;
            }
            store_cells(s, token, member * BATCH * CELLS, cell);
        }
    });
}

static inline sycl::event launch_select(sycl::queue & queue, const selection & s) {
    return s.n_blocks <= 8 * REGIONS * CHUNK ? launch_select<8>(queue, s) : launch_select<MAX_SLOTS>(queue, s);
}

}  // namespace ggml_sycl_block_select

#endif  // GGML_SYCL_BLOCK_SELECT_KERNELS_HPP
