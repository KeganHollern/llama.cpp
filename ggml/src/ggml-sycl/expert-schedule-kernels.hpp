#ifndef GGML_SYCL_EXPERT_SCHEDULE_KERNELS_HPP
#define GGML_SYCL_EXPERT_SCHEDULE_KERNELS_HPP

// The pairs of a token and an expert slot of a large batch, sorted by their expert and cut into chunks.
//
// A thread for each expert reads the experts of all pairs. The number of pairs with a smaller expert tells where its own pairs and chunks go, so no thread needs anything from another one.

#include "xe2.hpp"

namespace ggml_sycl_xe2 {

struct expert_schedule {
    const int32_t * ids;        // the experts of token t start `t * stride` bytes behind, -1 is a skipped slot
    size_t          stride;
    int             n_slots;
    int             n_tokens;
    int             n_experts;
    int             max_chunk;  // pairs of a chunk
    int             n_chunks;   // ggml_sycl_mmid_max_tiles()
    int32_t *       pairs;      // {slot, token}, room for all pairs
    int32_t *       chunks;     // {expert, first pair, last pair + 1}, an empty one is {0, 0, 0}

    int n_pairs() const { return n_slots * n_tokens; }
};

static sycl::event launch_schedule(sycl::queue & q, const expert_schedule & s) {
    constexpr int GROUP = 32, GROUPS = 16;  // pairs of a message, messages at a time

    const int   n_pairs   = s.n_pairs();
    const float slot_part = 1.0f / s.n_slots;

    return launch<128>(q, sycl::range<1>(s.n_experts), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        const int expert = it.get_global_id(0);

        // f(experts, slots, tokens) for each group of pairs, the expert is -1 behind the last pair
        const auto for_groups = [&](const auto & f) SYCL_ESIMD_FUNCTION {
            for (int first = 0; first < n_pairs; first += GROUPS * GROUP) {
                simd<int32_t, GROUPS * GROUP> experts, slots, tokens;
                repeat<GROUPS>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int G = value;
                    simd<int32_t, GROUP> pair(first + G * GROUP, 1);
                    simd<int32_t, GROUP> token = convert<int32_t>(simd<float, GROUP>((convert<float>(pair) + 0.5f) * slot_part));
                    simd<int32_t, GROUP> slot  = pair - token * s.n_slots;
                    simd<uint32_t, GROUP> at   = token * (uint32_t) s.stride + slot * (uint32_t) sizeof(int32_t);
                    tokens.template select<GROUP, 1>(G * GROUP)  = token;
                    slots.template select<GROUP, 1>(G * GROUP)   = slot;
                    experts.template select<GROUP, 1>(G * GROUP) = gather<int32_t, GROUP>(s.ids, at, simd_mask<GROUP>(pair < n_pairs), simd<int32_t, GROUP>(-1));
                });
                repeat<GROUPS>([&](auto value) SYCL_ESIMD_FUNCTION {
                    constexpr int AT = value * GROUP;
                    f(simd<int32_t, GROUP>(experts.template select<GROUP, 1>(AT)), simd<int32_t, GROUP>(slots.template select<GROUP, 1>(AT)), simd<int32_t, GROUP>(tokens.template select<GROUP, 1>(AT)));
                });
            }
        };

        int before = 0, mine = 0;
        for_groups([&](simd<int32_t, GROUP> experts, simd<int32_t, GROUP>, simd<int32_t, GROUP>) SYCL_ESIMD_FUNCTION {
            before += cbit(pack_mask(simd_mask<GROUP>((experts >= 0) & (experts < expert))));
            mine   += cbit(pack_mask(simd_mask<GROUP>(experts == expert)));
        });
        const int end = before + mine;

        if (mine > 0) {
            int place = before;
            for_groups([&](simd<int32_t, GROUP> experts, simd<int32_t, GROUP> slots, simd<int32_t, GROUP> tokens) SYCL_ESIMD_FUNCTION {
                const simd_mask<GROUP> is_mine = experts == expert;
                const uint32_t         bits    = pack_mask(is_mine);
                if (bits != 0) {
                    const simd<uint32_t, GROUP> lane(0, 1);
                    const simd<uint32_t, GROUP> in_front = cbit(simd<uint32_t, GROUP>(bits & ((1u << lane) - 1u)));
                    simd<int32_t, 2 * GROUP>    pairs;
                    pairs.template select<GROUP, 1>(0)     = slots;
                    pairs.template select<GROUP, 1>(GROUP) = tokens;
                    scatter<int32_t, 2 * GROUP, 2>(s.pairs + 2 * place, simd<uint32_t, GROUP>(in_front * (uint32_t) (2 * sizeof(int32_t))), pairs, is_mine);
                    place += cbit(bits);
                }
            });
        }

        // a place for each pair, or one place more for each expert than its pairs can fill
        const auto chunk_place = [&](int n_before, int expert) SYCL_ESIMD_FUNCTION { return s.n_chunks == n_pairs ? n_before : divide(n_before, s.max_chunk) + expert; };

        // the chunks of the next expert start behind the empty ones of this one
        const int last_place = expert + 1 < s.n_experts ? chunk_place(end, expert + 1) : s.n_chunks;
        for (int i = chunk_place(before, expert), first = before; i < last_place; ++i, first += s.max_chunk) {
            simd<int32_t, 3> chunk = 0;
            if (first < end) {
                chunk[0] = expert;
                chunk[1] = first;
                chunk[2] = first + s.max_chunk < end ? first + s.max_chunk : end;
            }
            block_store<int32_t, 3>(s.chunks + 3 * i, chunk);
        }
    });
}

}  // namespace ggml_sycl_xe2

#endif  // GGML_SYCL_EXPERT_SCHEDULE_KERNELS_HPP
