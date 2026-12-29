#ifndef GGML_SYCL_XE2_HPP
#define GGML_SYCL_XE2_HPP

// Building blocks of the ESIMD kernels for Xe2: loops with constant indices, block loads, launches.

#include "xmx-compat.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <utility>

namespace ggml_sycl_xe2 {

using namespace sycl::ext::intel::esimd;

template <typename F, int... I> static ESIMD_INLINE void repeat(F && f, std::integer_sequence<int, I...>) {
    (f(std::integral_constant<int, I>{}), ...);
}

// f(0) ... f(N - 1) with integral constants: an index that picks registers must be known at compile time
template <int N, typename F> static ESIMD_INLINE void repeat(F && f) {
    repeat(f, std::make_integer_sequence<int, N>{});
}

// f(n) with n from 1 to MAX as an integral constant. The code for small numbers comes first in the kernel.
template <int MAX, int N = 1, typename F> static ESIMD_INLINE void with_constant(int n, const F & f) {
    if constexpr (N == MAX) {
        f(std::integral_constant<int, N>{});
    } else {
        if (n == N) {
            f(std::integral_constant<int, N>{});
        } else {
            with_constant<MAX, N + 1>(n, f);
        }
    }
}

// The entry of a list that has share i, i becomes the index within the entry. Unused entries at the end have no shares.
// Every access to the list has a constant index: with other ones each thread copies all arguments of the kernel to its private memory, which takes longer than a small launch.
template <int MAX, typename T> static ESIMD_INLINE T take_share(const T (&list)[MAX], int & i) {
    constexpr int WORDS = sizeof(T) / sizeof(uint64_t);
    static_assert(sizeof(T) % sizeof(uint64_t) == 0);
    simd<int, MAX> first;
    int            n_shares = 0;
    repeat<MAX>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int E = value;
        first[E] = n_shares;
        n_shares += list[E].n_shares();
    });
    const int entry = cbit(pack_mask(simd_mask<MAX>(first <= i))) - 1;
    i -= first[entry];

    T mine;
    repeat<WORDS>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int       WORD = value;
        simd<uint64_t, MAX> words;
        repeat<MAX>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int E = value;
            words[E] = reinterpret_cast<const uint64_t *>(&list[E])[WORD];
        });
        reinterpret_cast<uint64_t *>(&mine)[WORD] = words[entry];
    });
    return mine;
}

// a / b for 0 <= a < 2^20 and 0 < b < 2^20. The GPU has no division of integers, the compiler calls a function for it.
static ESIMD_INLINE int divide(int a, int b) {
    return (int) ((a + 0.5f) / b);
}

// WORDS 4-byte words for v, from word `at` on. Messages of up to 512 bytes, the big ones need 8-byte alignment.
template <int WORDS, int N, typename Props> static ESIMD_INLINE void load_words(simd<uint32_t, N> & v, int at, const void * from, Props props) {
    const uint32_t * p = static_cast<const uint32_t *>(from);
    if constexpr (WORDS >= 128) {
        simd<uint64_t, 64> part         = block_load<uint64_t, 64>(reinterpret_cast<const uint64_t *>(p), props);
        v.template select<128, 1>(at) = part.template bit_cast_view<uint32_t>();
        load_words<WORDS - 128>(v, at + 128, p + 128, props);
    } else if constexpr (WORDS > 0) {
        constexpr int SIZE = WORDS >= 64 ? 64 : WORDS >= 32 ? 32 : WORDS >= 16 ? 16 : WORDS >= 8 ? 8 : WORDS >= 4 ? 4 : WORDS;
        v.template select<SIZE, 1>(at) = block_load<uint32_t, SIZE>(p, props);
        load_words<WORDS - SIZE>(v, at + SIZE, p + SIZE, props);
    }
}

template <typename T, int N, typename Props> static ESIMD_INLINE simd<T, N> load(const void * from, Props props) {
    simd<uint32_t, N * sizeof(T) / 4> v;
    load_words<N * sizeof(T) / 4>(v, 0, from, props);
    return v.template bit_cast_view<T>();
}

template <typename T, int N> static ESIMD_INLINE simd<T, N> load(const void * from) {
    return load<T, N>(from, properties{ alignment<8> });
}

template <typename T> static ESIMD_INLINE T load_one(const T * from) {
    simd<T, 1> v = block_load<T, 1>(from);
    return v[0];
}

// N values with a fixed distance in one message, `other` from value n on
template <int N, typename T> static ESIMD_INLINE simd<T, N> load_some(const T * from, int first, int distance, int n, T other) {
    simd<uint32_t, N> i(0, 1);
    return gather<T, N>(from, simd<uint32_t, N>((i * distance + first) * sizeof(T)), simd_mask<N>(i < (uint32_t) n), simd<T, N>(other));
}

// weights are used once, they stay out of L1
template <int WORDS> static ESIMD_INLINE simd<uint32_t, WORDS> load_weights(const void * from) {
    return load<uint32_t, WORDS>(from, properties{ cache_hint_L1<cache_hint::uncached>, cache_hint_L2<cache_hint::cached>, alignment<8> });
}

// N values of 4 bytes from the local memory, `at` values behind its start
template <int N, typename T = float> static ESIMD_INLINE simd<T, N> load_slm(int at) {
    simd<T, N> v;
    repeat<N / 64>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int I = value;
        v.template select<64, 1>(I * 64) = slm_block_load<T, 64>((at + I * 64) * sizeof(T));
    });
    if constexpr (N % 64 != 0) {
        v.template select<N % 64, 1>(N / 64 * 64) = slm_block_load<T, N % 64>((at + N / 64 * 64) * sizeof(T));
    }
    return v;
}

template <int N, typename T = float> static ESIMD_INLINE void store_slm(int at, simd<T, N> v) {
    repeat<N / 64>([&](auto value) SYCL_ESIMD_FUNCTION {
        constexpr int I = value;
        slm_block_store<T, 64>((at + I * 64) * sizeof(T), v.template select<64, 1>(I * 64));
    });
    if constexpr (N % 64 != 0) {
        slm_block_store<T, N % 64>((at + N / 64 * 64) * sizeof(T), v.template select<N % 64, 1>(N / 64 * 64));
    }
}

// the sums over SIZE neighbours, SIZE is a power of 2
template <int COUNT, int SIZE, typename T = float> static ESIMD_INLINE simd<T, COUNT> sum_neighbours(simd<T, COUNT * SIZE> v) {
    if constexpr (SIZE == 1) {
        return v;
    } else if constexpr (COUNT * SIZE == 2) {
        return v.template select<1, 1>(0) + v.template select<1, 1>(1);
    } else {
        constexpr int HALF = COUNT * SIZE / 2;
        return sum_neighbours<COUNT, SIZE / 2, T>(simd<T, HALF>(v.template select<HALF, 2>(0) + v.template select<HALF, 2>(1)));
    }
}

// the maxima of SIZE neighbours, SIZE is a power of 2
template <int COUNT, int SIZE, typename T = float> static ESIMD_INLINE simd<T, COUNT> max_neighbours(simd<T, COUNT * SIZE> v) {
    if constexpr (SIZE == 1) {
        return v;
    } else if constexpr (COUNT * SIZE == 2) {
        return max<T>(simd<T, 1>(v.template select<1, 1>(0)), simd<T, 1>(v.template select<1, 1>(1)));
    } else {
        constexpr int HALF = COUNT * SIZE / 2;
        return max_neighbours<COUNT, SIZE / 2, T>(max<T>(simd<T, HALF>(v.template select<HALF, 2>(0)), simd<T, HALF>(v.template select<HALF, 2>(1))));
    }
}

// the sum of COUNT rows of N values, COUNT is a power of 2
template <int COUNT, int N, typename T = float> static ESIMD_INLINE simd<T, N> sum_rows(simd<T, COUNT * N> v) {
    if constexpr (COUNT == 1) {
        return v;
    } else {
        constexpr int HALF = COUNT * N / 2;
        return sum_rows<COUNT / 2, N, T>(simd<T, HALF>(v.template select<HALF, 1>(0) + v.template select<HALF, 1>(HALF)));
    }
}

// the maxima of COUNT rows of N values, COUNT is a power of 2
template <int COUNT, int N, typename T = float> static ESIMD_INLINE simd<T, N> max_rows(simd<T, COUNT * N> v) {
    if constexpr (COUNT == 1) {
        return v;
    } else {
        constexpr int HALF = COUNT * N / 2;
        return max_rows<COUNT / 2, N, T>(max<T>(simd<T, HALF>(v.template select<HALF, 1>(0)), simd<T, HALF>(v.template select<HALF, 1>(HALF))));
    }
}

static constexpr float LOG2_E = 1.44269504088896341f;
static constexpr float LN_2   = 0.693147180559945309f;

template <int N> static ESIMD_INLINE simd<float, N> sigmoid(simd<float, N> x) {
    return 1.0f / (1.0f + exp2(simd<float, N>(x * -LOG2_E)));
}

// log(1 + exp(x))
template <int N> static ESIMD_INLINE simd<float, N> softplus(simd<float, N> x) {
    simd<float, N> small_part = log2(simd<float, N>(1.0f + exp2(simd<float, N>(abs<float>(x) * -LOG2_E)))) * LN_2;
    return small_part + max<float>(x, simd<float, N>(0.0f));
}

// The Hadamard transform of each block of `size` values, a power of 2. Every step takes the lowest bit of the index and puts it on top, so after all bits the values are in their order again.
template <int N> static ESIMD_INLINE void hadamard(simd<float, N> & v, int size) {
    for (int step = 1; step < N; step *= 2) {
        simd<float, N / 2> even = v.template select<N / 2, 2>(0), odd = v.template select<N / 2, 2>(1);
        if (step < size) {
            v.template select<N / 2, 1>(0)     = even + odd;
            v.template select<N / 2, 1>(N / 2) = even - odd;
        } else {
            v.template select<N / 2, 1>(0)     = even;
            v.template select<N / 2, 1>(N / 2) = odd;
        }
    }
    v *= (float) rsqrt(simd<float, 1>((float) size))[0];
}

// rows [n_inputs, n_tokens]
struct token_inputs {
    const float * data;
    size_t        stride;  // floats from token to token
    int           n_tokens;
};

// An ESIMD kernel with up to GRF registers for each thread. The ahead-of-time compiler ignores the property grf_size of these kernels.
template <int GRF, int DIMS, typename F> struct esimd_kernel {
    F body;

    void operator()(sycl::nd_item<DIMS> it) const SYCL_ESIMD_KERNEL { body(it); }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
#if defined(SYCL_EXT_INTEL_MAXIMUM_REGISTERS)
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::maximum_registers<GRF> };
#elif defined(SYCL_EXT_INTEL_GRF_SIZE)
        return sycl::ext::oneapi::experimental::properties{ sycl::ext::intel::experimental::grf_size<GRF> };
#else
        return sycl::ext::oneapi::experimental::properties{};
#endif
    }
};

template <int GRF, int DIMS, typename F> static sycl::event launch(sycl::queue & q, const sycl::nd_range<DIMS> & range, const F & body) {
    return q.parallel_for(range, esimd_kernel<GRF, DIMS, F>{ body });
}

// one thread for each index
template <int GRF, int DIMS, typename F> static sycl::event launch(sycl::queue & q, const sycl::range<DIMS> & range, const F & body) {
    sycl::range<DIMS> one = range;
    for (int i = 0; i < DIMS; ++i) {
        one[i] = 1;
    }
    return launch<GRF>(q, sycl::nd_range<DIMS>(range, one), body);
}

}  // namespace ggml_sycl_xe2

#endif  // GGML_SYCL_XE2_HPP
