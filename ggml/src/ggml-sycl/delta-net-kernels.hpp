#ifndef GGML_SYCL_DELTA_NET_KERNELS_HPP
#define GGML_SYCL_DELTA_NET_KERNELS_HPP

// The core of a linear attention layer, a gated delta net with a state S for each head, for up to 8 tokens in one launch:
//
//   q, k, v     = silu(convolution of their projections over the last 4 tokens)
//   q, k        = q / rms(q) * unit, k / rms(k) * unit
//   beta, alpha = projections of the inputs of the layer
//   g           = exp(softplus(alpha + bias) * factor)
//   S           = g * S + sigmoid(beta) * (v - g * S k) k^T   for the pending tokens, then for the new ones
//   y           = S q * unit                                  for the new tokens
//   out         = weight * y / rms(y) * sigmoid(z)
//
// Drafted tokens stay pending until the next batch knows how many of them are right. S gets only the tokens that are.
//
// A work group has one head of v. Two heads use the same head of q and k, so two groups read the same history and the same pending keys. The group that reads them last stores the new ones there.

#include "dense-kernels.hpp"

#ifdef OUT
#undef OUT
#endif
#ifdef IN
#undef IN
#endif

namespace ggml_sycl_delta_net {

using namespace ggml_sycl_xe2;

static constexpr int DIM        = 128;                // of a head
static constexpr int MAX_TOKENS = 8;                  // new ones, and as many pending ones
static constexpr int WINDOW     = 3;                  // the tokens before a token that its convolution reads
static constexpr int TEAM       = 32;
static constexpr int ROWS       = DIM / TEAM;         // of S for a thread
static constexpr int CHANNELS   = 16;                 // of the convolution for a thread
static constexpr int SLICES     = DIM / CHANNELS;     // threads that convolve q, k or v
static constexpr int CONVOLVERS = 3 * SLICES;
static constexpr int PROJECTORS = TEAM - CONVOLVERS;  // the other threads compute beta and alpha, from INPUTS inputs each
static constexpr int INPUTS     = 256;

struct delta_net {
    int n_k_heads;  // of q and k, v has two times as many
    int n_tokens;

    // the channels are q of all heads, k of all heads, v of all heads
    const float *   x;             // [n_channels, n_tokens]
    size_t          x_stride;
    const float *   conv;          // [WINDOW + 1, n_channels]
    const float *   history;       // [n_channels, columns]
    const int32_t * window;        // the columns of the last WINDOW tokens in it
    float *         next_history;  // [n_channels, columns]: the window and the new tokens if these stay pending, or else the last WINDOW of these columns

    ggml_sycl_dense::q8_0_matrix  beta_alpha;  // [n_embd, 2 * n_heads]
    ggml_sycl_dense::token_inputs inputs;      // [n_embd, n_tokens]
    const float *                 alpha_bias;    // [n_heads]
    const float *                 alpha_factor;  // [n_heads]
    float                         eps;
    float                         unit;

    // the inputs of the pending tokens, `cell` picks the row of the sequence
    const int32_t * cell;
    const int32_t * n_replay;      // the number of them that S gets
    int             n_slots;       // up to MAX_TOKENS
    const float *   pending_k;     // [DIM, n_k_heads, n_slots, cells]
    const float *   pending_v;     // [DIM, n_heads, n_slots, cells]
    const float *   pending_gate;  // [n_heads, 2 * n_slots, cells]: log(g), then beta
    float *         next_k;        // the same for the new tokens, without cells
    float *         next_v;
    float *         next_gate;

    const float * state;       // [DIM, DIM, n_heads]
    float *       next_state;  // S after the pending tokens if the new ones stay pending, or else after all
    bool          keep;        // they do

    const float * weight;         // [DIM] or [DIM, n_heads]
    size_t        weight_stride;  // from head to head
    float         out_eps;
    const float * z;              // [DIM, n_heads, n_tokens]
    size_t        z_stride;       // from token to token
    float *       out;            // [DIM, n_heads, n_tokens]

    uint32_t * readers;  // [n_k_heads]: counts the groups that have read the inputs of a head of k, an even number between two launches
};

enum kind { Q, K, V };

// places in the local memory, in floats
struct local_memory {
    static constexpr int CHANNELS_AT = 0;                                       // [kind][token][DIM]
    static constexpr int SQUARES     = 3 * MAX_TOKENS * DIM;                    // of q and k: [kind][token][slice]
    static constexpr int BETA_ALPHA  = SQUARES + 2 * MAX_TOKENS * SLICES;       // [projector][beta, alpha][token]
    static constexpr int OUT         = BETA_ALPHA + PROJECTORS * 2 * MAX_TOKENS;  // the squares of y: [thread][token]
    static constexpr int ORDER       = OUT + TEAM * MAX_TOKENS;                 // the number of groups that have read before this one
    static constexpr int SIZE        = ORDER + 1;

    static int channel(int kind, int token, int i) { return CHANNELS_AT + (kind * MAX_TOKENS + token) * DIM + i; }
};

// CHANNELS channels of the last WINDOW tokens and of T new ones
template <int T> using channel_columns = simd<float, (WINDOW + T) * CHANNELS>;

template <int T> static ESIMD_INLINE void store_history(const delta_net & net, size_t channel, channel_columns<T> & columns) {
    const int skip = net.keep ? 0 : net.n_tokens;
#pragma unroll
    for (int c = 0; c < WINDOW + T; ++c) {
        if (c >= skip && c < WINDOW + net.n_tokens) {
            block_store<float, CHANNELS>(net.next_history + (size_t) (c - skip) * 4 * net.n_k_heads * DIM + channel, columns.template select<CHANNELS, 1>(c * CHANNELS));
        }
    }
}

// a slice of q, k or v for the team
template <int T> static ESIMD_INLINE void convolve(const delta_net & net, size_t channel, int kind, int slice, channel_columns<T> & columns) {
    simd<float, (WINDOW + 1) * CHANNELS> weights = load<float, (WINDOW + 1) * CHANNELS>(net.conv + channel * (WINDOW + 1));
    simd<int32_t, WINDOW>                window  = 0;
    window.template select<2, 1>(0) = block_load<int32_t, 2>(net.window);
    window.template select<1, 1>(2) = block_load<int32_t, 1>(net.window + 2);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        columns.template select<CHANNELS, 1>((WINDOW + t) * CHANNELS) = block_load<float, CHANNELS>(net.x + (t < net.n_tokens ? t : net.n_tokens - 1) * net.x_stride + channel);
    }
#pragma unroll
    for (int c = 0; c < WINDOW; ++c) {
        columns.template select<CHANNELS, 1>(c * CHANNELS) = block_load<float, CHANNELS>(net.history + (size_t) (int32_t) window[c] * 4 * net.n_k_heads * DIM + channel);
    }

    simd<float, T * CHANNELS> y = 0.0f;
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int c = 0; c <= WINDOW; ++c) {
            y.template select<CHANNELS, 1>(t * CHANNELS) += columns.template select<CHANNELS, 1>((t + c) * CHANNELS) * weights.template select<CHANNELS, WINDOW + 1>(c);
        }
    }
    y *= sigmoid<T * CHANNELS>(y);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        simd<float, CHANNELS> of_token = y.template select<CHANNELS, 1>(t * CHANNELS);
        slm_block_store<float, CHANNELS>(local_memory::channel(kind, t, slice * CHANNELS) * sizeof(float), of_token);
        if (kind != V) {
            simd<float, 1> squares = reduce<float>(simd<float, CHANNELS>(of_token * of_token), std::plus<>());
            slm_block_store<float, 1>((local_memory::SQUARES + (kind * MAX_TOKENS + t) * SLICES + slice) * sizeof(float), squares);
        }
    }
}

// a part of beta and alpha for the team
template <int T> static ESIMD_INLINE void project(const delta_net & net, int head, int projector) {
    using namespace ggml_sycl_dense;
    constexpr int                        STAGE = 128, COLUMNS = 32;
    matrix_rows<q8_0_matrix, 2, INPUTS, STAGE> rows(net.beta_alpha, head, projector * INPUTS, 2 * net.n_k_heads);
    token_columns<T, COLUMNS>            columns(net.inputs, projector * INPUTS);
    simd<float, 2 * T * 16>              sums = 0.0f;
    dot_rows<2, T, INPUTS, STAGE, COLUMNS>(rows, columns, sums);
    simd<float, 2 * T>          y    = sum_neighbours<2 * T, 16>(sums);
    simd<float, 2 * MAX_TOKENS> part = 0.0f;
    part.template select<T, 1>(0)          = y.template select<T, 1>(0);
    part.template select<T, 1>(MAX_TOKENS) = y.template select<T, 1>(T);
    slm_block_store<float, 2 * MAX_TOKENS>((local_memory::BETA_ALPHA + projector * 2 * MAX_TOKENS) * sizeof(float), part);
}

// s . x for each row
template <int COUNT> static ESIMD_INLINE simd<float, COUNT * ROWS> rows_dot(simd<float, ROWS * DIM> & s, simd<float, COUNT * DIM> & x) {
    simd<float, COUNT * ROWS * 16> sums = 0.0f;
#pragma unroll
    for (int i = 0; i < DIM; i += 16) {
#pragma unroll
        for (int c = 0; c < COUNT; ++c) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                sums.template select<16, 1>((c * ROWS + r) * 16) += s.template select<16, 1>(r * DIM + i) * x.template select<16, 1>(c * DIM + i);
            }
        }
    }
    return sum_neighbours<COUNT * ROWS, 16>(sums);
}

// s = g * s + delta k^T, x starts with k
template <int N> static ESIMD_INLINE void update(simd<float, ROWS * DIM> & s, simd<float, N> & x, simd<float, ROWS> delta, float g) {
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
#pragma unroll
        for (int i = 0; i < DIM; i += 16) {
            s.template select<16, 1>(r * DIM + i) = s.template select<16, 1>(r * DIM + i) * g + x.template select<16, 1>(i) * (float) delta[r];
        }
    }
}

static ESIMD_INLINE void store_state(const delta_net & net, size_t first_row, simd<float, ROWS * DIM> & s) {
#pragma unroll
    for (int i = 0; i < ROWS * DIM; i += 64) {
        block_store<float, 64>(net.next_state + first_row * DIM + i, s.template select<64, 1>(i));
    }
}

template <int T> static sycl::event launch_delta_net(sycl::queue & queue, const delta_net & net) {
    GGML_ASSERT(net.beta_alpha.n_inputs == PROJECTORS * INPUTS);
    return launch<256>(queue, sycl::nd_range<1>(2 * net.n_k_heads * TEAM, TEAM), [=](sycl::nd_item<1> it) SYCL_ESIMD_FUNCTION {
        using local = local_memory;
        slm_init<local::SIZE * sizeof(float)>();
        const int    head = it.get_group(0), member = it.get_local_id(0);
        const int    n_heads = 2 * net.n_k_heads, k_head = head % net.n_k_heads;
        const int    n_stored  = net.n_tokens < net.n_slots ? net.n_tokens : net.n_slots;
        const size_t first_row = (size_t) head * DIM + member * ROWS;

        simd<float, ROWS * DIM> s        = load<float, ROWS * DIM>(net.state + first_row * DIM);
        simd<int32_t, 1>        cell     = block_load<int32_t, 1>(net.cell);
        simd<int32_t, 1>        n_replay = block_load<int32_t, 1>(net.n_replay);

        const int          kind = member / SLICES, slice = member % SLICES;
        const size_t       channel = (size_t) (kind * net.n_k_heads + (kind == V ? head : k_head)) * DIM + slice * CHANNELS;
        channel_columns<T> columns;
        if (member < CONVOLVERS) {
            convolve<T>(net, channel, kind, slice, columns);
            if (kind == V) {
                store_history<T>(net, channel, columns);
            }
        } else {
            project<T>(net, head, member - CONVOLVERS);
        }

        const int n_old = n_replay[0];
        if (n_old > 0) {
            const size_t               at        = (size_t) (int32_t) cell[0] * net.n_slots * n_heads;
            const int                  last_slot = net.n_slots - 1;
            simd<uint32_t, MAX_TOKENS> slots(0, 1);
            simd<uint32_t, MAX_TOKENS> offsets = min<uint32_t>(slots, simd<uint32_t, MAX_TOKENS>(last_slot)) * (uint32_t) (n_heads * sizeof(float));
            simd<float, MAX_TOKENS>    log_g   = gather<float, MAX_TOKENS>(net.pending_gate + 2 * at + head, offsets);
            simd<float, MAX_TOKENS>    beta    = gather<float, MAX_TOKENS>(net.pending_gate + 2 * at + head + net.n_slots * n_heads, offsets);
            simd<float, MAX_TOKENS>    g       = exp2(simd<float, MAX_TOKENS>(log_g * LOG2_E));

            simd<float, MAX_TOKENS * ROWS> v;
#pragma unroll
            for (int i = 0; i < MAX_TOKENS; ++i) {
                v.template select<ROWS, 1>(i * ROWS) = block_load<float, ROWS>(net.pending_v + at * DIM + (size_t) (i < last_slot ? i : last_slot) * n_heads * DIM + first_row);
            }
            const float *    old_k = net.pending_k + at / 2 * DIM + k_head * DIM;
            simd<float, DIM> k[2];
            k[0] = load<float, DIM>(old_k);
            repeat<MAX_TOKENS>([&](auto value) SYCL_ESIMD_FUNCTION {
                constexpr int I = value;
                if (I < n_old) {
                    if (I < last_slot) {
                        k[(I + 1) % 2] = load<float, DIM>(old_k + (size_t) (I + 1) * net.n_k_heads * DIM);
                    }
                    simd<float, ROWS> delta = (v.template select<ROWS, 1>(I * ROWS) - rows_dot<1>(s, k[I % 2]) * (float) g[I]) * (float) beta[I];
                    update(s, k[I % 2], delta, g[I]);
                }
            });
        }
        if (net.keep) {
            store_state(net, first_row, s);
        }

        // the inputs of the new tokens that come from the global memory
        simd<float, 1>        bias = block_load<float, 1>(net.alpha_bias + head), factor = block_load<float, 1>(net.alpha_factor + head);
        simd<float, ROWS>     weight = block_load<float, ROWS>(net.weight + head * net.weight_stride + member * ROWS);
        simd<float, T * ROWS> z;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            z.template select<ROWS, 1>(t * ROWS) = block_load<float, ROWS>(net.z + (t < net.n_tokens ? t : net.n_tokens - 1) * net.z_stride + first_row);
        }

        // A barrier does not wait for loads from the global memory. This store does: s needs all pending keys.
        slm_block_store<float, 1>((local::OUT + member) * sizeof(float), s.template select<1, 1>(0));
        barrier();

        // the team has read all that it shares with the other group of the head
        if (member == 0) {
            simd<uint32_t, 1> before = atomic_update<atomic_op::inc, uint32_t, 1>(net.readers + k_head, simd<uint32_t, 1>(0));
            slm_block_store<uint32_t, 1>(local::ORDER * sizeof(float), before);
        }

        simd<float, 2 * MAX_TOKENS> scale = rsqrt(simd<float, 2 * MAX_TOKENS>(sum_neighbours<2 * MAX_TOKENS, SLICES>(load_slm<2 * MAX_TOKENS * SLICES>(local::SQUARES)) * (1.0f / DIM) + net.eps)) * net.unit;
        simd<float, 2 * MAX_TOKENS> beta_alpha = sum_rows<PROJECTORS, 2 * MAX_TOKENS>(load_slm<PROJECTORS * 2 * MAX_TOKENS>(local::BETA_ALPHA));
        simd<float, MAX_TOKENS>     beta       = sigmoid<MAX_TOKENS>(beta_alpha.template select<MAX_TOKENS, 1>(0));
        simd<float, MAX_TOKENS>     log_g      = softplus<MAX_TOKENS>(beta_alpha.template select<MAX_TOKENS, 1>(MAX_TOKENS) + (float) bias[0]) * (float) factor[0];
        simd<float, MAX_TOKENS>     g          = exp2(simd<float, MAX_TOKENS>(log_g * LOG2_E));

        simd<float, T * ROWS> y;
        simd<float, 2 * DIM>  kq[2];
        const auto            read = [&](simd<float, 2 * DIM> & to, int token) SYCL_ESIMD_FUNCTION {
            to.template select<DIM, 1>(0)   = load_slm<DIM>(local::channel(K, token, 0));
            to.template select<DIM, 1>(DIM) = load_slm<DIM>(local::channel(Q, token, 0));
        };
        read(kq[0], 0);
        repeat<T>([&](auto value) SYCL_ESIMD_FUNCTION {
            constexpr int I = value;
            if (I < net.n_tokens) {
                if (I + 1 < T) {
                    read(kq[(I + 1) % 2], I + 1);
                }
                simd<float, ROWS>      v    = slm_block_load<float, ROWS>(local::channel(V, I, member * ROWS) * sizeof(float));
                simd<float, 2 * DIM> & both = kq[I % 2];
                both.template select<DIM, 1>(0) *= (float) scale[MAX_TOKENS + I];
                both.template select<DIM, 1>(DIM) *= (float) scale[I];

                // S q with the new S, without a second pass over it
                simd<float, 2 * ROWS> dots    = rows_dot<2>(s, both);
                simd<float, ROWS>     delta   = (v - dots.template select<ROWS, 1>(0) * (float) g[I]) * (float) beta[I];
                const float           k_dot_q = reduce<float>(simd<float, DIM>(both.template select<DIM, 1>(0) * both.template select<DIM, 1>(DIM)), std::plus<>());
                y.template select<ROWS, 1>(I * ROWS) = dots.template select<ROWS, 1>(ROWS) * (float) g[I] + delta * k_dot_q;
                update(s, both, delta, g[I]);
                if (I < n_stored) {
                    block_store<float, ROWS>(net.next_v + (size_t) I * n_heads * DIM + first_row, v);
                }
            }
        });
        if (!net.keep) {
            store_state(net, first_row, s);
        }
        if (member < n_stored) {
            simd<uint32_t, 2> offsets(0, (uint32_t) (net.n_slots * n_heads * sizeof(float)));
            simd<float, 2>    gate;
            gate[0] = (float) log_g[member];
            gate[1] = (float) beta[member];
            scatter<float, 2>(net.next_gate + member * n_heads + head, offsets, gate);
        }
        y *= net.unit;

        simd<float, MAX_TOKENS> squares = 0.0f;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            simd<float, ROWS> of_rows = y.template select<ROWS, 1>(t * ROWS);
            squares[t]                = reduce<float>(simd<float, ROWS>(of_rows * of_rows), std::plus<>());
        }
        slm_block_store<float, MAX_TOKENS>((local::OUT + member * MAX_TOKENS) * sizeof(float), squares);
        barrier();
        simd<float, MAX_TOKENS> sum       = sum_rows<TEAM, MAX_TOKENS>(load_slm<TEAM * MAX_TOKENS>(local::OUT));
        simd<float, MAX_TOKENS> out_scale = rsqrt(simd<float, MAX_TOKENS>(sum * (1.0f / DIM) + net.out_eps));
        z                                 = sigmoid<T * ROWS>(z);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < net.n_tokens) {
                simd<float, ROWS> of_rows = y.template select<ROWS, 1>(t * ROWS) * (float) out_scale[t] * weight * z.template select<ROWS, 1>(t * ROWS);
                block_store<float, ROWS>(net.out + (size_t) t * n_heads * DIM + first_row, of_rows);
            }
        }

        simd<uint32_t, 1> before = slm_block_load<uint32_t, 1>(local::ORDER * sizeof(float));
        if (before[0] % 2 == 1) {
            if (member < 2 * SLICES) {
                store_history<T>(net, channel, columns);
            }
            if (member < n_stored) {
                simd<float, DIM> k = load_slm<DIM>(local::channel(K, member, 0)) * (float) scale[MAX_TOKENS + member];
                block_store<float, 64>(net.next_k + (size_t) (member * net.n_k_heads + k_head) * DIM, k.template select<64, 1>(0));
                block_store<float, 64>(net.next_k + (size_t) (member * net.n_k_heads + k_head) * DIM + 64, k.template select<64, 1>(64));
            }
        }
    });
}

}  // namespace ggml_sycl_delta_net

#endif  // GGML_SYCL_DELTA_NET_KERNELS_HPP
