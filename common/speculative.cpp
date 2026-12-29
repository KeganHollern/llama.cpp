#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"

#include "../src/llama-ext.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE}
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    virtual bool process(const common_batch & batch) = 0;

    virtual bool process_rows(llama_seq_id /*seq_id*/, const std::vector<int32_t> & /*rows*/, const std::vector<llama_pos> & /*positions*/) {
        return true;
    }

    virtual void draft(common_speculative_draft_params_vec & dparams) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    virtual void flush(llama_seq_id /*seq_id*/) {}

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // >0 when the impl only depends on the last `swa_bound` prompt positions, -1 when process() is a no-op (0 = unbounded).
    virtual int32_t get_swa_bound() const { return 0; }
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            const auto * outputs = llama_get_sampling_outputs(ctx_dft);
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample_from_outputs(smpl, outputs, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((params.n_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                if (this->params.p_min <= 0.0f) {
                    llama_sampler_chain_add(chain, llama_sampler_init_greedy());
                } else {
                    llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));
                }

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            const auto * outputs = llama_get_sampling_outputs(ctx_dft);
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                llama_token id = LLAMA_TOKEN_NULL;
                const float * prenorm = nullptr;

                if (backend_chains[seq_id] != nullptr && params.p_min <= 0.0f) {
                    id = llama_get_sampled_token_ith(ctx_dft, i_batch);
                    prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                    ++i_batch;
                } else {
                    auto * smpl = smpls[seq_id].get();

                    common_sampler_sample_from_outputs(smpl, outputs, i_batch, true);
                    // pre-norm hidden state of this position becomes g_embd for the next step
                    prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                    ++i_batch;

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    id = cur_p->data[0].id;

                    // only collect very high-confidence draft tokens
                    // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                    if (cur_p->data[0].p < params.p_min) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }

                    common_sampler_accept(smpl, id, true);
                }

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (params.n_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_chunk, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // when positive, use SWA Bounded Replay
    // ref: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf
    int32_t swa_bound = 0;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f\n", __func__, this->params.n_max, this->params.n_min, this->params.p_min);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_swa_dft = llama_model_n_swa(model_dft);

        {
            const bool is_all_swa_dflash =
                (this->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH ||
                 this->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) &&
                llama_model_n_layer(model_dft) > 0 &&
                llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft);
            const bool is_swa_bounded = n_swa_dft > 1 &&
                (is_all_swa_dflash || llama_model_meta_val_str(model_dft, "dflash.hyper_connection.count", nullptr, 0) >= 0);
            if (is_swa_bounded) {
                GGML_ASSERT(llama_model_n_layer(model_dft) > 0 && llama_model_n_layer(model_dft) == llama_model_n_layer_swa(model_dft));
                swa_bound = n_swa_dft - 1 + (int32_t) llama_n_rs_seq(ctx_tgt);
                LOG_INF("%s: DFlash SWA-bounded prefill skip enabled (swa_bound=%d)\n", __func__, swa_bound);
            }
        }

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }

        // Honor dflash.target_feature_tap when present (#33695); preserve Qwen4-35B-A3B attn_mix default when absent
        {
            char tap[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.target_feature_tap", tap, sizeof(tap)) >= 0) {
                if (std::strcmp(tap, "layer_input") == 0) {
                    llama_set_embeddings_layer_inp_attn(ctx_tgt, false);
                } else if (std::strcmp(tap, "attn_input") == 0) {
                    if (!llama_set_embeddings_layer_inp_attn(ctx_tgt, true)) {
                        throw std::runtime_error("DFlash: the draft reads the attention input, which this target does not expose");
                    }
                } else {
                    throw std::runtime_error(std::string("DFlash: unknown target_feature_tap: ") + tap);
                }
            }
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual bool needs_per_seq_inject() const { return false; }
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    int32_t get_swa_bound() const override { return swa_bound; }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        static const bool batch_inject_multi = []() {
            const char * e = std::getenv("LLAMA_DFLASH_BATCH_INJECT");
            return !e || std::atoi(e) != 0;
        }();

        // Fast path for ordinary DFlash/DFlash2 with device features: pack all active sequences
        // into combined ubatch-sized llama_process(ctx_dft) calls instead of one call per sequence.
        if (batch_inject_multi && use_dev_features && !needs_per_seq_inject()) {
            struct inject_item {
                int32_t      row;
                llama_pos    pos;
                llama_seq_id seq_id;
            };
            std::vector<inject_item> items;
            items.reserve((size_t) n_tokens);

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
                if (has_embeddings && n_rows > 1 && pos_pinned) {
                    continue;
                }
                int32_t k_start = i_batch_beg[seq_id];
                if (swa_bound > 0) {
                    const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                    k_start = i_batch_end[seq_id] + 1;
                    while (k_start > i_batch_beg[seq_id] &&
                           (int64_t) pos_max - (int64_t) batch_in.tokens[k_start - 1].pos[0] < swa_bound) {
                        --k_start;
                    }
                }
                if (k_start <= i_batch_end[seq_id]) {
                    const llama_pos first_p     = batch_in.tokens[k_start].pos[0];
                    const llama_pos pos_max_dft = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                    if (pos_max_dft >= 0 && first_p != pos_max_dft + 1) {
                        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                    }
                    for (int32_t k = k_start; k <= i_batch_end[seq_id]; ++k) {
                        if (batch_in.tokens[k].seq_id == seq_id) {
                            items.push_back({ k, batch_in.tokens[k].pos[0], seq_id });
                        }
                    }
                }
            }

            for (size_t offset = 0; offset < items.size(); offset += (size_t) n_ubatch) {
                const size_t n_chunk = std::min((size_t) n_ubatch, items.size() - offset);
                batch_inject.clear();
                for (size_t i = 0; i < n_chunk; ++i) {
                    const auto & it = items[offset + i];
                    const llama_pos pos_arr[4] = { it.pos, it.pos, it.pos, 0 };
                    batch_inject.add_embd_row(it.row, pos_arr, it.seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: batched llama_process(ctx_dft) failed rc=%d (n_tokens=%zu, offset=%zu)\n",
                            __func__, rc, n_chunk, offset);
                    return false;
                }
            }
            return true;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            int32_t start_offset = 0;
            if (swa_bound > 0) {
                const llama_pos pos_max = batch_in.tokens[i_batch_end[seq_id]].pos[0];
                start_offset = n_rows;
                while (start_offset > 0 &&
                        (int64_t) pos_max - (int64_t) batch_in.tokens[i_batch_beg[seq_id] + start_offset - 1].pos[0] < swa_bound) {
                    --start_offset;
                }
            }
            // If an SWA skip or a skipped M-RoPE image chunk created a position gap in ctx_dft,
            // reset this sequence's windowed draft KV so llama_kv_cache accepts the new positions.
            if (start_offset < n_rows) {
                const llama_pos p_first = batch_in.tokens[i_batch_beg[seq_id] + start_offset].pos[0];
                const llama_pos p_last  = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (p_last >= 0 && p_first != p_last + 1) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
                }
            }
            for (int32_t offset = start_offset; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const float * src = layer + (size_t) (i_batch_beg[seq_id] + offset + i) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    bool process_rows(llama_seq_id seq_id, const std::vector<int32_t> & rows, const std::vector<llama_pos> & positions) override {
        if (rows.empty()) {
            return true;
        }
        GGML_ASSERT(rows.size() == positions.size());
        auto & ctx_dft = params.ctx_dft;
        auto & ctx_tgt = params.ctx_tgt;
        const int32_t n_ubatch = llama_n_ubatch(ctx_dft);

        const llama_pos p_last = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (p_last >= 0 && positions[0] != p_last + 1) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, -1, -1);
        }

        for (size_t offset = 0; offset < rows.size(); offset += (size_t) n_ubatch) {
            const int32_t n_chunk = (int32_t) std::min<size_t>((size_t) n_ubatch, rows.size() - offset);
            if (use_dev_features) {
                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = positions[offset + i];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd_row(rows[offset + i], pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: process_rows llama_process(ctx_dft) failed rc=%d (n_tokens=%d)\n", __func__, rc, n_chunk);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
                continue;
            }

            features_buf.resize((size_t) n_chunk * n_embd_enc);
            for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                if (!layer) {
                    GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                }
                for (int32_t i = 0; i < n_chunk; ++i) {
                    float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                    const float * src = layer + (size_t) rows[offset + i] * n_embd_tgt;
                    std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                }
            }
            batch_inject.clear();
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos p = positions[offset + i];
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
            }
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
            if (rc != 0) {
                LOG_ERR("%s: process_rows llama_process(ctx_dft) failed rc=%d (n_tokens=%d)\n", __func__, rc, n_chunk);
                return false;
            }
            store_context_features(seq_id, n_chunk);
        }
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const auto * outputs = llama_get_sampling_outputs(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                common_sampler_sample_from_outputs(smpl, outputs, beg + i, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                if (cur_p->data[0].p < params.p_min) {
                    break;
                }

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ !has_markov_context,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
    }

protected:
    bool needs_per_seq_inject() const override { return has_markov_context; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);
        std::vector<bool>    use_draws  (n_seq,  false);

        block_state.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id]   = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            use_draws[seq_id] = has_markov_context && (sampled[seq_id] || dp.temp <= 0.0f);
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // all blocks share one decode: a block that does not fit in the draft context fails every sequence's draft
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            const bool any_needs_raw = has_markov_context && [&]() {
                for (llama_seq_id s2 = 0; s2 < (llama_seq_id) n_seq; ++s2) {
                    if (!dparams[s2].drafting) {
                        continue;
                    }
                    const bool samp2 = params.probabilistic && dparams[s2].result_q && dparams[s2].temp > 0.0f;
                    if (!samp2 && dparams[s2].temp > 0.0f) {
                        return true;
                    }
                }
                return false;
            }();
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const bool need_logit = !use_draws[seq_id] || any_needs_raw || (sampled[seq_id] && i == 0);
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, need_logit);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        const auto * outputs = llama_get_sampling_outputs(ctx_dft);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto * smpl = smpls[seq_id].get();

            auto & result = *dp.result;

            // bonus-anchor drafts read the mask positions only, like DFlash
            const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

            if (use_draws[seq_id]) {
                // the tokens the graph drew (and the distribution q when sampled)
                const float * draws = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                    if (sampled[seq_id]) {
                        const int32_t n_cand = (int32_t) row[1];

                        auto & q = dp.result_q->emplace_back();
                        q.reserve(n_cand);
                        for (int32_t k = 0; k < n_cand; ++k) {
                            const float p = row[2 + n_cand + k];
                            q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                        }
                    }
                    result.push_back((llama_token) row[0]);
                }
                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                    if (sampled[seq_id]) {
                        dp.result_q->clear();
                    }
                }
                continue;
            }

            // DSpark: read from the first draft slot, truncate below the confidence threshold
            const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
            for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                const int32_t idx = beg + i;

                if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                    break;
                }

                common_sampler_sample_from_outputs(smpl, outputs, idx, true);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                common_sampler_accept(smpl, id, true);

                result.push_back(id);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

static int32_t common_dflash2_multi_cap(int32_t n_drafting, int32_t n_max) {
    if (n_drafting < 2) {
        return n_max;
    }
    static const int env_cap = []() {
        const char * e = std::getenv("LLAMA_DFLASH2_MULTI_MAX");
        return e ? std::atoi(e) : 0;
    }();
    if (env_cap > 0) {
        return std::min(n_max, env_cap);
    }
    const int32_t cap = (n_drafting == 2) ? 6 : (n_drafting <= 4 ? 5 : 4);
    return std::min(n_max, cap);
}

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;

    // CaDDTree / EcoSpec online EMA acceptance calibration per sequence
    std::vector<float>        ema_cal;
    std::vector<llama_pos>    last_draft_pos0;
    std::vector<float>        last_pred_exp_tok;

    // Expert-Bytes MoE parameters cached from target metadata (0 = dense)
    int32_t tgt_n_expert      = 0;
    int32_t tgt_n_expert_used = 0;

    // Lightweight Token Recycling table (arXiv:2408.08696): direct-mapped (prev_tok -> top-2 verified next tokens)
    struct recycle_slot {
        llama_token prev = -1;
        llama_token tok[2] = { -1, -1 };
        uint16_t    cnt[2] = { 0, 0 };
    };
    static constexpr uint32_t RECYCLE_MASK = 65535u;
    std::vector<recycle_slot> recycle_tbl;
    std::vector<size_t>       recycle_seen_len;

    void recycle_record(llama_token prev, llama_token next) {
        if (prev < 0 || next < 0) return;
        const uint32_t h = ((uint32_t) prev * 2654435761u) & RECYCLE_MASK;
        auto & sl = recycle_tbl[h];
        if (sl.prev != prev) {
            sl.prev   = prev;
            sl.tok[0] = next; sl.cnt[0] = 1;
            sl.tok[1] = -1;   sl.cnt[1] = 0;
            return;
        }
        if (sl.tok[0] == next) {
            if (sl.cnt[0] < 60000) sl.cnt[0]++;
            return;
        }
        if (sl.tok[1] == next) {
            if (sl.cnt[1] < 60000) sl.cnt[1]++;
            if (sl.cnt[1] > sl.cnt[0]) {
                std::swap(sl.tok[0], sl.tok[1]);
                std::swap(sl.cnt[0], sl.cnt[1]);
            }
            return;
        }
        if (sl.cnt[1] <= 1) {
            sl.tok[1] = next;
            sl.cnt[1] = 1;
        } else {
            sl.cnt[1]--;
        }
    }

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        ema_cal.assign(n_seq, 1.0f);
        last_draft_pos0.assign(n_seq, -1);
        last_pred_exp_tok.assign(n_seq, 0.0f);
        recycle_tbl.resize(RECYCLE_MASK + 1);
        recycle_seen_len.assign(n_seq, 0);

        if (this->params.ctx_tgt) {
            const llama_model * mt = llama_get_model(this->params.ctx_tgt);
            char arch[64] = {};
            if (mt && llama_model_meta_val_str(mt, "general.architecture", arch, sizeof(arch)) > 0) {
                char key[128], val[64];
                std::snprintf(key, sizeof(key), "%s.expert_count", arch);
                if (llama_model_meta_val_str(mt, key, val, sizeof(val)) > 0) {
                    tgt_n_expert = std::atoi(val);
                }
                std::snprintf(key, sizeof(key), "%s.expert_used_count", arch);
                if (llama_model_meta_val_str(mt, key, val, sizeof(val)) > 0) {
                    tgt_n_expert_used = std::atoi(val);
                }
            }
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id]      = -1;
            ema_cal[seq_id]           = 1.0f;
            last_draft_pos0[seq_id]   = -1;
            last_pred_exp_tok[seq_id] = 0.0f;
            recycle_seen_len[seq_id]  = prompt.size();
            const size_t start = prompt.size() > 8192 ? prompt.size() - 8192 : 0;
            for (size_t i = start + 1; i < prompt.size(); ++i) {
                recycle_record(prompt[i - 1], prompt[i]);
            }
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        static const bool honor_nmax = []() {
            const char * e = std::getenv("LLAMA_DFLASH2_HONOR_NMAX");
            return !e || std::atoi(e) != 0;
        }();
        int32_t n_drafting = 0;
        int32_t max_req    = 0;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }
            n_drafting++;
            const int32_t req = (dp.n_max > 0) ? std::min(params.n_max, dp.n_max) : params.n_max;
            max_req = std::max(max_req, req);
        }
        // dflash2 conv reshapes (n_tokens / n_blocks, n_blocks), so every block in the batch shares one length.
        // For multi-slot drafting (n_drafting >= 2), single-user early-stop is off, so cap batch draft length
        // to keep total draft+verify batch within 1 drafter ubatch and avoid saturating all MoE experts.
        int32_t n_draft_batch = (honor_nmax && max_req > 0) ? max_req : params.n_max;
        if (n_drafting >= 2) {
            n_draft_batch = common_dflash2_multi_cap(n_drafting, n_draft_batch);
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = n_draft_batch;
            const int32_t n_block_tokens = n_draft + 1;
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg            = i_block_beg[seq_id];
            const int32_t n_block_tokens = n_block[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

            // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
            const bool sample = params.probabilistic && dp.result_q;

            // greedy keeps temperature 1, sampling uses the target's
            const float temp = sample ? dp.temp : 1.0f;

            if (sample && dflash2_seed[seq_id] != dp.seed) {
                dflash2_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            std::vector<float>   probs;
            std::vector<int32_t> sorted_idx;

            // Single-user confidence-gated early stop: truncate draft to discrete verify batch shapes
            // when cumulative argmax confidence drops below threshold (restricted to n_drafting == 1 so
            // multi-slot batches keep uniform shapes in gf_cache and SYCL graphs stay hot).
            static const float low_cum_p = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_LOW_P");
                return e ? (float) std::atof(e) : 0.0f;
            }();
            static const int low_p_step = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_LOW_P_STEP");
                return e ? std::atoi(e) : 5;
            }();
            static const float low_p4 = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_LOW_P4");
                return e ? (float) std::atof(e) : 0.15f;
            }();
            static const float low_p6 = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_LOW_P6");
                return e ? (float) std::atof(e) : 0.25f;
            }();
            // Single-user calibrated expected-throughput dynamic draft length (bs=16):
            // walks the full draft lattice once and truncates to the discrete gf_cache-hot shape L
            // maximizing E[tokens(L)] / (C0 + C1 * (L + 1)). Set LLAMA_DFLASH2_DYN=0 for legacy LOW_P4/LOW_P6.
            static const int dyn_mode = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DYN");
                return e ? std::atoi(e) : 1;
            }();
            static const float dyn_alpha = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DYN_ALPHA");
                return e ? (float) std::atof(e) : 1.0f;
            }();
            static const float dyn_gamma = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DYN_GAMMA");
                return e ? (float) std::atof(e) : 0.92f;
            }();
            static const float dyn_temp_gamma = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DYN_TEMP_GAMMA");
                return e ? (float) std::atof(e) : 0.95f;
            }();
            // Detect dense Muse Glimmer target (piecewise-flat verify cost: M<=8 VRAM-BW-bound, M>8 XMX compute).
            // Leaves Qwen4 MoE defaults 100% untouched.
            const llama_model * model_tgt_cur = params.ctx_tgt ? llama_get_model(params.ctx_tgt) : nullptr;
            char tgt_arch_buf[64] = {};
            const bool has_tgt_arch = (model_tgt_cur != nullptr &&
                llama_model_meta_val_str(model_tgt_cur, "general.architecture", tgt_arch_buf, sizeof(tgt_arch_buf)) > 0);
            const bool is_dense_muse = has_tgt_arch && std::strcmp(tgt_arch_buf, "muse-glimmer") == 0;
            const bool is_nemochonk  = has_tgt_arch && std::strcmp(tgt_arch_buf, "nemochonk") == 0;
            const double tgt_gib = model_tgt_cur ? (double) llama_model_size(model_tgt_cur) / (1024.0 * 1024.0 * 1024.0) : 15.0;

            const char * env_c0 = std::getenv("LLAMA_DFLASH2_DYN_C0");
            const float dyn_c0 = env_c0 ? (float) std::atof(env_c0)
                                        : (is_dense_muse ? (float) (5.5 + 1.00 * tgt_gib)
                                        : (is_nemochonk  ? 11.8f : 11.9f));
            const char * env_c1 = std::getenv("LLAMA_DFLASH2_DYN_C1");
            const float dyn_c1 = env_c1 ? (float) std::atof(env_c1)
                                        : (is_dense_muse ? (float) (0.25 + 0.007 * tgt_gib)
                                        : (is_nemochonk  ? 0.85f : 0.68f));
            static const bool use_expert_cost = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_EXPERT_COST");
                return e ? (std::atoi(e) != 0) : true;
            }();
            const auto step_cost = [&](int32_t B, float extra_c0) -> float {
                if (use_expert_cost && tgt_n_expert > 1 && tgt_n_expert_used > 0 && !is_dense_muse) {
                    const float N = (float) tgt_n_expert;
                    const float k = (float) tgt_n_expert_used;
                    const float m = (float) (B + 1);
                    const float e_ratio = (N * (1.0f - std::pow(1.0f - k / N, m))) / k;
                    return dyn_c0 + extra_c0 + dyn_c1 * e_ratio;
                }
                return dyn_c0 + extra_c0 + dyn_c1 * (float) (B + 1);
            };
            // Discrete verify draft lengths L (Qwen4 MoE: {3, 5, 7, 13}; NemoChonk 512-MoE: {2, 4, 6, 8}; Dense Muse: {5, 7, 11, 15})
            const char * env_dyn_mask = std::getenv("LLAMA_DFLASH2_DYN_MASK");
            const uint32_t dyn_mask = env_dyn_mask ? (uint32_t) std::strtoul(env_dyn_mask, nullptr, 0)
                                                   : (is_dense_muse ? ((1u<<5)|(1u<<7)|(1u<<11)|(1u<<15))
                                                   : (is_nemochonk  ? ((1u<<2)|(1u<<4)|(1u<<6)|(1u<<8))
                                                                    : ((1u<<3)|(1u<<5)|(1u<<7))));
            // Verified lossless dynamic draft truncation for temp > 0 (1 = max_prob, default ON)
            static const int dyn_sample_mode = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DYN_SAMPLE");
                return e ? std::atoi(e) : 1;
            }();
            // Lossless DDTree (best-first Markov lattice tree + DFS pre-order for Tree-GDN; linear=0 default on 512-expert NemoChonk)
            const char * env_ddt = std::getenv("LLAMA_DFLASH2_DDTREE");
            const int ddtree_mode = env_ddt ? std::atoi(env_ddt) : (is_nemochonk ? 0 : 1);
            const char * env_mf = std::getenv("LLAMA_DFLASH2_DDTREE_MAX_FORKS");
            const int ddtree_max_forks = env_mf ? std::clamp(std::atoi(env_mf), 1, 6) : (is_dense_muse ? 4 : 3);
            const char * env_ms = std::getenv("LLAMA_DFLASH2_DDTREE_MAX_SIBS");
            const int ddtree_max_sibs = env_ms ? std::clamp(std::atoi(env_ms), 2, 8) : (is_dense_muse ? 5 : 4);
            static const float ddtree_min_alt_p = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DDTREE_MIN_ALT_P");
                return e ? (float) std::atof(e) : 0.05f;
            }();
            const char * env_mrg = std::getenv("LLAMA_DFLASH2_DDTREE_MARGIN");
            const float ddtree_margin = env_mrg ? (float) std::atof(env_mrg) : (is_dense_muse ? 1.005f : 1.015f);
            const char * env_dm = std::getenv("LLAMA_DFLASH2_DDTREE_MASK");
            const uint32_t ddtree_mask = env_dm ? (uint32_t) std::strtoul(env_dm, nullptr, 0)
                                                : (is_dense_muse ? ((1u<<5)|(1u<<7)|(1u<<11)|(1u<<15))
                                                : (is_nemochonk  ? ((1u<<3)|(1u<<5)|(1u<<7)|(1u<<11)|(1u<<15))
                                                                 : ((1u<<3)|(1u<<5)|(1u<<7)|(1u<<13))));
            const char * env_ag = std::getenv("LLAMA_DFLASH2_DDTREE_ALT_GAMMA");
            const float ddtree_alt_gamma = env_ag ? (float) std::atof(env_ag) : (is_dense_muse ? 0.90f : 0.85f);
            const char * env_cp = std::getenv("LLAMA_DFLASH2_DDTREE_C0_PEN");
            const float ddtree_c0_pen = env_cp ? (float) std::atof(env_cp) : (is_dense_muse ? 0.05f : 0.20f);
            const char * env_mt = std::getenv("LLAMA_DFLASH2_DDTREE_MAX_TOP1");
            const float ddtree_max_top1 = env_mt ? (float) std::atof(env_mt) : (is_dense_muse ? 0.88f : 0.82f);
            const char * env_ml = std::getenv("LLAMA_DFLASH2_DDTREE_MAX_LIN_L");
            const int ddtree_max_lin_L = env_ml ? std::atoi(env_ml) : (is_dense_muse ? 15 : 5);
            const char * env_md = std::getenv("LLAMA_DFLASH2_DDTREE_MAX_FORK_DEPTH");
            const int ddtree_max_fork_depth = env_md ? std::atoi(env_md) : (is_dense_muse ? 4 : 3);
            static const float ddtree_long_ctx_pen = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_DDTREE_LONG_CTX_PEN");
                return e ? (float) std::atof(e) : 0.20f;
            }();

            if (dp.result_parent != nullptr) {
                dp.result_parent->clear();
            }

            static const bool use_ema_cal = []() {
                const char * e = std::getenv("LLAMA_DFLASH2_EMA_CAL");
                return e ? (std::atoi(e) != 0) : true;
            }();
            if (use_ema_cal && last_draft_pos0[seq_id] >= 0 && last_pred_exp_tok[seq_id] > 1.05f &&
                    dp.pos0 > last_draft_pos0[seq_id] && dp.pos0 - last_draft_pos0[seq_id] <= 24) {
                const float realized = (float) (dp.pos0 - last_draft_pos0[seq_id]);
                const float ratio    = std::clamp(realized / last_pred_exp_tok[seq_id], 0.50f, 1.50f);
                ema_cal[seq_id]      = std::clamp(0.85f * ema_cal[seq_id] + 0.15f * ratio, 0.72f, 1.18f);
            }
            if (dp.prompt && dp.prompt->size() > recycle_seen_len[seq_id]) {
                const auto & pr = *dp.prompt;
                const size_t st = std::max<size_t>(1, recycle_seen_len[seq_id]);
                for (size_t i = st; i < pr.size(); ++i) {
                    recycle_record(pr[i - 1], pr[i]);
                }
                recycle_seen_len[seq_id] = pr.size();
            }
            if (dp.prompt && !dp.prompt->empty()) {
                recycle_record(dp.prompt->back(), dp.id_last);
            }

            const float gamma_eff = dyn_gamma * (dp.temp > 0.0f ? dyn_temp_gamma : 1.0f) * (use_ema_cal ? ema_cal[seq_id] : 1.0f);
            const auto cal_p = [&](float p_raw) -> float {
                const float pr = std::clamp(p_raw, 0.0f, 1.0f);
                return std::min(0.995f, (dyn_alpha == 1.0f ? pr : std::pow(pr, dyn_alpha)) * gamma_eff);
            };

            const bool use_dyn = (dyn_mode >= 1 && n_drafting == 1 && n_block_tokens >= 5 && (!sample || dyn_sample_mode > 0));
            const bool use_low_p = (!use_dyn && n_drafting == 1 && n_block_tokens >= 7 &&
                                    ((low_cum_p > 0.0f && low_p_step >= 2 && params.n_min <= low_p_step - 1) ||
                                     (low_p4 > 0.0f && params.n_min <= 3) ||
                                     (low_p6 > 0.0f && params.n_min <= 5)));
            float cum_p = 1.0f;
            float dyn_step_p[32];
            int32_t dyn_n_cand = 0;

            // Save RNG state before linear sampling so DDTree can reuse identical RNG stream if selected
            const std::mt19937 rng_before_linear = sample ? dflash2_rng[seq_id] : std::mt19937{};

            int32_t predecessor = 0;
            for (int32_t i = 1; i < n_block_tokens; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = selector_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                float step_p = 1.0f;
                if (params.p_min > 0.0f || sample || use_low_p || use_dyn) {
                    // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
                    probs.resize(top_k);
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                        sum += probs[k];
                    }
                    step_p = 1.0f / sum;
                    if (params.p_min > 0.0f && step_p < params.p_min) {
                        break;
                    }
                    for (int32_t k = 0; k < top_k; ++k) {
                        probs[k] /= sum;
                    }
                }
                const float argmax_p = step_p;
                if (use_low_p) {
                    cum_p *= step_p;
                    if (low_p4 > 0.0f && i == 4 && params.n_min <= 3 && cum_p < low_p4) {
                        break;
                    }
                    if (low_cum_p > 0.0f && i == low_p_step && params.n_min <= low_p_step - 1 && cum_p < low_cum_p) {
                        break;
                    }
                    if (low_p6 > 0.0f && i == 6 && params.n_min <= 5 && cum_p < low_p6) {
                        break;
                    }
                }
                if (sample) {
                    // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
                    sorted_idx.resize(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        sorted_idx[k] = k;
                    }
                    std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                    // a round-off overshoot keeps the argmax, which has q > 0
                    double u = std::uniform_real_distribution<double>(0.0, 1.0)(dflash2_rng[seq_id]);
                    for (const int32_t k : sorted_idx) {
                        u -= probs[k];
                        if (u < 0.0) {
                            predecessor = k;
                            break;
                        }
                    }

                    auto & q = dp.result_q->emplace_back();
                    q.reserve(top_k);
                    for (int32_t k = 0; k < top_k; ++k) {
                        q.push_back({ (llama_token) row[k], scores[k], probs[k] });
                    }
                }
                if (use_dyn && dyn_n_cand < 32) {
                    float sp_use = argmax_p;
                    if (sample) {
                        const float sampled_p = probs[predecessor];
                        if (dyn_sample_mode == 2) {
                            sp_use = sampled_p;
                        } else if (dyn_sample_mode == 3) {
                            sp_use = std::sqrt(argmax_p * sampled_p);
                        }
                    }
                    dyn_step_p[dyn_n_cand++] = sp_use;
                }
                result.push_back((llama_token) row[predecessor]);
            }

            float best_linear_rate = -1.0f;
            float best_pred_exp    = 1.0f;
            int32_t best_L = (int32_t) result.size();
            if (use_dyn && dyn_n_cand > 0) {
                const int32_t min_L = std::max<int32_t>(1, params.n_min);
                float dyn_cum = 1.0f;
                float exp_tok = 1.0f;
                best_L = dyn_n_cand;
                for (int32_t L = 1; L <= dyn_n_cand; ++L) {
                    dyn_cum *= cal_p(dyn_step_p[L - 1]);
                    exp_tok += dyn_cum;
                    const bool shape_ok = (L == dyn_n_cand) || (L < 32 && ((dyn_mask >> L) & 1u) != 0u);
                    if (L >= min_L && shape_ok) {
                        const float rate = exp_tok / step_cost(L, 0.0f);
                        if (rate > best_linear_rate) {
                            best_linear_rate = rate;
                            best_pred_exp    = exp_tok;
                            best_L = L;
                        }
                    }
                }
                if (best_L < (int32_t) result.size()) {
                    result.resize(best_L);
                    if (sample && dp.result_q && dp.result_q->size() > (size_t) best_L) {
                        dp.result_q->resize(best_L);
                    }
                }
            }

            // Lossless DDTree: build best-first Markov lattice tree when branching beats linear throughput rate
            const int32_t max_B = std::min<int32_t>(15, n_block_tokens - 1);
            if (ddtree_mode > 0 && n_drafting == 1 && dp.result_parent != nullptr && max_B >= 3 && selector_top_k >= 2 && best_L <= ddtree_max_lin_L) {
                struct tree_cand {
                    int32_t parent;     // node index in tnodes (0 = root)
                    int32_t depth;      // 1 .. max_B
                    int32_t cand_k;     // index in [0, top_k)
                    int32_t draw_rank;  // 0, 1, ... order among siblings of parent
                    llama_token tok;
                    float   p_raw;      // unconditional transition prob q_u(k)
                    float   surv;       // cumulative path survival P(reach and accept)
                    std::vector<llama_token_data> q_cond; // conditional distribution q^{(r)} (when sample)
                };
                struct tree_node {
                    int32_t parent;
                    int32_t depth;
                    int32_t cand_k;
                    int32_t draw_rank;
                    int32_t n_children;
                    llama_token tok;
                    float   surv;
                    std::vector<llama_token_data> q_cond;
                    // Remaining ordered candidates for this node (for sequential without-replacement sibling expansion)
                    std::vector<tree_cand> next_sibs;
                    size_t next_sib_pos = 0;
                };

                std::mt19937 tree_rng = rng_before_linear;
                const int32_t top_k = selector_top_k;

                std::vector<tree_node> tnodes;
                tnodes.reserve((size_t) max_B + 1);
                tnodes.push_back({ -1, 0, 0, 0, 0, dp.id_last, 1.0f, {}, {}, 0 });

                std::vector<tree_cand> frontier;
                frontier.reserve(64);

                auto populate_children = [&](int32_t u_idx) {
                    const int32_t next_depth = tnodes[u_idx].depth + 1;
                    if (next_depth >= n_block_tokens) {
                        return;
                    }
                    const float * row    = lattice + (size_t) (beg + next_depth) * n_embd_dec;
                    const float * scores = row + top_k + (size_t) tnodes[u_idx].cand_k * top_k;

                    int32_t best_k = 0;
                    for (int32_t k = 1; k < top_k; ++k) {
                        if (scores[k] > scores[best_k]) best_k = k;
                    }
                    const char * env_dtau = std::getenv("LLAMA_DFLASH2_DDTREE_TAU");
                    const float ddtree_tau_rank = env_dtau ? std::max(0.1f, (float) std::atof(env_dtau))
                                                           : (is_dense_muse ? 1.5f : 1.0f);
                    float p_stack[64];
                    std::vector<float> p_vec;
                    float * p = top_k <= 64 ? p_stack : (p_vec.resize(top_k), p_vec.data());
                    // Only flatten DDTree ranking distribution when target sampling is stochastic (dp.temp > 0);
                    // greedy targets (dp.temp <= 0) maximize deep argmax chains at tau=1.0.
                    const float eff_tau = (!sample && dp.temp > 0.0f) ? (temp * ddtree_tau_rank) : temp;
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        p[k] = std::exp((scores[k] - scores[best_k]) / eff_tau);
                        sum += p[k];
                    }
                    const float inv_s = 1.0f / sum;
                    for (int32_t k = 0; k < top_k; ++k) {
                        p[k] *= inv_s;
                    }

                    const int32_t max_c = std::min<int32_t>(top_k, ddtree_max_sibs);
                    auto & sibs = tnodes[u_idx].next_sibs;
                    sibs.clear();

                    if (!sample) {
                        int32_t ord_stack[64];
                        std::vector<int32_t> ord_vec;
                        int32_t * ord = top_k <= 64 ? ord_stack : (ord_vec.resize(top_k), ord_vec.data());
                        for (int32_t k = 0; k < top_k; ++k) ord[k] = k;
                        std::sort(ord, ord + top_k, [&](int32_t a, int32_t b) { return p[a] > p[b]; });
                        const float top1_p = p[ord[0]];
                        const int32_t eff_max_c = (next_depth <= ddtree_max_fork_depth) ? max_c : 1;
                        float sc_sum = 0.0f;
                        for (int32_t r = 0; r < eff_max_c; ++r) {
                            const int32_t k = ord[r];
                            if (r > 0 && (top1_p > ddtree_max_top1 || p[k] < ddtree_min_alt_p)) break;
                            if (r == 0 && params.p_min > 0.0f && p[k] < params.p_min) break;
                            float sc = (r == 0) ? cal_p(p[k]) : (cal_p(p[k]) * ddtree_alt_gamma);
                            sc = std::min(sc, std::max(0.0f, 0.98f - sc_sum));
                            if (r > 0 && sc <= 1e-4f) break;
                            sc_sum += sc;
                            tree_cand c;
                            c.parent    = u_idx;
                            c.depth     = next_depth;
                            c.cand_k    = k;
                            c.draw_rank = r;
                            c.tok       = (llama_token) row[k];
                            c.p_raw     = p[k];
                            c.surv      = tnodes[u_idx].surv * sc;
                            sibs.push_back(std::move(c));
                        }
                        static const bool use_recycle = []() {
                            const char * e = std::getenv("LLAMA_DFLASH2_RECYCLE");
                            return e ? (std::atoi(e) != 0) : true;
                        }();
                        if (use_recycle && top1_p < 0.75f && next_depth <= ddtree_max_fork_depth && (int32_t) sibs.size() < eff_max_c) {
                            const llama_token ptok = tnodes[u_idx].tok;
                            if (ptok >= 0) {
                                const auto & rsl = recycle_tbl[((uint32_t) ptok * 2654435761u) & RECYCLE_MASK];
                                if (rsl.prev == ptok && rsl.tok[0] >= 0 && rsl.cnt[0] >= 2) {
                                    bool dup = false;
                                    for (const auto & sc_ex : sibs) {
                                        if (sc_ex.tok == rsl.tok[0]) { dup = true; break; }
                                    }
                                    if (!dup) {
                                        float sc = std::min(cal_p(0.15f) * ddtree_alt_gamma, std::max(0.0f, 0.98f - sc_sum));
                                        if (sc > 1e-4f) {
                                            tree_cand c;
                                            c.parent    = u_idx;
                                            c.depth     = next_depth;
                                            c.cand_k    = ord[0];
                                            c.draw_rank = (int32_t) sibs.size();
                                            c.tok       = rsl.tok[0];
                                            c.p_raw     = 0.15f;
                                            c.surv      = tnodes[u_idx].surv * sc;
                                            sibs.push_back(std::move(c));
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // Sequential without-replacement sampling from q_u: exact conditional q^{(r)} per child!
                        int32_t id_stack[64];
                        std::vector<int32_t> id_vec;
                        int32_t * id_ord = top_k <= 64 ? id_stack : (id_vec.resize(top_k), id_vec.data());
                        for (int32_t k = 0; k < top_k; ++k) id_ord[k] = k;
                        std::sort(id_ord, id_ord + top_k, [row](int32_t a, int32_t b) { return row[a] < row[b]; });

                        float rem_stack[64];
                        std::vector<float> rem_vec;
                        float * rem_p = top_k <= 64 ? rem_stack : (rem_vec.resize(top_k), rem_vec.data());
                        for (int32_t k = 0; k < top_k; ++k) rem_p[k] = p[k];
                        float rem_mass = 1.0f;
                        const int32_t eff_max_c = (next_depth <= ddtree_max_fork_depth) ? max_c : 1;
                        float sc_sum = 0.0f;
                        for (int32_t r = 0; r < eff_max_c; ++r) {
                            if (rem_mass < 1e-5f) break;
                            const float inv_m = 1.0f / rem_mass;
                            double u = std::uniform_real_distribution<double>(0.0, 1.0)(tree_rng);
                            int32_t picked = -1;
                            for (int32_t idx_o = 0; idx_o < top_k; ++idx_o) {
                                const int32_t k = id_ord[idx_o];
                                if (rem_p[k] <= 0.0f) continue;
                                picked = k;
                                u -= (double) (rem_p[k] * inv_m);
                                if (u < 0.0) break;
                            }
                            if (picked < 0) break;
                            if (r > 0 && (p[best_k] > ddtree_max_top1 || p[picked] < ddtree_min_alt_p)) break;

                            // Apples-to-apples with linear DYN_SAMPLE=1: r==0 uses argmax_p; r>0 captures residual rejection mass
                            float sc = (r == 0) ? cal_p(p[best_k]) : (cal_p(p[picked]) * ddtree_alt_gamma);
                            sc = std::min(sc, std::max(0.0f, 0.98f - sc_sum));
                            if (r > 0 && sc <= 1e-4f) break;
                            sc_sum += sc;
                            tree_cand c;
                            c.parent    = u_idx;
                            c.depth     = next_depth;
                            c.cand_k    = picked;
                            c.draw_rank = r;
                            c.tok       = (llama_token) row[picked];
                            c.p_raw     = p[picked];
                            c.surv      = tnodes[u_idx].surv * sc;
                            c.q_cond.reserve(top_k);
                            for (int32_t k = 0; k < top_k; ++k) {
                                c.q_cond.push_back({ (llama_token) row[k], scores[k], rem_p[k] * inv_m });
                            }
                            sibs.push_back(std::move(c));

                            rem_mass -= rem_p[picked];
                            rem_p[picked] = 0.0f;
                        }
                    }

                    tnodes[u_idx].next_sib_pos = 0;
                    if (!sibs.empty()) {
                        frontier.push_back(sibs[0]);
                        tnodes[u_idx].next_sib_pos = 1;
                    }
                };

                populate_children(0);

                int32_t n_forks = 0;
                float exp_acc_tree = 1.0f;
                float best_tree_rate = -1.0f;
                float best_tree_exp  = 1.0f;
                int32_t best_B = 0;
                int32_t best_B_forks = 0;
                const int32_t min_B = std::max<int32_t>(1, params.n_min);

                while ((int32_t) tnodes.size() - 1 < max_B && !frontier.empty()) {
                    // Pick highest-survival feasible candidate in frontier
                    int32_t best_fi = -1;
                    float best_surv = -1.0f;
                    for (int32_t fi = 0; fi < (int32_t) frontier.size(); ++fi) {
                        const auto & fc = frontier[fi];
                        const bool adds_fork = (tnodes[fc.parent].n_children == 1);
                        if (adds_fork && n_forks >= ddtree_max_forks) {
                            continue;
                        }
                        if (fc.surv > best_surv) {
                            best_surv = fc.surv;
                            best_fi = fi;
                        }
                    }
                    if (best_fi < 0) {
                        break;
                    }

                    tree_cand chosen = std::move(frontier[best_fi]);
                    frontier.erase(frontier.begin() + best_fi);

                    const int32_t p_idx = chosen.parent;
                    if (tnodes[p_idx].n_children == 1) {
                        n_forks++;
                    }
                    tnodes[p_idx].n_children++;

                    // Push next sibling of p_idx now that chosen (rank r) is committed
                    if (tnodes[p_idx].next_sib_pos < tnodes[p_idx].next_sibs.size()) {
                        frontier.push_back(tnodes[p_idx].next_sibs[tnodes[p_idx].next_sib_pos++]);
                    }

                    const int32_t new_idx = (int32_t) tnodes.size();
                    exp_acc_tree += chosen.surv;
                    tnodes.push_back({
                        p_idx, chosen.depth, chosen.cand_k, chosen.draw_rank, 0,
                        chosen.tok, chosen.surv, std::move(chosen.q_cond), {}, 0
                    });

                    populate_children(new_idx);

                    const int32_t cur_B = new_idx;
                    const bool shape_ok = (cur_B == max_B) || (cur_B < 32 && ((ddtree_mask >> cur_B) & 1u) != 0u);
                    if (cur_B >= min_B && shape_ok) {
                        const float c_pen = (n_forks > 0) ? (ddtree_c0_pen + (dp.pos0 > 2048 ? ddtree_long_ctx_pen : 0.0f)) : 0.0f;
                        const float rate = exp_acc_tree / step_cost(cur_B, c_pen);
                        if (rate > best_tree_rate) {
                            best_tree_rate = rate;
                            best_tree_exp  = exp_acc_tree;
                            best_B         = cur_B;
                            best_B_forks   = n_forks;
                        }
                    }
                }

                // Commit DDTree only if it actually forks AND beats the best linear throughput rate by margin
                const float lin_ref = (best_linear_rate > 0.0f) ? best_linear_rate : 0.0f;
                if (best_B >= min_B && best_B_forks > 0 && best_tree_rate > lin_ref * ddtree_margin) {
                    // Build adjacency lists for nodes [0..best_B] preserving draw_rank order (exact for without-replacement!)
                    std::vector<std::vector<int32_t>> adj((size_t) best_B + 1);
                    for (int32_t u = 1; u <= best_B; ++u) {
                        adj[tnodes[u].parent].push_back(u);
                    }
                    for (int32_t u = 0; u <= best_B; ++u) {
                        std::sort(adj[u].begin(), adj[u].end(), [&](int32_t a, int32_t b) {
                            return tnodes[a].draw_rank < tnodes[b].draw_rank;
                        });
                    }

                    // Relabel in DFS pre-order so 0 <= parent_dfs < idx_dfs and primary spine stays in GDN registers
                    result.clear();
                    result.reserve(best_B);
                    dp.result_parent->clear();
                    dp.result_parent->reserve(best_B);
                    if (sample && dp.result_q) {
                        dp.result_q->clear();
                        dp.result_q->reserve(best_B);
                    }

                    std::vector<int32_t> dfs_id((size_t) best_B + 1, -1);
                    dfs_id[0] = 0;
                    std::vector<int32_t> stk;
                    for (int32_t i = (int32_t) adj[0].size() - 1; i >= 0; --i) {
                        stk.push_back(adj[0][i]);
                    }
                    while (!stk.empty()) {
                        const int32_t u = stk.back();
                        stk.pop_back();
                        const int32_t new_id = (int32_t) result.size() + 1;
                        dfs_id[u] = new_id;
                        result.push_back(tnodes[u].tok);
                        dp.result_parent->push_back(dfs_id[tnodes[u].parent]);
                        if (sample && dp.result_q) {
                            dp.result_q->push_back(std::move(tnodes[u].q_cond));
                        }
                        for (int32_t i = (int32_t) adj[u].size() - 1; i >= 0; --i) {
                            stk.push_back(adj[u][i]);
                        }
                    }
                    if (sample) {
                        dflash2_rng[seq_id] = tree_rng;
                    }
                    best_pred_exp = best_tree_exp;
                }
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
                if (sample) {
                    dp.result_q->clear();
                }
            } else if (n_drafting == 1 && best_pred_exp > 1.0f) {
                last_draft_pos0[seq_id]   = dp.pos0;
                last_pred_exp_tok[seq_id] = best_pred_exp;
            }
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
    }

protected:
    bool needs_per_seq_inject() const override { return true; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        if (batch.size() == 0) {
            return;
        }

        // decode all sequence's noise block in a single batch
        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
            return;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_block_beg[seq_id] < 0) {
                continue;
            }
            auto & dp = dparams[seq_id];

            const int32_t beg = i_block_beg[seq_id];

            auto & result = *dp.result;

            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

            int32_t predecessor = 0;
            for (int32_t i = 1; i < params.n_max + 1; ++i) {
                const float * row = lattice + (size_t) (beg + i) * n_embd_dec;
                const int32_t top_k = lilicorr_top_k;
                const float * scores = row + top_k + (size_t) predecessor * top_k;

                predecessor = (int32_t) std::distance(scores,
                        std::max_element(scores, scores + top_k));
                if (params.p_min > 0.0f) {
                    // softmax(scores) at the argmax, i.e. 1 / sum(exp(s_k - s_max))
                    float sum = 0.0f;
                    for (int32_t k = 0; k < top_k; ++k) {
                        sum += std::exp(scores[k] - scores[predecessor]);
                    }
                    if (1.0f / sum < params.p_min) {
                        break;
                    }
                }
                result.push_back((llama_token) row[predecessor]);
            }

            if (result.size() < (size_t) params.n_min) {
                result.clear();
            }
        }
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;
    std::vector<llama_sampler *> backend_chains_greedy;
    std::vector<int8_t>          backend_chain_mode; // -1: none, 0: top-k, 1: greedy

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows       = false;
    bool    defer_catchup  = false;
    bool    unroll_greedy  = false;
    bool    unroll_kv      = false;
    int32_t n_batch_tgt    = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    struct deferred_tok {
        llama_token id  = LLAMA_TOKEN_NULL;
        llama_pos   pos = 0;
    };
    struct deferred_state {
        std::vector<deferred_tok> toks;
        std::vector<float>        h_rows;
        int32_t                   n_keep = 0;
        bool                      active = false;
    };
    std::vector<deferred_state> deferred;

    struct tree_draft_state {
        bool                 active   = false;
        llama_token          root_tok = LLAMA_TOKEN_NULL;
        llama_pos            pos0     = -1;
        llama_tokens         draft_toks;
        std::vector<float>   root_h;
    };
    std::vector<tree_draft_state> tree_st;
    std::vector<std::mt19937>     ddtree_rngs;
    std::vector<uint32_t>         ddtree_seeds;
    bool                          ddtree_enabled = false;
    int32_t                       lin_n_max      = 0;

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        backend_chains_greedy.assign(n_seq, nullptr);
        backend_chain_mode.assign(n_seq, -1);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain_topk = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain_topk, llama_sampler_init_top_k(10));

                llama_sampler * chain_greedy = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain_greedy, llama_sampler_init_greedy());

                const bool prefer_greedy = this->params.p_min <= 0.0f;
                llama_sampler * initial = prefer_greedy ? chain_greedy : chain_topk;
                if (!llama_set_sampler(ctx_dft, seq_id, initial)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain_topk);
                    llama_sampler_free(chain_greedy);
                    continue;
                }
                backend_chains[seq_id]        = chain_topk;
                backend_chains_greedy[seq_id] = chain_greedy;
                backend_chain_mode[seq_id]    = prefer_greedy ? 1 : 0;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        deferred.resize(n_seq);
        tree_st.resize(n_seq);
        ddtree_rngs.resize(n_seq);
        ddtree_seeds.assign(n_seq, LLAMA_DEFAULT_SEED);
        for (uint32_t si = 0; si < n_seq; ++si) {
            ddtree_rngs[si].seed(0x9e3779b9u ^ (si + 1u) * 0x85ebca6bu);
        }
        const char * env_defer  = getenv("GGML_MTP_DEFER_CATCHUP");
        const char * env_unroll = getenv("GGML_MTP_UNROLL");
        const char * env_ddtree = getenv("LLAMA_MTP_DDTREE");
        const char * env_lin    = getenv("LLAMA_MTP_LIN_NMAX");
        defer_catchup = !is_mem_shared && !chain_heads && (env_defer == nullptr || atoi(env_defer) != 0);
        char dft_arch[64] = {0};
        const bool is_unroll_kv_arch = llama_model_meta_val_str(llama_get_model(ctx_dft), "general.architecture", dft_arch, sizeof(dft_arch)) > 0 &&
                                       (std::strcmp(dft_arch, "qwen4exp") == 0 || std::strcmp(dft_arch, "nemochonk") == 0);
        ddtree_enabled = !is_mem_shared && !chain_heads && is_unroll_kv_arch &&
                         this->params.n_max >= 4 && (env_ddtree != nullptr && atoi(env_ddtree) != 0);
        lin_n_max = (env_lin != nullptr && atoi(env_lin) > 0)
            ? std::min<int32_t>(this->params.n_max, atoi(env_lin))
            : (ddtree_enabled ? std::min<int32_t>(this->params.n_max, 3) : this->params.n_max);
        const bool env_unroll_on = (env_unroll == nullptr || atoi(env_unroll) != 0);
        unroll_greedy = is_mem_shared && this->params.backend_sampling && this->params.n_max > 1 && env_unroll_on;
        unroll_kv     = !is_mem_shared && !chain_heads && is_unroll_kv_arch &&
                        this->params.backend_sampling && lin_n_max > 1 && env_unroll_on;
        if (unroll_greedy) {
            llama_set_mtp_draft_steps(ctx_dft, this->params.n_max);
        } else if (unroll_kv) {
            // Reserve graph node budget for max unrolled steps, then start at 1 for prefill
            llama_set_mtp_draft_steps(ctx_dft, std::min<int32_t>(this->params.n_max, 8));
            llama_set_mtp_draft_steps(ctx_dft, 1);
        }
        SPC_TRC("- target h rows on the device: %s, defer_catchup: %s, unroll_greedy: %s, unroll_kv: %s, ddtree: %s (lin_n_max=%d)\n",
                dev_rows ? "yes" : "no", defer_catchup ? "yes" : "no", unroll_greedy ? "yes" : "no", unroll_kv ? "yes" : "no",
                ddtree_enabled ? "yes" : "no", (int) lin_n_max);
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (ctx_dft && backend_chain_mode[seq_id] >= 0) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            if (backend_chains[seq_id] != nullptr) {
                llama_sampler_free(backend_chains[seq_id]);
            }
            if (backend_chains_greedy[seq_id] != nullptr) {
                llama_sampler_free(backend_chains_greedy[seq_id]);
            }
        }
        backend_chains.clear();
        backend_chains_greedy.clear();
        backend_chain_mode.clear();
    }

    void flush_seq(llama_seq_id seq_id, llama_pos pos_limit = -1) {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        auto & def = deferred[seq_id];
        if (!def.active) {
            return;
        }
        def.active = false;
        if (def.n_keep <= 0 || is_mem_shared) {
            return;
        }
        int32_t n_flush = std::min<int32_t>(def.n_keep, (int32_t) def.toks.size());
        if (pos_limit >= 0) {
            while (n_flush > 0 && def.toks[n_flush - 1].pos >= pos_limit) {
                --n_flush;
            }
            if (n_flush <= 0) {
                return;
            }
        }
        auto * ctx_dft = this->params.ctx_dft;
        auto * mem_dft = llama_get_memory(ctx_dft);
        const llama_pos pos_max = llama_memory_seq_pos_max(mem_dft, seq_id);
        if (def.toks[0].pos > pos_max + 1) {
            // KV cache for this sequence was cleared or truncated before the deferred suffix
            SPC_WRN("flush_seq(seq=%d): skipped deferred [%d..%d] (ctx_dft pos_max=%d)\n",
                    (int) seq_id, (int) def.toks[0].pos, (int) def.toks[n_flush - 1].pos, (int) pos_max);
            return;
        }
        if (def.toks[0].pos <= pos_max) {
            llama_memory_seq_rm(mem_dft, seq_id, def.toks[0].pos, -1);
        }
        batch.clear();
        for (int32_t k = 0; k < n_flush; ++k) {
            const int32_t idx = batch.add(def.toks[k].id, def.toks[k].pos, seq_id, false);
            batch.set_embd_state(idx, { def.h_rows.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
        }
        if (unroll_kv) {
            llama_set_mtp_draft_steps(ctx_dft, 1);
        }
        llama_set_skip_h_nextn_extract(ctx_dft, true);
        const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        llama_set_skip_h_nextn_extract(ctx_dft, false);
        if (rc != 0) {
            SPC_WRN("flush_seq(seq=%d) llama_process returned %d\n", (int) seq_id, (int) rc);
        }
    }

    void flush(llama_seq_id seq_id) override {
        flush_seq(seq_id);
    }

    bool process_rows(llama_seq_id seq_id, const std::vector<int32_t> & rows, const std::vector<llama_pos> & positions) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || rows.empty() || rows.size() != positions.size()) {
            return false;
        }
        auto & ts = tree_st[seq_id];
        if (!ts.active) {
            return true;
        }
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        const int32_t m = (int32_t) rows.size();
        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // Fetch winning path target hidden states h(rows[0..m-1])
        std::vector<float> h_win((size_t) m * n_embd);
        if (dev_rows) {
            for (int32_t k = 0; k < m; ++k) {
                llama_get_embeddings_nextn_rows(ctx_tgt, rows[k], 1, h_win.data() + (size_t) k * n_embd);
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, rows[k]);
                std::memcpy(h_win.data() + (size_t) k * n_embd, h, row_bytes);
            }
        }

        // Trim ctx_dft KV back to positions[0] - 1 so deferred catch-up aligns cleanly
        if (!is_mem_shared) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, positions[0], -1);
        }

        // Stage winning path into deferred[seq_id]
        auto & def = deferred[seq_id];
        def.toks.resize(m);
        def.h_rows.resize((size_t) m * n_embd);
        for (int32_t k = 0; k < m; ++k) {
            llama_token tk = ts.root_tok;
            const float * h_in = ts.root_h.data();
            if (k > 0) {
                const int32_t node_idx = rows[k] - rows[0] - 1;
                GGML_ASSERT(node_idx >= 0 && node_idx < (int32_t) ts.draft_toks.size());
                tk   = ts.draft_toks[node_idx];
                h_in = h_win.data() + (size_t) (k - 1) * n_embd;
            }
            def.toks[k] = { tk, positions[k] };
            std::memcpy(def.h_rows.data() + (size_t) k * n_embd, h_in, row_bytes);
        }
        def.n_keep = m;
        def.active = true;

        // pending_h for next step bonus token = h_win[m - 1]
        std::memcpy(pending_h[seq_id].data(), h_win.data() + (size_t) (m - 1) * n_embd, row_bytes);

        ts.active = false;
        verify_h_rows[seq_id] = 0;

        if (!defer_catchup) {
            flush_seq(seq_id);
        }
        return true;
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            tree_st[seq_id].active = false;
        }
        flush_seq(seq_id);
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // a new sequence has no previous row - do not reuse the row left by an earlier request
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] >= 0) {
                const llama_pos pos_beg = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                if (pos_beg == 0) {
                    std::fill(pending_h[seq_id].begin(), pending_h[seq_id].end(), 0.0f);
                    deferred[seq_id].active = false;
                } else if (deferred[seq_id].active && !deferred[seq_id].toks.empty()) {
                    const auto & def = deferred[seq_id];
                    if (pos_beg <= def.toks[0].pos) {
                        if (pos_beg == def.toks[0].pos) {
                            std::memcpy(pending_h[seq_id].data(), def.h_rows.data(), row_bytes);
                        }
                        deferred[seq_id].active = false;
                    } else if (def.n_keep > 0) {
                        const int32_t k_lim = std::min<int32_t>(def.n_keep, (int32_t) def.toks.size());
                        const int32_t k = (int32_t) (pos_beg - def.toks[0].pos);
                        if (k > 0 && k < k_lim && def.toks[k].pos == pos_beg) {
                            std::memcpy(pending_h[seq_id].data(), def.h_rows.data() + (size_t) k * n_embd, row_bytes);
                        }
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Flush any previously deferred verify catch-up strictly before batch_in start pos
        if (defer_catchup) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] >= 0 && deferred[seq_id].active) {
                    const llama_pos pos_beg = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                    flush_seq(seq_id, pos_beg);
                }
            }
        }

        // Check if batch_in is a small speculative verify batch where we can defer ctx_dft catch-up
        // and fuse only the accepted prefix into step 0 of draft().
        bool do_defer = defer_catchup && n_tokens > 0;
        if (do_defer) {
            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];
                if (!t.output || t.id == LLAMA_TOKEN_NULL) {
                    do_defer = false;
                    break;
                }
            }
            if (do_defer) {
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        const int32_t nr = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
                        if (nr > this->params.n_max + 1) {
                            do_defer = false;
                            break;
                        }
                    }
                }
            }
        }

        if (do_defer) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_end[seq_id] < 0) {
                    continue;
                }
                const int32_t beg    = i_batch_beg[seq_id];
                const int32_t h_rows = i_batch_end[seq_id] - beg + 1;

                verify_h_rows[seq_id] = h_rows;
                verify_h[seq_id].resize((size_t) h_rows * n_embd);
                if (dev_rows) {
                    verify_row0[seq_id] = beg;
                    llama_get_embeddings_nextn_rows(ctx_tgt, beg, h_rows, verify_h[seq_id].data());
                } else {
                    for (int32_t i = 0; i < h_rows; ++i) {
                        const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, beg + i);
                        std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
                    }
                }

                auto & def = deferred[seq_id];
                def.toks.resize(h_rows);
                def.h_rows.resize((size_t) h_rows * n_embd);
                for (int32_t i = 0; i < h_rows; ++i) {
                    const auto & tk = batch_in.tokens[beg + i];
                    def.toks[i] = { tk.id, tk.pos[0] };
                    const float * src_h = (i == 0)
                        ? pending_h[seq_id].data()
                        : verify_h[seq_id].data() + (size_t) (i - 1) * n_embd;
                    std::memcpy(def.h_rows.data() + (size_t) i * n_embd, src_h, row_bytes);
                }
                def.n_keep = h_rows;
                def.active = true;

                std::memcpy(pending_h[seq_id].data(),
                        verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
            }
            return true;
        }

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_h[seq_id].data());
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_h[seq_id].data()
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            if (unroll_kv) {
                llama_set_mtp_draft_steps(ctx_dft, 1);
            }
            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            const int32_t ddtree_max_sibs = []() {
                const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_SIBS");
                return e ? std::max(1, std::min(4, std::atoi(e))) : 1;
            }();
            const bool use_ddtree_seq = ddtree_enabled && dp.n_max >= 4 &&
                ((ddtree_max_sibs >= 2 && dp.result_parent != nullptr) || dp.result_q != nullptr);
            if (dp.result_parent != nullptr) {
                dp.result_parent->clear();
            }
            if (backend_chains[seq_id] != nullptr && backend_chains_greedy[seq_id] != nullptr) {
                const int8_t want_greedy = (!use_ddtree_seq && params.p_min <= 0.0f && dp.result_q == nullptr) ? 1 : 0;
                if (backend_chain_mode[seq_id] != want_greedy) {
                    llama_sampler * target_chain = want_greedy ? backend_chains_greedy[seq_id] : backend_chains[seq_id];
                    if (llama_set_sampler(ctx_dft, seq_id, target_chain)) {
                        backend_chain_mode[seq_id] = want_greedy;
                    } else {
                        backend_chain_mode[seq_id] = -1;
                    }
                }
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            if (defer_catchup && deferred[seq_id].active) {
                auto & def = deferred[seq_id];
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (def.n_keep > 0 &&
                    def.n_keep <= (int32_t) def.toks.size() &&
                    def.toks[0].pos == dft_pos_max + 1 &&
                    def.toks[def.n_keep - 1].pos + 1 == dp.pos0) {
                    for (int32_t k = 0; k < def.n_keep; ++k) {
                        const int32_t cidx = batch.add(def.toks[k].id, def.toks[k].pos, seq_id, false);
                        batch.set_embd_state(cidx, { def.h_rows.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
                    }
                    def.active = false;
                } else if (!def.toks.empty() &&
                           dp.pos0 > dft_pos_max + 1 &&
                           def.toks[0].pos <= dft_pos_max + 1 &&
                           def.toks.back().pos + 1 >= dp.pos0) {
                    const int32_t k_beg = (int32_t) (dft_pos_max + 1 - def.toks[0].pos);
                    const int32_t k_end = (int32_t) (dp.pos0 - def.toks[0].pos);
                    if (k_beg >= 0 && k_end > k_beg && k_end <= (int32_t) def.toks.size() &&
                        def.toks[k_beg].pos == dft_pos_max + 1 &&
                        def.toks[k_end - 1].pos + 1 == dp.pos0) {
                        for (int32_t k = k_beg; k < k_end; ++k) {
                            const int32_t cidx = batch.add(def.toks[k].id, def.toks[k].pos, seq_id, false);
                            batch.set_embd_state(cidx, { def.h_rows.data() + (size_t) k * n_embd, 1, (size_t) n_embd });
                        }
                        if (k_end < (int32_t) def.toks.size() && def.n_keep != k_end) {
                            std::memcpy(pending_h[seq_id].data(),
                                        def.h_rows.data() + (size_t) k_end * n_embd,
                                        (size_t) n_embd * sizeof(float));
                        }
                    } else {
                        SPC_WRN("draft_mtp: deferred catchup range invalid for seq=%d (dft_pos_max=%d, dp.pos0=%d, def=[%d..%d], n_keep=%d)\n",
                                (int) seq_id, (int) dft_pos_max, (int) dp.pos0,
                                (int) def.toks[0].pos, (int) def.toks.back().pos, (int) def.n_keep);
                    }
                    def.active = false;
                } else {
                    if (dp.pos0 != dft_pos_max + 1) {
                        SPC_WRN("draft_mtp: deferred catchup mismatch for seq=%d (dft_pos_max=%d, dp.pos0=%d, def_size=%zu, n_keep=%d)\n",
                                (int) seq_id, (int) dft_pos_max, (int) dp.pos0,
                                def.toks.size(), (int) def.n_keep);
                    }
                    def.active = false;
                }
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        // Lossless multi-branch DDTree-MTP (single-slot, KV-backed MTP)
        if (ddtree_enabled && n_drafting == 1) {
            llama_seq_id active_seq = -1;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    active_seq = seq_id;
                    break;
                }
            }
            const int32_t max_sibs = []() {
                const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_SIBS");
                return e ? std::max(1, std::min(4, std::atoi(e))) : 1;
            }();
            const bool seq_greedy_use_unroll = (active_seq >= 0 && unroll_kv &&
                backend_chain_mode[active_seq] == 1 && dparams[active_seq].result_q == nullptr &&
                max_sibs == 1 && params.p_min <= 0.0f);
            if (active_seq >= 0 && !seq_greedy_use_unroll &&
                (max_sibs == 1 || dparams[active_seq].result_parent != nullptr) &&
                dparams[active_seq].n_max >= 4) {
                auto & dp = dparams[active_seq];
                const int32_t max_B_cfg = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_B");
                    return e ? std::atoi(e) : 5;
                }();
                const int32_t max_depth = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_DEPTH");
                    return e ? std::max(2, std::min(6, std::atoi(e))) : 5;
                }();
                const int32_t max_per_lvl = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_PER_LVL");
                    return e ? std::max(1, std::min(8, std::atoi(e))) : 4;
                }();
                const float max_top1 = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MAX_TOP1");
                    return e ? (float) std::atof(e) : 0.90f;
                }();
                const float min_alt_p = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MIN_ALT_P");
                    return e ? (float) std::atof(e) : 0.08f;
                }();
                const float min_cum_p = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MIN_CUM_P");
                    return e ? (float) std::atof(e) : 0.25f;
                }();
                const float min_stop_p = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MIN_STOP_P");
                    return e ? (float) std::atof(e) : 0.28f;
                }();
                const int32_t min_depth = []() {
                    const char * e = std::getenv("LLAMA_MTP_DDTREE_MIN_DEPTH");
                    return e ? std::max(1, std::atoi(e)) : 1;
                }();
                const int32_t max_B = std::min<int32_t>({ dp.n_max, max_B_cfg, 15 });

                if (unroll_kv) {
                    llama_set_mtp_draft_steps(ctx_dft, 1);
                }

                const bool is_prob = (dp.result_q != nullptr);
                if (is_prob && dp.seed != LLAMA_DEFAULT_SEED && ddtree_seeds[active_seq] != dp.seed) {
                    ddtree_seeds[active_seq] = dp.seed;
                    ddtree_rngs[active_seq].seed(dp.seed ^ 0x9e3779b9u);
                }
                auto & rng = ddtree_rngs[active_seq];
                auto * smpl = smpls[active_seq].get();
                auto * mem_dft = llama_get_memory(ctx_dft);

                struct tnode {
                    llama_token tok;
                    int32_t     parent; // index in nodes[], 0 = root
                    int32_t     depth;  // 0 = root, 1..max_depth
                    float       cum_p;
                    std::vector<llama_token_data> q;
                };
                std::vector<tnode> nodes;
                nodes.reserve((size_t) max_B + 1);
                nodes.push_back({ dp.id_last, -1, 0, 1.0f, {} });

                std::vector<std::vector<float>> h_nodes((size_t) max_B + 1);
                const size_t row_bytes = (size_t) n_embd * sizeof(float);

                auto get_dist = [&](const llama_sampling_outputs * outputs, int32_t row_idx,
                                    std::vector<llama_token_data> & dist) {
                    common_sampler_sample_from_outputs(smpl, outputs, row_idx, true);
                    const auto * cur_p = common_sampler_get_candidates(smpl, true);
                    dist.assign(cur_p->data, cur_p->data + cur_p->size);
                    if (dist.empty()) {
                        return;
                    }
                    if (!is_prob) {
                        float max_l = dist[0].logit;
                        for (const auto & c : dist) {
                            if (c.logit > max_l) max_l = c.logit;
                        }
                        float sum = 0.0f;
                        for (auto & c : dist) {
                            c.p = std::exp(c.logit - max_l);
                            sum += c.p;
                        }
                        if (sum > 0.0f) {
                            const float inv = 1.0f / sum;
                            for (auto & c : dist) c.p *= inv;
                        }
                        std::sort(dist.begin(), dist.end(), [](const llama_token_data & a, const llama_token_data & b) {
                            return a.p > b.p;
                        });
                    } else {
                        float sum = 0.0f;
                        for (const auto & c : dist) sum += c.p;
                        if (sum > 0.0f) {
                            const float inv = 1.0f / sum;
                            for (auto & c : dist) c.p *= inv;
                        }
                    }
                };

                auto expand_parent = [&](int32_t parent_idx, const std::vector<llama_token_data> & dist,
                                         int32_t want_k, std::vector<tnode> & out_children) {
                    if (dist.empty() || want_k <= 0) {
                        return;
                    }
                    const float p_parent = nodes[parent_idx].cum_p;
                    const int32_t p_depth = nodes[parent_idx].depth;
                    if (!is_prob) {
                        const float top1_p = dist[0].p;
                        for (int32_t r = 0; r < want_k && r < (int32_t) dist.size(); ++r) {
                            if (r > 0 && (top1_p > max_top1 || dist[r].p < min_alt_p)) {
                                break;
                            }
                            const float cp = p_parent * dist[r].p;
                            if (r > 0 && cp < min_cum_p) {
                                break;
                            }
                            out_children.push_back({ dist[r].id, parent_idx, p_depth + 1, cp, {} });
                        }
                    } else {
                        float top1_p = 0.0f;
                        for (const auto & c : dist) {
                            if (c.p > top1_p) top1_p = c.p;
                        }
                        std::vector<llama_token_data> q_rem = dist;
                        float rem_mass = 1.0f;
                        std::uniform_real_distribution<float> uni(0.0f, 1.0f);
                        for (int32_t r = 0; r < want_k; ++r) {
                            if (r > 0) {
                                if (top1_p > max_top1 || rem_mass < min_alt_p || p_parent * rem_mass < min_cum_p) {
                                    break;
                                }
                            }
                            float ssum = 0.0f;
                            for (const auto & c : q_rem) ssum += c.p;
                            if (ssum <= 1e-7f) {
                                break;
                            }
                            std::vector<llama_token_data> q_cur;
                            q_cur.reserve(q_rem.size());
                            const float inv = 1.0f / ssum;
                            for (const auto & c : q_rem) {
                                if (c.p > 0.0f) {
                                    llama_token_data td = c;
                                    td.p = c.p * inv;
                                    q_cur.push_back(td);
                                }
                            }
                            if (q_cur.empty()) {
                                break;
                            }
                            const float u = uni(rng);
                            float acc = 0.0f;
                            size_t pick = q_cur.size() - 1;
                            for (size_t k = 0; k < q_cur.size(); ++k) {
                                acc += q_cur[k].p;
                                if (u <= acc) {
                                    pick = k;
                                    break;
                                }
                            }
                            const llama_token tok_x = q_cur[pick].id;
                            float orig_px = 0.0f;
                            for (auto & c : q_rem) {
                                if (c.id == tok_x) {
                                    orig_px = c.p;
                                    c.p = 0.0f;
                                    break;
                                }
                            }
                            rem_mass = std::max(0.0f, rem_mass - orig_px);
                            out_children.push_back({ tok_x, parent_idx, p_depth + 1, p_parent * orig_px, std::move(q_cur) });
                        }
                    }
                };

                // Depth 0: evaluate deferred catchup + root id_last in ctx_dft
                llama_set_skip_h_nextn_extract(ctx_dft, false);
                int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret == 0) {
                    const float * h0 = llama_get_embeddings_nextn_ith(ctx_dft, i_last[active_seq]);
                    h_nodes[0].resize(n_embd);
                    std::memcpy(h_nodes[0].data(), h0, row_bytes);

                    const auto * outputs = llama_get_sampling_outputs(ctx_dft);
                    std::vector<llama_token_data> dist0;
                    get_dist(outputs, i_last[active_seq], dist0);

                    const int32_t d1_budget = std::min<int32_t>({ max_sibs, max_per_lvl, max_B });
                    std::vector<tnode> cands;
                    expand_parent(0, dist0, d1_budget, cands);

                    if (cands.empty() && !dist0.empty()) {
                        cands.push_back({ dist0[0].id, 0, 1, dist0[0].p, is_prob ? dist0 : std::vector<llama_token_data>{} });
                    }
                    std::vector<int32_t> frontier;
                    for (auto & cn : cands) {
                        if ((int32_t) nodes.size() - 1 >= max_B) break;
                        const int32_t id_n = (int32_t) nodes.size();
                        nodes.push_back(std::move(cn));
                        frontier.push_back(id_n);
                    }

                    // Levels d = 1 .. max_depth - 1
                    for (int32_t d = 1; d < max_depth && !frontier.empty() && (int32_t) nodes.size() - 1 < max_B; ++d) {
                        if (d >= min_depth) {
                            float best_fp = 0.0f;
                            for (int32_t u : frontier) {
                                if (nodes[u].cum_p > best_fp) best_fp = nodes[u].cum_p;
                            }
                            if (best_fp < min_stop_p) {
                                break;
                            }
                        }
                        batch.clear();
                        std::vector<int32_t> frontier_batch_idx(frontier.size(), -1);
                        const bool is_last_expand = (d + 1 >= max_depth);

                        const bool is_linear_chain = ((int32_t) nodes.size() - 1 == d && frontier.size() == 1);
                        if (d == 1 || is_linear_chain) {
                            // Either depth 1 (KV ends at dp.pos0) or pure linear chain so far (KV ends at dp.pos0 + d - 1):
                            // no trim or ancestor re-eval needed!
                            int32_t tp_d[16];
                            for (size_t fi = 0; fi < frontier.size(); ++fi) {
                                const int32_t u = frontier[fi];
                                const int32_t bidx = batch.add(nodes[u].tok, dp.pos0 + d, active_seq, true);
                                batch.set_embd_state(bidx, { h_nodes[nodes[u].parent].data(), 1, (size_t) n_embd });
                                frontier_batch_idx[fi] = bidx;
                                tp_d[fi] = -1;
                            }
                            if (frontier.size() >= 2) {
                                llama_set_decode_tree(ctx_dft, tp_d, (int32_t) frontier.size());
                            }
                        } else {
                            llama_memory_seq_rm(mem_dft, active_seq, dp.pos0 + 1, -1);
                            const int32_t M = (int32_t) nodes.size() - 1;
                            int32_t tp_dft[16];
                            for (int32_t u = 1; u <= M; ++u) {
                                const bool is_f = (nodes[u].depth == d);
                                const int32_t bidx = batch.add(nodes[u].tok, dp.pos0 + nodes[u].depth, active_seq, is_f);
                                batch.set_embd_state(bidx, { h_nodes[nodes[u].parent].data(), 1, (size_t) n_embd });
                                tp_dft[u - 1] = (nodes[u].parent == 0) ? -1 : (nodes[u].parent - 1);
                                if (is_f) {
                                    for (size_t fi = 0; fi < frontier.size(); ++fi) {
                                        if (frontier[fi] == u) {
                                            frontier_batch_idx[fi] = bidx;
                                            break;
                                        }
                                    }
                                }
                            }
                            if (M >= 2) {
                                llama_set_decode_tree(ctx_dft, tp_dft, M);
                            }
                        }

                        llama_set_skip_h_nextn_extract(ctx_dft, is_last_expand);
                        ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                        llama_set_skip_h_nextn_extract(ctx_dft, false);
                        if (ret != 0) {
                            SPC_ERR("ddtree-mtp llama_process[d=%d] returned %d\n", d, ret);
                            break;
                        }

                        const auto * out_d = llama_get_sampling_outputs(ctx_dft);
                        if (!is_last_expand) {
                            for (size_t fi = 0; fi < frontier.size(); ++fi) {
                                const int32_t u = frontier[fi];
                                const float * hu = llama_get_embeddings_nextn_ith(ctx_dft, frontier_batch_idx[fi]);
                                h_nodes[u].resize(n_embd);
                                std::memcpy(h_nodes[u].data(), hu, row_bytes);
                            }
                        }

                        const int32_t rem = max_B - ((int32_t) nodes.size() - 1);
                        const int32_t lvl_cap = std::min<int32_t>(rem, is_last_expand ? rem : max_per_lvl);
                        std::vector<int32_t> next_frontier;

                        if (!is_prob) {
                            std::vector<tnode> pool;
                            for (size_t fi = 0; fi < frontier.size(); ++fi) {
                                const int32_t u = frontier[fi];
                                std::vector<llama_token_data> dist_u;
                                get_dist(out_d, frontier_batch_idx[fi], dist_u);
                                expand_parent(u, dist_u, max_sibs, pool);
                            }
                            std::sort(pool.begin(), pool.end(), [](const tnode & a, const tnode & b) {
                                return a.cum_p > b.cum_p;
                            });
                            for (auto & cn : pool) {
                                if ((int32_t) next_frontier.size() >= lvl_cap) break;
                                const float thresh = next_frontier.empty() ? (d >= min_depth ? min_stop_p : 0.0f) : min_cum_p;
                                if (cn.cum_p < thresh) break;
                                const int32_t id_n = (int32_t) nodes.size();
                                nodes.push_back(std::move(cn));
                                next_frontier.push_back(id_n);
                            }
                        } else {
                            std::vector<size_t> order(frontier.size());
                            std::iota(order.begin(), order.end(), 0);
                            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                                return nodes[frontier[a]].cum_p > nodes[frontier[b]].cum_p;
                            });
                            int32_t slots_left = lvl_cap;
                            for (size_t oi = 0; oi < order.size() && slots_left > 0; ++oi) {
                                const size_t fi = order[oi];
                                const int32_t u = frontier[fi];
                                const float p_thresh = (oi == 0) ? (d >= min_depth ? min_stop_p : 0.0f) : min_cum_p;
                                if (nodes[u].cum_p < p_thresh) {
                                    break;
                                }
                                const int32_t remaining_parents = (int32_t) (order.size() - oi);
                                int32_t want_u = (oi == 0 && slots_left >= 2 && remaining_parents <= slots_left - 1)
                                    ? std::min<int32_t>(max_sibs, slots_left - (remaining_parents - 1))
                                    : 1;
                                want_u = std::max<int32_t>(1, std::min<int32_t>(want_u, slots_left));
                                std::vector<llama_token_data> dist_u;
                                get_dist(out_d, frontier_batch_idx[fi], dist_u);
                                std::vector<tnode> ch;
                                expand_parent(u, dist_u, want_u, ch);
                                for (auto & cn : ch) {
                                    if (slots_left <= 0) break;
                                    const int32_t id_n = (int32_t) nodes.size();
                                    nodes.push_back(std::move(cn));
                                    next_frontier.push_back(id_n);
                                    --slots_left;
                                }
                            }
                        }
                        frontier = std::move(next_frontier);
                    }

                    // DFS-reorder drafted nodes [1..B] so children follow parents
                    const int32_t B = (int32_t) nodes.size() - 1;
                    if (B >= params.n_min && B > 0) {
                        std::vector<std::vector<int32_t>> adj(nodes.size());
                        for (int32_t u = 1; u <= B; ++u) {
                            adj[nodes[u].parent].push_back(u);
                        }
                        int32_t n_forks = 0;
                        for (size_t u = 0; u < nodes.size(); ++u) {
                            if (adj[u].size() > 1) {
                                n_forks += (int32_t) adj[u].size() - 1;
                            }
                        }

                        std::vector<int32_t> dfs_order;
                        dfs_order.reserve((size_t) B + 1);
                        std::vector<int32_t> dfs_id(nodes.size(), -1);
                        auto dfs = [&](auto && self, int32_t u) -> void {
                            dfs_id[u] = (int32_t) dfs_order.size();
                            dfs_order.push_back(u);
                            for (int32_t c : adj[u]) {
                                self(self, c);
                            }
                        };
                        dfs(dfs, 0);

                        auto & res = *dp.result;
                        res.clear();
                        res.reserve((size_t) B);
                        if (is_prob) {
                            dp.result_q->clear();
                            dp.result_q->reserve((size_t) B);
                        }
                        if (n_forks > 0 && dp.result_parent != nullptr) {
                            dp.result_parent->clear();
                            dp.result_parent->reserve((size_t) B);
                        }
                        for (int32_t oi = 1; oi <= B; ++oi) {
                            const int32_t u = dfs_order[oi];
                            res.push_back(nodes[u].tok);
                            if (is_prob) {
                                dp.result_q->push_back(std::move(nodes[u].q));
                            }
                            if (n_forks > 0 && dp.result_parent != nullptr) {
                                dp.result_parent->push_back(dfs_id[nodes[u].parent]);
                            }
                        }

                        if (n_forks > 0) {
                            auto & ts = tree_st[active_seq];
                            ts.active     = true;
                            ts.root_tok   = dp.id_last;
                            ts.pos0       = dp.pos0;
                            ts.draft_toks = res;
                            ts.root_h     = pending_h[active_seq];
                            verify_h_rows[active_seq] = 0;
                        }
                    }
                } else {
                    SPC_ERR("ddtree-mtp llama_process[d=0] returned %d\n", ret);
                }
                return;
            }
        }

        // Fast path: unroll greedy steps in a single graph (or 2-stage adaptive unroll for KV-backed MTP)
        const int32_t eff_lin_n_max = is_mem_shared ? params.n_max : lin_n_max;
        const bool unroll_adapt_cfg = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_ADAPT");
            if (e) return std::atoi(e) != 0;
            return !is_mem_shared && this->params.n_max >= 3;
        }();
        const int32_t unroll_max_b = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_MAX_B");
            return e ? std::max(2, std::min(8, std::atoi(e))) : std::min<int32_t>(this->params.n_max, 8);
        }();
        const int32_t unroll_k1_cfg = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_K1");
            return e ? std::max(2, std::min(8, std::atoi(e))) : 3;
        }();
        const int32_t unroll_k2_cfg = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_K2");
            return e ? std::max(1, std::min(6, std::atoi(e))) : 3;
        }();
        const int32_t unroll_min_b = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_MIN_B");
            return e ? std::max(1, std::atoi(e)) : 1;
        }();
        const float unroll_stop_p = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_STOP_P");
            return e ? (float) std::atof(e) : 0.22f;
        }();
        const float unroll_ext_p = [&]() {
            const char * e = std::getenv("LLAMA_MTP_UNROLL_EXT_P");
            return e ? (float) std::atof(e) : 0.60f;
        }();
        const int32_t target_max_k = (unroll_kv && unroll_adapt_cfg)
            ? std::min<int32_t>(this->params.n_max, unroll_max_b)
            : eff_lin_n_max;
        const int32_t stage1_k = (unroll_kv && unroll_adapt_cfg)
            ? std::min<int32_t>(target_max_k, unroll_k1_cfg)
            : target_max_k;
        if (((unroll_greedy && is_mem_shared && batch.size() == 1) ||
             (unroll_kv && !is_mem_shared && stage1_k >= 2 && batch.size() + (stage1_k - 1) <= (int) llama_n_ubatch(ctx_dft))) &&
            n_drafting == 1 && params.p_min <= 0.0f) {
            llama_seq_id active_seq = -1;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (drafting[seq_id]) {
                    active_seq = seq_id;
                    break;
                }
            }
            if (active_seq >= 0 && backend_chain_mode[active_seq] == 1 && dparams[active_seq].result_q == nullptr) {
                const auto & dp = dparams[active_seq];
                const int32_t dp_max_k = std::min<int32_t>(dp.n_max, target_max_k);
                const int32_t k1 = std::min<int32_t>(dp_max_k, stage1_k);
                if (unroll_kv) {
                    for (int32_t s = 1; s < k1; ++s) {
                        const int32_t pidx = batch.add(dp.id_last, dp.pos0 + s, active_seq, false);
                        batch.set_embd_state(pidx, { pending_h[active_seq].data(), 1, (size_t) n_embd });
                    }
                }
                const bool may_extend = unroll_kv && unroll_adapt_cfg && (k1 < dp_max_k);
                llama_set_mtp_draft_steps(ctx_dft, k1);
                llama_set_skip_h_nextn_extract(ctx_dft, !may_extend);
                const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                llama_set_skip_h_nextn_extract(ctx_dft, false);
                if (ret == 0) {
                    int32_t n_tok = 0, n_prob = 0;
                    const llama_token * toks  = llama_get_mtp_draft_tokens(ctx_dft, &n_tok);
                    const float       * probs = llama_get_mtp_draft_probs (ctx_dft, &n_prob);
                    const bool have_probs = unroll_adapt_cfg && (probs != nullptr) && (n_prob == n_tok);
                    auto & result = *dp.result;
                    float cum_p = 1.0f;
                    int32_t kept = 0;
                    for (int32_t k = 0; k < n_tok; ++k) {
                        if (have_probs) {
                            cum_p *= probs[k];
                            if (k >= unroll_min_b && cum_p < unroll_stop_p) {
                                break;
                            }
                        }
                        result.push_back(toks[k]);
                        ++kept;
                    }
                    if (may_extend && have_probs && kept == n_tok && n_tok == k1 && cum_p >= unroll_ext_p) {
                        const float * h_k1_ptr = llama_get_embeddings_nextn_ith(ctx_dft, i_last[active_seq]);
                        if (h_k1_ptr != nullptr) {
                            std::vector<float> h_k1(h_k1_ptr, h_k1_ptr + n_embd);
                            const int32_t k2 = std::min<int32_t>(dp_max_k - k1, unroll_k2_cfg);
                            const llama_token last_tok = toks[k1 - 1];
                            batch.clear();
                            const int32_t b0 = batch.add(last_tok, dp.pos0 + k1, active_seq, true);
                            batch.set_embd_state(b0, { h_k1.data(), 1, (size_t) n_embd });
                            for (int32_t s = 1; s < k2; ++s) {
                                const int32_t pidx = batch.add(last_tok, dp.pos0 + k1 + s, active_seq, false);
                                batch.set_embd_state(pidx, { h_k1.data(), 1, (size_t) n_embd });
                            }
                            llama_set_mtp_draft_steps(ctx_dft, k2);
                            llama_set_skip_h_nextn_extract(ctx_dft, true);
                            const int ret2 = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                            llama_set_skip_h_nextn_extract(ctx_dft, false);
                            if (ret2 == 0) {
                                if (k2 >= 2) {
                                    int32_t n_tok2 = 0, n_prob2 = 0;
                                    const llama_token * toks2  = llama_get_mtp_draft_tokens(ctx_dft, &n_tok2);
                                    const float       * probs2 = llama_get_mtp_draft_probs (ctx_dft, &n_prob2);
                                    const bool hp2 = (probs2 != nullptr && n_prob2 == n_tok2);
                                    for (int32_t k = 0; k < n_tok2; ++k) {
                                        if (hp2) {
                                            cum_p *= probs2[k];
                                            if (cum_p < unroll_stop_p) {
                                                break;
                                            }
                                        }
                                        result.push_back(toks2[k]);
                                    }
                                } else {
                                    result.push_back(llama_get_sampled_token_ith(ctx_dft, b0));
                                }
                            }
                        }
                    }
                    if (result.size() < (size_t) params.n_min) {
                        result.clear();
                    }
                    return;
                }
                SPC_ERR("unrolled llama_process returned %d\n", ret);
                return;
            }
        }
        if (unroll_greedy || unroll_kv) {
            llama_set_mtp_draft_steps(ctx_dft, 1);
        }

        const int n_drafting_init = n_drafting;
        const float prob_stop_p_cfg = []() {
            const char * e = std::getenv("LLAMA_MTP_PROB_STOP_P");
            return e ? (float) std::atof(e) : 0.32f;
        }();
        // Keep uniform draft length across concurrent active sequences so equal_seqs() models (e.g. NemoChonk) verify in 1 ubatch.
        const float prob_stop_p = (n_drafting_init > 1) ? 0.0f : prob_stop_p_cfg;
        const int32_t prob_min_b = []() {
            const char * e = std::getenv("LLAMA_MTP_PROB_MIN_B");
            return e ? std::max(1, std::atoi(e)) : 1;
        }();
        std::vector<float> seq_cum_p(n_seq, 1.0f);

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            const bool is_final_step = (i + 1 >= eff_lin_n_max);
            llama_set_skip_h_nextn_extract(ctx_dft, is_final_step);
            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            llama_set_skip_h_nextn_extract(ctx_dft, false);
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            const auto * outputs = llama_get_sampling_outputs(ctx_dft);

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto & dp = dparams.at(seq_id);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);
                llama_token id = LLAMA_TOKEN_NULL;

                if (backend_chain_mode[seq_id] == 1 && params.p_min <= 0.0f && dp.result_q == nullptr) {
                    id = llama_get_sampled_token_ith(ctx_dft, i_last[seq_id]);
                } else {
                    auto * smpl = smpls[seq_id].get();

                    const llama_token id_sampled = common_sampler_sample_from_outputs(smpl, outputs, i_last[seq_id], true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    // add drafted token for each sequence
                    id = dp.result_q ? id_sampled : cur_p->data[0].id;

                    // only collect very high-confidence draft tokens
                    if (cur_p->data[0].p < params.p_min) {
                        drafting[seq_id] = false;
                        n_drafting--;

                        continue;
                    }

                    common_sampler_accept(smpl, id, true);

                    if (dp.result_q) {
                        dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                        if (prob_stop_p > 0.0f) {
                            float p_sum = 0.0f, p_id = 0.0f;
                            for (size_t k = 0; k < cur_p->size; ++k) {
                                p_sum += cur_p->data[k].p;
                                if (cur_p->data[k].id == id) {
                                    p_id = cur_p->data[k].p;
                                }
                            }
                            seq_cum_p[seq_id] *= (p_sum > 0.0f ? p_id / p_sum : 0.0f);
                        }
                    }
                }

                auto & result = *dp.result;

                result.push_back(id);

                const bool prob_early_stop = dp.result_q != nullptr && prob_stop_p > 0.0f &&
                    (int) result.size() >= prob_min_b && seq_cum_p[seq_id] < prob_stop_p;
                if (eff_lin_n_max <= (int) result.size() || prob_early_stop) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        if (defer_catchup && deferred[seq_id].active) {
            deferred[seq_id].n_keep = std::min<int32_t>((int32_t) n_accepted + 1, (int32_t) deferred[seq_id].toks.size());
        }
        if (dev_rows && !(defer_catchup && deferred[seq_id].active)) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        data.resize(row_bytes);
        std::memcpy(data.data(), pending_h[seq_id].data(), row_bytes);
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        if (data.size() != row_bytes) {
            return;
        }
        deferred[seq_id].active = false;
        tree_st[seq_id].active = false;
        std::memcpy(pending_h[seq_id].data(), data.data(), row_bytes);
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    int32_t get_swa_bound() const override { return -1; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    int32_t get_swa_bound() const override { return -1; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;
    uint64_t mod_gen = 0;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // generation of shared mod table when i_last was indexed
        uint64_t mod_gen = 0;

        // anchor tokens at prompt[i_last .. i_last + n) to verify append-only continuations in O(1)
        std::vector<llama_token> tail_anchor;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    // Lossless SuffixDecoding (arXiv:2411.04975) + tau-gated hybrid (arXiv:2604.05417)
    static constexpr uint32_t SFX_K         = 6;
    static constexpr uint32_t SFX_RING_SIZE = 262144u;
    static constexpr uint32_t SFX_RING_MASK = SFX_RING_SIZE - 1u;
    static constexpr uint32_t SFX_TBL_SIZE  = 262144u;
    static constexpr uint32_t SFX_TBL_MASK  = SFX_TBL_SIZE - 1u;
    struct sfx_bucket {
        uint64_t hash = 0;
        uint32_t pos[4] = { 0, 0, 0, 0 };
        uint8_t  cnt = 0;
    };
    std::vector<llama_token> sfx_ring;
    std::vector<sfx_bucket>  sfx_tbl;
    uint32_t                 sfx_head = 0;
    std::vector<size_t>      sfx_indexed_len;

    static inline uint64_t sfx_hash6(const llama_token * t) {
        uint64_t h = 0xcbf29ce484222325ULL;
        for (uint32_t i = 0; i < SFX_K; ++i) {
            h ^= (uint64_t) (uint32_t) t[i] + 0x9e3779b97f4a7c15ULL;
            h *= 0x100000001b3ULL;
        }
        return h ? h : 1ULL;
    }

    void sfx_append_slice(const llama_token * data, size_t len) {
        if (len == 0) return;
        const size_t start = len > SFX_RING_SIZE / 2 ? len - SFX_RING_SIZE / 2 : 0;
        for (size_t i = start; i < len; ++i) {
            const uint32_t abs_pos = sfx_head;
            sfx_ring[abs_pos & SFX_RING_MASK] = data[i];
            sfx_head++;
            if (i >= SFX_K - 1 && abs_pos >= SFX_K - 1) {
                llama_token key[SFX_K];
                for (uint32_t k = 0; k < SFX_K; ++k) {
                    key[k] = sfx_ring[(abs_pos - (SFX_K - 1) + k) & SFX_RING_MASK];
                }
                const uint64_t h = sfx_hash6(key);
                auto & b = sfx_tbl[(uint32_t) (h ^ (h >> 32)) & SFX_TBL_MASK];
                if (b.hash != h) {
                    b.hash = h;
                    b.pos[0] = abs_pos + 1;
                    b.pos[1] = b.pos[2] = b.pos[3] = 0;
                    b.cnt = 1;
                } else {
                    b.pos[3] = b.pos[2];
                    b.pos[2] = b.pos[1];
                    b.pos[1] = b.pos[0];
                    b.pos[0] = abs_pos + 1;
                    if (b.cnt < 4) b.cnt++;
                }
            }
        }
    }

    void sfx_try_draft(const llama_tokens & prompt, llama_token id_last, int32_t lim, llama_tokens & result) {
        static const bool sfx_en = []() {
            const char * e = std::getenv("LLAMA_SPEC_SUFFIX");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (!sfx_en || prompt.size() < SFX_K - 1 || lim < 4 || sfx_head < SFX_K + 4) {
            return;
        }
        llama_token tail[32];
        const uint32_t tail_len = (uint32_t) std::min<size_t>(32, prompt.size() + 1);
        for (uint32_t i = 0; i + 1 < tail_len; ++i) {
            tail[i] = prompt[prompt.size() - (tail_len - 1) + i];
        }
        tail[tail_len - 1] = id_last;

        const uint64_t h = sfx_hash6(tail + (tail_len - SFX_K));
        const auto & b = sfx_tbl[(uint32_t) (h ^ (h >> 32)) & SFX_TBL_MASK];
        if (b.hash != h || b.cnt == 0) {
            return;
        }

        uint32_t best_match_len = 0;
        uint32_t best_next_pos  = 0;
        uint32_t valid_occ      = 0;
        llama_token next_toks[4];

        const uint32_t min_live = sfx_head > SFX_RING_SIZE - 64 ? sfx_head - (SFX_RING_SIZE - 64) : 0;
        for (uint8_t c = 0; c < b.cnt; ++c) {
            if (b.pos[c] == 0) continue;
            const uint32_t end_abs = b.pos[c] - 1;
            if (end_abs < min_live + 32 || end_abs + 4 >= sfx_head) continue;
            uint32_t mlen = 0;
            while (mlen < tail_len && end_abs >= min_live + mlen &&
                   sfx_ring[(end_abs - mlen) & SFX_RING_MASK] == tail[tail_len - 1 - mlen]) {
                mlen++;
            }
            if (mlen < SFX_K) continue;
            next_toks[valid_occ] = sfx_ring[(end_abs + 1) & SFX_RING_MASK];
            if (mlen > best_match_len) {
                best_match_len = mlen;
                best_next_pos  = end_abs + 1;
            }
            valid_occ++;
        }
        if (valid_occ == 0) return;

        const llama_token best_tok = sfx_ring[best_next_pos & SFX_RING_MASK];
        uint32_t agree = 0;
        for (uint32_t i = 0; i < valid_occ; ++i) {
            if (next_toks[i] == best_tok) agree++;
        }
        const float conf = (float) agree / (float) valid_occ;

        if (best_match_len < 12 && !(best_match_len >= 8 && valid_occ >= 3 && conf >= 0.90f)) {
            return;
        }

        const int32_t max_sfx = std::min<int32_t>(lim, best_match_len >= 16 ? 16 : 10);
        const uint32_t avail  = sfx_head > best_next_pos ? sfx_head - best_next_pos : 0;
        const int32_t n_emit  = std::min<int32_t>(max_sfx, (int32_t) avail);
        if (n_emit < 4) return;

        result.resize(n_emit);
        for (int32_t i = 0; i < n_emit; ++i) {
            result[i] = sfx_ring[(best_next_pos + (uint32_t) i) & SFX_RING_MASK];
        }
    }

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
        sfx_ring.resize(SFX_RING_SIZE, -1);
        sfx_tbl.resize(SFX_TBL_SIZE);
        sfx_indexed_len.assign(n_seq, 0);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            sinfo.i_last = 0;
            sinfo.tail_anchor.clear();
            return;
        }

        const size_t end_i = prompt.size() - n;
        size_t start_i = 0;

        // Incremental fast path: when a turn extends the previous prompt and the shared table
        // was not reset, index only newly appended tail tokens instead of re-hashing 0..n_ctx.
        if (sinfo.mod_gen == mod_gen &&
            sinfo.i_last > 0 &&
            sinfo.i_last <= end_i &&
            sinfo.tail_anchor.size() == n &&
            std::memcmp(prompt.data() + sinfo.i_last, sinfo.tail_anchor.data(), n * sizeof(llama_token)) == 0) {
            start_i = sinfo.i_last;
        }

        constexpr size_t max_index_window = 262144;
        if (end_i > start_i + max_index_window) {
            start_i = end_i - max_index_window;
        }

        constexpr double f_thold = 0.25;
        const size_t max_used = (size_t) (f_thold * (double) mod.size());
        if (mod.get_used() + (end_i - start_i) > max_used) {
            const double f = (double) mod.get_used() / (double) mod.size();
            SPC_WRN("ngram_mod occupancy %.2f would exceed threshold (%.2f) - resetting before indexing recent window\n", f, f_thold);
            mod.reset();
            ++mod_gen;
            start_i = end_i > max_index_window ? (end_i - max_index_window) : 0;
        }

        for (size_t i = start_i; i < end_i; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = end_i;
        sinfo.mod_gen = mod_gen;
        sinfo.tail_anchor.assign(prompt.data() + end_i, prompt.data() + end_i + n);
        sfx_append_slice(prompt.data(), prompt.size());
        sfx_indexed_len[seq_id] = prompt.size();

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f), indexed %zu tokens\n", mod.get_used(), mod.size(), f, end_i - start_i);
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            const size_t end_i = cur_len - n;
            const size_t start_i = (sinfo.mod_gen == mod_gen && sinfo.i_last <= end_i) ? sinfo.i_last : (end_i > 262144 ? end_i - 262144 : 0);
            for (size_t i = start_i; i < end_i; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = end_i;
            sinfo.mod_gen = mod_gen;
            sinfo.tail_anchor.assign(prompt.data() + end_i, prompt.data() + end_i + n);
        }

        if (cur_len > sfx_indexed_len[seq_id]) {
            const size_t prev = sfx_indexed_len[seq_id];
            sfx_append_slice(prompt.data() + prev, cur_len - prev);
            sfx_indexed_len[seq_id] = cur_len;
        }

        const int lim = dparams.n_max > 0 ? std::min<int>(params.n_max, dparams.n_max) : params.n_max;
        if (lim < params.n_min) {
            result.clear();
            sfx_try_draft(prompt, dparams.id_last, dparams.n_max > 0 ? dparams.n_max : params.n_max, result);
            sinfo.n_draft_last = result.size();
            return;
        }

        result.resize(n + lim);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < lim; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    sfx_try_draft(prompt, dparams.id_last, lim, result);
                    sinfo.n_draft_last = result.size();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // Bucket long ngram-mod drafts to multiple-of-16 verification shapes (1 + n_draft in {48, 64})
        // so repeated prompt-lookup bursts reuse cached backend scheduler plans with zero graph reallocs.
        static const bool ngram_bucket = []() {
            const char * e = std::getenv("LLAMA_NGRAM_BUCKET");
            return e ? (std::atoi(e) != 0) : true;
        }();
        if (ngram_bucket && result.size() >= 47) {
            const size_t snapped = result.size() >= 63 ? 63 : 47;
            result.resize(snapped);
        }

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    int32_t get_swa_bound() const override { return -1; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    ++mod_gen;
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                    sinfo.tail_anchor.clear();
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    int32_t get_swa_bound() const override { return -1; }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    uint16_t n_draft = 8; // TODO get from config?

    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, n_draft);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str()));

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

int32_t common_speculative_n_max(const common_params_speculative * spec) {
    int32_t n_max = 0;

    for (const auto type : spec->types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                n_max = std::max(n_max, std::max(0, spec->draft.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                n_max = std::max(n_max, (int32_t) spec->ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                n_max = std::max(n_max, (int32_t) spec->ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                n_max = std::max(n_max, std::max(0, spec->ngram_mod.n_max));
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                n_max = std::max(n_max, (int32_t) 8);
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return n_max;
}

int32_t common_speculative_n_max(const common_speculative * spec) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // result still carries draft.mparams, so enable load_mtp explicitly for the draft model
    const bool spec_mtp = std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();
    if (spec_mtp) {
        result.load_mtp = true;
    }

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    const bool has_mtp_tree = !has_block_draft && params_spec.n_max >= 4 &&
        std::any_of(params.speculative.types.begin(), params.speculative.types.end(), [](auto t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
        });
    if (has_block_draft || has_mtp_tree) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DDTree-MTP batches <= 16 frontier nodes
        const int32_t per_seq = has_block_draft
            ? std::max(1, params_spec.n_max + 1)
            : std::min<int32_t>(16, std::max(1, params_spec.n_max + 1));
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 13);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                switch (type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram = */ ngram_size_key,
                    /* .size_mgram = */ mgram_size_value
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

bool common_speculative_need_prompt(const common_speculative * spec) {
    if (spec == nullptr) {
        return false;
    }
    for (const auto & impl : spec->impls) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                break;
            default:
                return true;
        }
    }
    return false;
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin(seq_id, prompt);
        impl->n_call_begin++;
    }
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

int32_t common_speculative_swa_bound(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return 0;
    }

    int32_t max_bound = 0;
    for (const auto & impl : spec->impls) {
        const int32_t b = impl->get_swa_bound();
        if (b == 0) {
            return 0;
        }
        if (b > 0) {
            max_bound = std::max(max_bound, b);
        }
    }

    return max_bound;
}

bool common_speculative_process_rows(
        common_speculative * spec,
        llama_seq_id seq_id,
        const std::vector<int32_t> & rows,
        const std::vector<llama_pos> & positions) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process_rows(seq_id, rows, positions);
    }

    return result;
}

void common_speculative_draft(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    int n_drafting_total = 0;
    for (const auto & dp : dparams) {
        if (dp.drafting) {
            n_drafting_total++;
        }
    }
    int32_t neural_n_max = 0;
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE &&
            impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K &&
            impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V &&
            impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_MOD &&
            impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_CACHE) {
            int32_t eff_max = impl->n_max;
            if (impl->type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 && n_drafting_total >= 2) {
                eff_max = common_dflash2_multi_cap(n_drafting_total, eff_max);
            }
            neural_n_max = std::max(neural_n_max, eff_max);
        }
    }
    std::vector<int32_t> saved_n_max;
    if (n_drafting_total >= 2 && neural_n_max > 0) {
        saved_n_max.resize(dparams.size());
        for (size_t i = 0; i < dparams.size(); ++i) {
            saved_n_max[i] = dparams[i].n_max;
            if (dparams[i].drafting) {
                dparams[i].n_max = (dparams[i].n_max > 0) ? std::min(dparams[i].n_max, neural_n_max) : neural_n_max;
            }
        }
    }

    for (auto & impl : spec->impls) {
        // When multiple sequences are drafting concurrently alongside a neural drafter, cap outlier ngram lengths
        // to neural_n_max so equal_seqs() targets do not split the verify batch into sequential passes.
        const bool cap_multi_ngram = (n_drafting_total > 1 && neural_n_max > 0 &&
                                      impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams);
            impl->n_call_draft++;
        }
        if (cap_multi_ngram) {
            for (auto & dp : dparams) {
                if (dp.drafting && dp.result && (int32_t) dp.result->size() > neural_n_max) {
                    dp.result->resize(neural_n_max);
                }
            }
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                if (dp.n_max > 0) {
                    if (!result.empty() && (int) result.size() > dp.n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", dp.n_max);
                        result.resize(dp.n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    if (!saved_n_max.empty()) {
        for (size_t i = 0; i < dparams.size(); ++i) {
            dparams[i].n_max = saved_n_max[i];
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];

        if (dp.drafting) {
            dp.drafting = false;
        }
    }
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted, bool external) {
    if (spec == nullptr) {
        return;
    }

    if (external) {
        for (auto & impl_other : spec->impls) {
            impl_other->accept(seq_id, n_accepted, true);
        }
        return;
    }

    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
void common_speculative_flush(common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->flush(seq_id);
    }
}

bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
