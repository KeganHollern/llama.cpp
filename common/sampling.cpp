#include "sampling.h"
#include "../src/llama-context.h"

#include "common.h"
#include "fit.h"
#include "log.h"
#include "reasoning-budget.h"

#include "ggml.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#endif
#endif
#include <cstring>
#include <random>
#include <unordered_map>
#include <vector>

// the ring buffer works similarly to std::deque, but with a fixed capacity
// TODO: deduplicate with llama-impl.h
template<typename T>
struct ring_buffer {
    ring_buffer(size_t cap) : capacity(cap), data(cap) {}

    T & front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    const T & front() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[first];
    }

    T & back() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    const T & back() const {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        return data[pos];
    }

    void push_back(const T & value) {
        if (sz == capacity) {
            // advance the start when buffer is full
            first = (first + 1) % capacity;
        } else {
            sz++;
        }
        data[pos] = value;
        pos = (pos + 1) % capacity;
    }

    T pop_front() {
        if (sz == 0) {
            throw std::runtime_error("ring buffer is empty");
        }
        T value = data[first];
        first = (first + 1) % capacity;
        sz--;
        return value;
    }

    const T & rat(size_t i) const {
        if (i >= sz) {
            throw std::runtime_error("ring buffer: index out of bounds");
        }
        return data[(first + sz - i - 1) % capacity];
    }

    std::vector<T> to_vector() const {
        std::vector<T> result;
        result.reserve(sz);
        for (size_t i = 0; i < sz; i++) {
            result.push_back(data[(first + i) % capacity]);
        }
        return result;
    }

    void clear() {
        // here only reset the status of the buffer
        sz = 0;
        first = 0;
        pos = 0;
    }

    bool empty() const {
        return sz == 0;
    }

    size_t size() const {
        return sz;
    }

    size_t capacity = 0;
    size_t sz = 0;
    size_t first = 0;
    size_t pos = 0;
    std::vector<T> data;
};

struct common_sampler {
    common_params_sampling params;

    struct llama_sampler * grmr;
    struct llama_sampler * rbudget;
    struct llama_sampler * chain;

    ring_buffer<llama_token> prev;

    std::vector<llama_token_data> cur;

    llama_token_data_array cur_p;

    // for rejection sampling; independent of the draft, or the target distribution is not preserved
    std::mt19937 rng;

    void reset() {
        prev.clear();

        llama_sampler_reset(chain);
    }

    void set_logits(int n_vocab, const llama_sampling_output_view & output) {
        const float *       sampled_probs  = output.probs;
        const float *       sampled_logits = output.sampled_logits;
        const llama_token * sampled_ids    = output.candidates;

        if (sampled_probs) {
            const uint32_t sampled_probs_count = output.n_probs;
            cur.resize(sampled_probs_count);
            for (uint32_t i = 0; i < sampled_probs_count; ++i) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], sampled_probs[i]};
            }
        } else if (sampled_logits) {
            const uint32_t sampled_logits_count = output.n_logits;
            cur.resize(sampled_logits_count);
            for (uint32_t i = 0; i < sampled_logits_count; i++) {
                cur[i] = llama_token_data{sampled_ids[i], sampled_logits[i], 0.0f};
            }
        } else {
            const auto * logits = output.logits;
            GGML_ASSERT(logits != nullptr);
            cur.resize(n_vocab);
            for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
                cur[token_id] = llama_token_data{token_id, logits[token_id], 0.0f};
            }
        }

        cur_p = { cur.data(), cur.size(), -1, false };
    }

    void set_raw_logits(int n_vocab, const float * raw_logits) {
        GGML_ASSERT(raw_logits != nullptr);
        cur.resize(n_vocab);
        for (llama_token token_id = 0; token_id < n_vocab; token_id++) {
            cur[token_id] = llama_token_data{token_id, raw_logits[token_id], 0.0f};
        }
        cur_p = { cur.data(), cur.size(), -1, false };
    }

    common_time_meas tm() {
        return common_time_meas(t_total_us, params.no_perf);
    }

    mutable int64_t t_total_us = 0;
};

std::string common_params_sampling::print() const {
    char result[1024];

    snprintf(result, sizeof(result),
            "\trepeat_last_n = %d, repeat_penalty = %.3f, frequency_penalty = %.3f, presence_penalty = %.3f\n"
            "\tdry_multiplier = %.3f, dry_base = %.3f, dry_allowed_length = %d, dry_penalty_last_n = %d\n"
            "\ttop_k = %d, top_p = %.3f, min_p = %.3f, xtc_probability = %.3f, xtc_threshold = %.3f, typical_p = %.3f, top_n_sigma = %.3f, temp = %.3f\n"
            "\tmirostat = %d, mirostat_lr = %.3f, mirostat_ent = %.3f, adaptive_target = %.3f, adaptive_decay = %.3f",
            penalty_last_n, penalty_repeat, penalty_freq, penalty_present,
            dry_multiplier, dry_base, dry_allowed_length, dry_penalty_last_n,
            top_k, top_p, min_p, xtc_probability, xtc_threshold, typ_p, top_n_sigma, temp,
            mirostat, mirostat_eta, mirostat_tau, adaptive_target, adaptive_decay);

    return std::string(result);
}

struct common_sampler * common_sampler_init(
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (!common_grammar_value(params.grammar).empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }
    llama_sampler_chain_params lparams = llama_sampler_chain_default_params();

    lparams.no_perf = params.no_perf;

    llama_sampler * grmr = nullptr;
    llama_sampler * rbudget = nullptr;
    llama_sampler * chain = llama_sampler_chain_init(lparams);

    std::vector<llama_sampler *> samplers;

    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
        grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
        throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif // LLAMA_USE_LLGUIDANCE
    } else {
        std::vector<std::string> trigger_patterns;
        std::vector<llama_token> trigger_tokens;
        for (const auto & trigger : params.grammar_triggers) {
            switch (trigger.type) {
                case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                {
                    const auto & word = trigger.value;
                    trigger_patterns.push_back(regex_escape(word));
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                {
                    trigger_patterns.push_back(trigger.value);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                {
                    const auto & pattern = trigger.value;
                    std::string anchored = "^$";
                    if (!pattern.empty()) {
                        anchored = (pattern.front() != '^' ? "^" : "")
                            + pattern
                            + (pattern.back() != '$' ? "$" : "");
                    }
                    trigger_patterns.push_back(anchored);
                    break;
                }
                case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                {
                    const auto token = trigger.token;
                    trigger_tokens.push_back(token);
                    break;
                }
                default:
                    throw std::runtime_error(
                        "unknown grammar trigger type: " + std::to_string(trigger.type));
            }
        }

        std::vector<const char *> trigger_patterns_c;
        trigger_patterns_c.reserve(trigger_patterns.size());
        for (const auto & regex : trigger_patterns) {
            trigger_patterns_c.push_back(regex.c_str());
        }

        if (!grammar_str.empty()) {
             if (params.grammar_lazy) {
                 grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                         trigger_patterns_c.data(), trigger_patterns_c.size(),
                         trigger_tokens.data(), trigger_tokens.size());
             } else {
                 grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
             }
        }
    }
    if (!grmr && !grammar_str.empty()) {
        throw std::runtime_error("failed to parse grammar");
    }

    // Compute prefill tokens from the generation prompt
    std::vector<llama_token> prefill_tokens;
    if (!params.generation_prompt.empty()) {
        GGML_ASSERT(vocab != nullptr);
        auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
        for (size_t i = 0; i < tokens.size(); i++) {
            std::string piece = common_token_to_piece(vocab, tokens[i], true);
            if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                // Some tokenizers will add a space before the first special token, need to exclude
                continue;
            }
            LOG_DBG("%s: prefill token: %d = %s\n", __func__, tokens[i], piece.c_str());
            prefill_tokens.push_back(tokens[i]);
        }
    }

    // Feed generation prompt tokens to the grammar sampler so it advances past
    // tokens the template already placed in the prompt.
    // Only applies to output-format and tool-call grammars; user-supplied grammars must not be prefilled.
    if (grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
        try {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(grmr, token);
                LOG_DBG("%s: grammar accepted prefill token (%d)\n", __func__, token);
            }
        } catch (std::exception &e) {
            LOG_ERR("%s: error initializing grammar sampler for grammar:\n%s\n\nGeneration prompt:\n'%s'\n", __func__,
                common_grammar_value(params.grammar).c_str(), params.generation_prompt.c_str());
            throw e;
        }
    }

    // reasoning budget sampler (skip when budget is unlimited unless a lazy grammar is active, which needs rbudget for thinking-block suppression)
    if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() && (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
        rbudget = common_reasoning_budget_init(
            vocab,
            {params.reasoning_budget_start},
            params.reasoning_budget_end,
            params.reasoning_budget_forced,
            params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);

        for (const auto & token : prefill_tokens) {
            llama_sampler_accept(rbudget, token);
            LOG_DBG("%s: reasoning-budget accepted prefill token (%d)\n", __func__, token);
        }
    }

    // logit bias: user biases + model suppress tokens (-INFINITY)
    {
        std::vector<llama_logit_bias> merged = params.logit_bias;

        int32_t n_suppress = 0;
        const llama_token * suppress = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
        for (int32_t i = 0; i < n_suppress; ++i) {
            merged.push_back({ suppress[i], -INFINITY });
        }

        if (!merged.empty()) {
            samplers.push_back(llama_sampler_init_logit_bias(llama_vocab_n_tokens(vocab), merged.size(), merged.data()));
        }
    }

    if (params.mirostat == 0) {

        bool use_adaptive_p = false; // see below

        for (const auto & cnstr : params.samplers) {
            switch (cnstr) {
                case COMMON_SAMPLER_TYPE_DRY:
                    {
                        std::vector<const char *> c_breakers;
                        c_breakers.reserve(params.dry_sequence_breakers.size());
                        for (const auto & str : params.dry_sequence_breakers) {
                            c_breakers.push_back(str.c_str());
                        }
                        samplers.push_back(llama_sampler_init_dry(vocab, params.dry_multiplier, params.dry_base, params.dry_allowed_length, params.dry_penalty_last_n, c_breakers.data(), c_breakers.size()));
                    }
                    break;
                case COMMON_SAMPLER_TYPE_TOP_K:
                    samplers.push_back(llama_sampler_init_top_k(params.top_k));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_P:
                    samplers.push_back(llama_sampler_init_top_p(params.top_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TOP_N_SIGMA:
                    samplers.push_back(llama_sampler_init_top_n_sigma(params.top_n_sigma));
                    break;
                case COMMON_SAMPLER_TYPE_MIN_P:
                    samplers.push_back(llama_sampler_init_min_p(params.min_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_XTC:
                    samplers.push_back(llama_sampler_init_xtc(params.xtc_probability, params.xtc_threshold, params.min_keep, params.seed));
                    break;
                case COMMON_SAMPLER_TYPE_TYPICAL_P:
                    samplers.push_back(llama_sampler_init_typical(params.typ_p, params.min_keep));
                    break;
                case COMMON_SAMPLER_TYPE_TEMPERATURE:
                    samplers.push_back(llama_sampler_init_temp_ext(params.temp, params.dynatemp_range, params.dynatemp_exponent));
                    break;
                case COMMON_SAMPLER_TYPE_INFILL:
                    samplers.push_back(llama_sampler_init_infill(vocab));
                    break;
                case COMMON_SAMPLER_TYPE_PENALTIES:
                    samplers.push_back(llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), params.penalty_last_n, params.penalty_repeat, params.penalty_freq, params.penalty_present));
                    break;
                case COMMON_SAMPLER_TYPE_ADAPTIVE_P:
                    // the `adaptive-p` sampler is like `dist` and `mirostat` in that it selects
                    // a single token, so we will add `dist` at the end of the chain by default,
                    // unless the user specifically included `adaptive-p`. we set this flag here
                    // so we know to add the sampler at the very end.
                    use_adaptive_p = true;
                    break;
                default:
                    GGML_ASSERT(false && "unknown sampler type");
            }
        }
        if (use_adaptive_p) {
            // only if user explicitly included adaptive-p sampler
            samplers.push_back(llama_sampler_init_adaptive_p(params.adaptive_target, params.adaptive_decay, params.seed));
        } else {
            // Keep distribution sampling when callers request probabilities.
            const bool greedy = params.n_probs == 0 && !params.samplers.empty() &&
                ((params.samplers.back() == COMMON_SAMPLER_TYPE_TEMPERATURE && params.temp == 0.0f && params.dynatemp_range == 0.0f) ||
                 (params.samplers.back() == COMMON_SAMPLER_TYPE_TOP_K && params.top_k == 1));
            samplers.push_back(greedy ? llama_sampler_init_greedy() : llama_sampler_init_dist(params.seed));
        }
    } else if (params.mirostat == 1) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat(llama_vocab_n_tokens(vocab), params.seed, params.mirostat_tau, params.mirostat_eta, 100));
    } else if (params.mirostat == 2) {
        samplers.push_back(llama_sampler_init_temp(params.temp));
        samplers.push_back(llama_sampler_init_mirostat_v2(params.seed, params.mirostat_tau, params.mirostat_eta));
    } else {
        GGML_ASSERT(false && "unknown mirostat version");
    }

    for (auto * smpl : samplers) {
        llama_sampler_chain_add(chain, smpl);
    }

    const bool rbudget_unlimited = rbudget == nullptr || (params.reasoning_budget_tokens < 0 && !params.reasoning_control);
    const bool opt_gpu_fallback = common_sampler_gpu_grammar_optimistic() && params.n_probs == 0;
    if (grmr && params.backend_sampling && !llama_sampler_grammar_is_unconstrained(grmr) && !opt_gpu_fallback) {
        LOG_WRN("%s: backend sampling is not compatible with grammar, disabling\n", __func__);

        params.backend_sampling = false;
    }

    if (!rbudget_unlimited && params.backend_sampling && !opt_gpu_fallback) {
        LOG_WRN("%s: backend sampling is not compatible with reasoning budget, disabling\n", __func__);

        params.backend_sampling = false;
    }

    auto * result = new common_sampler {
        /* .params  = */ params,
        /* .grmr    = */ grmr,
        /* .rbudget = */ rbudget,
        /* .chain   = */ chain,
        /* .prev    = */ ring_buffer<llama_token>(std::max(32, params.n_prev)),
        /* .cur     = */ {},
        /* .cur_p   = */ {},
        // mix it, the chain and the draft are seeded from this one too
        /* .rng     = */ std::mt19937(llama_sampler_get_seed(chain) ^ 0x9e3779b9u),
    };

    return result;
}

static bool common_sampler_chain_params_equal(const common_params_sampling & a, const common_params_sampling & b) {
    if (a.seed               != b.seed ||
        a.n_probs            != b.n_probs ||
        a.min_keep           != b.min_keep ||
        a.top_k              != b.top_k ||
        a.top_p              != b.top_p ||
        a.min_p              != b.min_p ||
        a.xtc_probability    != b.xtc_probability ||
        a.xtc_threshold      != b.xtc_threshold ||
        a.typ_p              != b.typ_p ||
        a.temp               != b.temp ||
        a.dynatemp_range     != b.dynatemp_range ||
        a.dynatemp_exponent  != b.dynatemp_exponent ||
        a.penalty_last_n     != b.penalty_last_n ||
        a.penalty_repeat     != b.penalty_repeat ||
        a.penalty_freq       != b.penalty_freq ||
        a.penalty_present    != b.penalty_present ||
        a.dry_multiplier     != b.dry_multiplier ||
        a.dry_base           != b.dry_base ||
        a.dry_allowed_length != b.dry_allowed_length ||
        a.dry_penalty_last_n != b.dry_penalty_last_n ||
        a.adaptive_target    != b.adaptive_target ||
        a.adaptive_decay     != b.adaptive_decay ||
        a.mirostat           != b.mirostat ||
        a.top_n_sigma        != b.top_n_sigma ||
        a.mirostat_tau       != b.mirostat_tau ||
        a.mirostat_eta       != b.mirostat_eta ||
        a.ignore_eos         != b.ignore_eos ||
        a.no_perf            != b.no_perf ||
        a.samplers           != b.samplers ||
        a.dry_sequence_breakers != b.dry_sequence_breakers ||
        a.logit_bias.size()  != b.logit_bias.size()) {
        return false;
    }
    for (size_t i = 0; i < a.logit_bias.size(); ++i) {
        if (a.logit_bias[i].token != b.logit_bias[i].token ||
            a.logit_bias[i].bias  != b.logit_bias[i].bias) {
            return false;
        }
    }
    return true;
}

bool common_sampler_reinit(
        struct common_sampler * gsmpl,
        const struct llama_model * model,
        struct common_params_sampling & params) {
    if (!gsmpl || !gsmpl->chain || !common_sampler_chain_params_equal(gsmpl->params, params)) {
        return false;
    }

    if (!std::isfinite(params.penalty_repeat) ||
        params.penalty_repeat <= 0.0f ||
        !std::isfinite(1.0f/params.penalty_repeat)) {
        throw std::invalid_argument("penalty_repeat must be finite and greater than 0");
    }
    if (!std::isfinite(params.penalty_freq)) {
        throw std::invalid_argument("penalty_freq must be finite");
    }
    if (!std::isfinite(params.penalty_present)) {
        throw std::invalid_argument("penalty_present must be finite");
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const std::string & grammar_str = common_grammar_value(params.grammar);
    if (!grammar_str.empty()) {
        for (const auto & b : params.logit_bias) {
            if (b.bias == -INFINITY && llama_vocab_is_eog(vocab, b.token)) {
                throw std::invalid_argument("EOG tokens cannot be banned when a grammar is set");
            }
        }
    }

    // Build auxiliary grammar & reasoning-budget samplers into locals first for strong exception safety.
    llama_sampler * new_grmr    = nullptr;
    llama_sampler * new_rbudget = nullptr;
    try {
        if (grammar_str.compare(0, 11, "%llguidance") == 0) {
#ifdef LLAMA_USE_LLGUIDANCE
            new_grmr = llama_sampler_init_llg(vocab, "lark", grammar_str.c_str());
#else
            throw std::runtime_error("failed to parse grammar: llguidance is not enabled");
#endif
        } else if (!grammar_str.empty()) {
            std::vector<std::string> trigger_patterns;
            std::vector<llama_token> trigger_tokens;
            for (const auto & trigger : params.grammar_triggers) {
                switch (trigger.type) {
                    case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                        trigger_patterns.push_back(regex_escape(trigger.value));
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                        trigger_patterns.push_back(trigger.value);
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL: {
                        const auto & pattern = trigger.value;
                        std::string anchored = "^$";
                        if (!pattern.empty()) {
                            anchored = (pattern.front() != '^' ? "^" : "") + pattern + (pattern.back() != '$' ? "$" : "");
                        }
                        trigger_patterns.push_back(anchored);
                        break;
                    }
                    case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                        trigger_tokens.push_back(trigger.token);
                        break;
                    default:
                        throw std::runtime_error("unknown grammar trigger type: " + std::to_string(trigger.type));
                }
            }
            std::vector<const char *> trigger_patterns_c;
            trigger_patterns_c.reserve(trigger_patterns.size());
            for (const auto & regex : trigger_patterns) {
                trigger_patterns_c.push_back(regex.c_str());
            }
            if (params.grammar_lazy) {
                new_grmr = llama_sampler_init_grammar_lazy_patterns(vocab, grammar_str.c_str(), "root",
                        trigger_patterns_c.data(), trigger_patterns_c.size(),
                        trigger_tokens.data(), trigger_tokens.size());
            } else {
                new_grmr = llama_sampler_init_grammar(vocab, grammar_str.c_str(), "root");
            }
        }
        if (!new_grmr && !grammar_str.empty()) {
            throw std::runtime_error("failed to parse grammar");
        }

        std::vector<llama_token> prefill_tokens;
        if (!params.generation_prompt.empty()) {
            GGML_ASSERT(vocab != nullptr);
            auto tokens = common_tokenize(vocab, params.generation_prompt, false, true);
            for (size_t i = 0; i < tokens.size(); i++) {
                std::string piece = common_token_to_piece(vocab, tokens[i], true);
                if (i == 0 && std::isspace(piece[0]) && !std::isspace(params.generation_prompt[0])) {
                    continue;
                }
                prefill_tokens.push_back(tokens[i]);
            }
        }

        if (new_grmr && !params.grammar_lazy && common_grammar_needs_prefill(params.grammar)) {
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(new_grmr, token);
            }
        }

        if (!params.reasoning_budget_start.empty() && !params.reasoning_budget_end.empty() &&
            (params.grammar_lazy || params.reasoning_budget_tokens >= 0 || params.reasoning_control)) {
            new_rbudget = common_reasoning_budget_init(
                vocab,
                {params.reasoning_budget_start},
                params.reasoning_budget_end,
                params.reasoning_budget_forced,
                params.reasoning_budget_tokens < 0 ? INT_MAX : params.reasoning_budget_tokens);
            for (const auto & token : prefill_tokens) {
                llama_sampler_accept(new_rbudget, token);
            }
        }
    } catch (...) {
        llama_sampler_free(new_grmr);
        llama_sampler_free(new_rbudget);
        throw;
    }

    const bool rbudget_unlimited = new_rbudget == nullptr || (params.reasoning_budget_tokens < 0 && !params.reasoning_control);
    const bool opt_gpu_fallback = common_sampler_gpu_grammar_optimistic() && params.n_probs == 0;
    if (new_grmr && params.backend_sampling && !llama_sampler_grammar_is_unconstrained(new_grmr) && !opt_gpu_fallback) {
        params.backend_sampling = false;
    }
    if (!rbudget_unlimited && params.backend_sampling && !opt_gpu_fallback) {
        params.backend_sampling = false;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    gsmpl->grmr    = new_grmr;
    gsmpl->rbudget = new_rbudget;

    llama_sampler_reset(gsmpl->chain);
    llama_perf_sampler_reset(gsmpl->chain);

    const size_t cap = std::max(32, params.n_prev);
    if (gsmpl->prev.capacity != cap) {
        gsmpl->prev = ring_buffer<llama_token>(cap);
    } else {
        gsmpl->prev.clear();
    }
    gsmpl->cur.clear();
    gsmpl->cur_p      = {};
    gsmpl->t_total_us = 0;
    gsmpl->rng.seed(llama_sampler_get_seed(gsmpl->chain) ^ 0x9e3779b9u);
    gsmpl->params     = params;

    return true;
}

void common_sampler_free(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    llama_sampler_free(gsmpl->grmr);
    llama_sampler_free(gsmpl->rbudget);
    llama_sampler_free(gsmpl->chain);

    delete gsmpl;
}

static bool grammar_should_apply(struct common_sampler * gsmpl) {
    if (!gsmpl->grmr) {
        return false;
    }
    if (!gsmpl->rbudget) {
        return true;
    }
    if (gsmpl->params.grammar_lazy) {
        // if grammar is lazy, only apply when reasoning budget is not active
        const auto state = common_reasoning_budget_get_state(gsmpl->rbudget);
        return state == REASONING_BUDGET_IDLE || state == REASONING_BUDGET_DONE;
    }
    return true;
}

void common_sampler_accept(struct common_sampler * gsmpl, llama_token token, bool is_generated) {
    if (!gsmpl) {
        return;
    }

    const auto tm = gsmpl->tm();

    // grammar_should_apply() checks the reasoning budget state, so calculate this before we accept
    const auto accept_grammar = is_generated && grammar_should_apply(gsmpl);

    if (gsmpl->rbudget && is_generated) {
        llama_sampler_accept(gsmpl->rbudget, token);

        // if done, replay end sequence which may contain a grammar trigger
        const bool is_done = common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_DONE;
        if (gsmpl->grmr && !accept_grammar && is_done) {
            const llama_tokens * end_seq = common_reasoning_budget_get_end_match(gsmpl->rbudget);
            if (end_seq) {
                for (const llama_token end_token : *end_seq) {
                    llama_sampler_accept(gsmpl->grmr, end_token);
                }
            }
        }
    }

    if (gsmpl->grmr && accept_grammar) {
        llama_sampler_accept(gsmpl->grmr, token);
    }

    llama_sampler_accept(gsmpl->chain, token);

    gsmpl->prev.push_back(token);
}

void common_sampler_reset(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return;
    }

    gsmpl->reset();
}

struct common_sampler * common_sampler_clone(common_sampler * gsmpl) {
    return new common_sampler {
        /* .params  = */ gsmpl->params,
        /* .grmr    = */ llama_sampler_clone(gsmpl->grmr),
        /* .rbudget = */ llama_sampler_clone(gsmpl->rbudget),
        /* .chain   = */ llama_sampler_clone(gsmpl->chain),
        /* .prev    = */ gsmpl->prev,
        /* .cur     = */ gsmpl->cur,
        /* .cur_p   = */ gsmpl->cur_p,
        /* .rng     = */ gsmpl->rng,
    };
}

void common_sampler_copy(const common_sampler * src, common_sampler * dst) {
    if (!src || !dst || src == dst) {
        return;
    }

    GGML_ASSERT((src->grmr == nullptr) == (dst->grmr == nullptr));
    GGML_ASSERT((src->rbudget == nullptr) == (dst->rbudget == nullptr));

    llama_sampler_copy(src->grmr,    dst->grmr);
    llama_sampler_copy(src->rbudget, dst->rbudget);
    llama_sampler_copy(src->chain,   dst->chain);

    dst->params     = src->params;
    dst->prev       = src->prev;
    dst->cur        = src->cur;
    dst->cur_p      = src->cur_p;
    dst->cur_p.data = src->cur_p.data ? dst->cur.data() : nullptr; // re-point to dst's buffer
    dst->t_total_us = src->t_total_us;
}

void common_perf_print(const struct llama_context * ctx, const struct common_sampler * gsmpl) {
    // TODO: measure grammar performance

    const double t_sampling_ms = gsmpl ? 1e-3*gsmpl->t_total_us : 0;

    llama_perf_sampler_data data_smpl;
    llama_perf_context_data data_ctx;

    memset(&data_smpl, 0, sizeof(data_smpl));
    memset(&data_ctx,  0, sizeof(data_ctx));

    if (gsmpl) {
        auto & data = data_smpl;

        data = llama_perf_sampler(gsmpl->chain);

        // note: the sampling time includes the samplers time + extra time spent in common/sampling
        LOG_INF("%s:    sampling time = %10.2f ms\n", __func__, t_sampling_ms);
        LOG_INF("%s:    samplers time = %10.2f ms / %5d tokens\n", __func__, data.t_sample_ms, data.n_sample);
    }

    if (ctx) {
        auto & data = data_ctx;

        data = llama_perf_context(ctx);

        const double t_end_ms = 1e-3 * ggml_time_us();

        const double t_total_ms = t_end_ms - data.t_start_ms;
        const double t_unacc_ms = t_total_ms - (t_sampling_ms + data.t_p_eval_ms + data.t_eval_ms);
        const double t_unacc_pc = 100.0 * t_unacc_ms /  t_total_ms;

        LOG_INF("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
        LOG_INF("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
        LOG_INF("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
        LOG_INF("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
        LOG_INF("%s: unaccounted time = %10.2f ms / %5.1f %%      (total - sampling - prompt eval - eval) / (total)\n", __func__, t_unacc_ms, t_unacc_pc);
        LOG_INF("%s:    graphs reused = %10d\n", __func__, data.n_reused);
        LOG_INF("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);

        common_memory_breakdown_print(ctx);
    }
}

struct llama_sampler * common_sampler_get(const struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return nullptr;
    }

    return gsmpl->chain;
}

bool common_sampler_grammar_active(const struct common_sampler * gsmpl) {
    if (!gsmpl || !gsmpl->grmr) {
        return false;
    }
    return !llama_sampler_grammar_is_unconstrained(gsmpl->grmr);
}

bool common_sampler_grammar_would_trigger(const struct common_sampler * gsmpl, const llama_tokens & tokens) {
    if (!gsmpl || !gsmpl->grmr || tokens.empty()) {
        return false;
    }
    return llama_sampler_grammar_would_trigger(gsmpl->grmr, tokens.data(), tokens.size());
}

llama_tokens common_sampler_grammar_get_forced_tokens(const struct common_sampler * gsmpl, int32_t max_tokens, bool * has_forced_token) {
    if (has_forced_token) {
        *has_forced_token = false;
    }
    if (!gsmpl || !gsmpl->grmr || max_tokens <= 0) {
        return {};
    }
    llama_tokens out((size_t) max_tokens);
    const int32_t n = llama_sampler_grammar_get_forced_tokens(gsmpl->grmr, out.data(), max_tokens, has_forced_token);
    out.resize((size_t) std::max(0, n));
    return out;
}

bool common_sampler_gpu_grammar_optimistic() {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_SERVER_GPU_GRAMMAR_OPTIMISTIC");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return enabled;
}

static inline bool fast_topk_worst_at_top(const llama_token_data & a, const llama_token_data & b) {
    return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
}

static inline void fast_topk_sift_down(llama_token_data * heap, size_t k, int id, float val) {
    size_t pos = 0;
    while (true) {
        const size_t left = 2 * pos + 1;
        if (left >= k) {
            break;
        }
        size_t best = left;
        const size_t right = left + 1;
        if (right < k && fast_topk_worst_at_top(heap[left], heap[right])) {
            best = right;
        }
        // Scanning ascending ids: id > heap[best].id always, so strict val > heap[best].logit is exact.
        if (val > heap[best].logit) {
            heap[pos] = heap[best];
            pos = best;
        } else {
            break;
        }
    }
    heap[pos] = llama_token_data{ id, val, 0.0f };
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
static bool fast_argmax_f32_avx2(const float * logits, int n_vocab, llama_token_data & out_best) {
    if (n_vocab <= 0 || std::isnan(logits[0])) {
        return false;
    }
    __m256 vmax = _mm256_set1_ps(logits[0]);
    int i = 0;
    for (; i + 8 <= n_vocab; i += 8) {
        __m256 v = _mm256_loadu_ps(logits + i);
        vmax = _mm256_max_ps(vmax, v);
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float best_v = lanes[0];
    for (int j = 1; j < 8; ++j) {
        if (lanes[j] > best_v) {
            best_v = lanes[j];
        }
    }
    for (; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
        }
    }
    if (std::isnan(best_v)) {
        return false;
    }
    // Find lowest token id matching best_v
    __m256 vtarget = _mm256_set1_ps(best_v);
    int best_id = 0;
    bool found = false;
    int j = 0;
    for (; j + 8 <= n_vocab; j += 8) {
        int m = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + j), vtarget, _CMP_EQ_OQ));
        if (m != 0) {
            best_id = j + __builtin_ctz(m);
            found = true;
            break;
        }
    }
    if (!found) {
        for (; j < n_vocab; ++j) {
            if (logits[j] == best_v) {
                best_id = j;
                found = true;
                break;
            }
        }
    }
    if (!found) {
        return false;
    }
    out_best = llama_token_data{ best_id, best_v, 0.0f };
    return true;
}

__attribute__((target("avx2")))
static bool fast_top_k_f32_avx2(const float * logits, int n_vocab, int k, std::vector<llama_token_data> & out) {
    if (k <= 0 || k > n_vocab) {
        return false;
    }
    if (k == 1) {
        out.resize(1);
        return fast_argmax_f32_avx2(logits, n_vocab, out[0]);
    }
    out.resize((size_t) k);
    for (int i = 0; i < k; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) {
            return false;
        }
        out[(size_t) i] = llama_token_data{ i, v, 0.0f };
    }
    std::make_heap(out.begin(), out.end(), fast_topk_worst_at_top);

    llama_token_data * heap = out.data();
    const size_t kk = (size_t) k;
    float kth = heap[0].logit;
    __m256 v_kth = _mm256_set1_ps(kth);

    int i = k;
    for (; i + 8 <= n_vocab; i += 8) {
        __m256 v = _mm256_loadu_ps(logits + i);
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(v, v_kth, _CMP_GT_OQ));
        if (__builtin_expect(mask != 0, 0)) {
            while (mask) {
                const int lane = __builtin_ctz(mask);
                mask &= mask - 1;
                const int idx = i + lane;
                const float val = logits[idx];
                if (val > kth) {
                    fast_topk_sift_down(heap, kk, idx, val);
                    kth = heap[0].logit;
                    v_kth = _mm256_set1_ps(kth);
                }
            }
        }
    }
    for (; i < n_vocab; ++i) {
        const float val = logits[i];
        if (val > kth) {
            fast_topk_sift_down(heap, kk, i, val);
            kth = heap[0].logit;
        }
    }

    std::sort(out.begin(), out.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    return true;
}
#endif

static bool fast_top_k_f32_scalar(const float * logits, int n_vocab, int k, std::vector<llama_token_data> & out) {
    if (k <= 0 || k > n_vocab) {
        return false;
    }
    out.resize((size_t) k);
    for (int i = 0; i < k; ++i) {
        const float v = logits[i];
        if (std::isnan(v)) {
            return false;
        }
        out[(size_t) i] = llama_token_data{ i, v, 0.0f };
    }
    if (k == 1) {
        float best_v = out[0].logit;
        int best_id = 0;
        for (int i = 1; i < n_vocab; ++i) {
            if (logits[i] > best_v) {
                best_v = logits[i];
                best_id = i;
            }
        }
        out[0] = llama_token_data{ best_id, best_v, 0.0f };
        return true;
    }
    std::make_heap(out.begin(), out.end(), fast_topk_worst_at_top);
    llama_token_data * heap = out.data();
    const size_t kk = (size_t) k;
    float kth = heap[0].logit;
    for (int i = k; i < n_vocab; ++i) {
        const float val = logits[i];
        if (val > kth) {
            fast_topk_sift_down(heap, kk, i, val);
            kth = heap[0].logit;
        }
    }
    std::sort(out.begin(), out.end(), [](const llama_token_data & a, const llama_token_data & b) {
        return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
    });
    return true;
}

static bool fast_top_k_f32(const float * logits, int n_vocab, int k, std::vector<llama_token_data> & out) {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#ifdef _WIN32
    static const bool has_avx2 = []() {
        int info[4] = { 0, 0, 0, 0 };
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuid(info, 1);
        const bool osxsave = (info[2] & (1 << 27)) != 0;
        const bool avx     = (info[2] & (1 << 28)) != 0;
        if (!osxsave || !avx) return false;
        const unsigned long long xcr0 = _xgetbv(0);
        if ((xcr0 & 0x6) != 0x6) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
#else
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
#endif
    if (has_avx2) {
        return fast_top_k_f32_avx2(logits, n_vocab, k, out);
    }
#endif
    return fast_top_k_f32_scalar(logits, n_vocab, k, out);
}

static bool common_sampler_fast_cpu_topk_enabled() {
    static const bool enabled = []() {
        const char * e = std::getenv("LLAMA_FAST_CPU_TOPK");
        return e ? (std::atoi(e) != 0) : true;
    }();
    return enabled;
}

llama_token common_sampler_sample_from_outputs(common_sampler * gsmpl, const llama_sampling_outputs * outputs, int idx, bool grammar_first) {
    const auto tm = gsmpl->tm();
    const int n_vocab = llama_vocab_n_tokens(outputs->vocab);
    const auto output = outputs->get_sampling_ith(idx);

    llama_token id = LLAMA_TOKEN_NULL;

    auto & grmr  = gsmpl->grmr;
    auto & rbudget = gsmpl->rbudget;
    auto & chain = gsmpl->chain;
    auto & cur_p = gsmpl->cur_p; // initialized by set_logits

    // Check if a backend sampler has already sampled a token on GPU.
    {
        id = output.token;

        if (id != LLAMA_TOKEN_NULL) {
            LOG_DBG("%s: Backend sampler selected token: '%d'.\n", __func__, id);

            const bool rbudget_forcing = gsmpl->rbudget &&
                common_reasoning_budget_get_state(gsmpl->rbudget) == REASONING_BUDGET_FORCING;
            const bool grmr_active = grammar_should_apply(gsmpl);

            if (!rbudget_forcing) {
                if (!grmr_active) {
                    if (output.probs || output.sampled_logits || output.logits) {
                        gsmpl->set_logits(n_vocab, output);
                        for (size_t i = 0; i < cur_p.size; ++i) {
                            if (cur_p.data[i].id == id) {
                                cur_p.selected = i;
                                break;
                            }
                        }
                    } else {
                        gsmpl->cur.assign(1, { id, 0.0f, 1.0f });
                        cur_p = { gsmpl->cur.data(), 1, 0, true };
                    }
                    return id;
                }

                // Optimistic GPU grammar rejection sampling: validate the GPU-sampled token on CPU (~4 us).
                // Only on the rare rejection (~0-8% of tokens) fetch this single row of raw logits on demand.
                if (!grammar_first) {
                    llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
                    llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

                    llama_sampler_apply(grmr, &single_token_data_array);

                    if (single_token_data_array.data[0].logit != -INFINITY) {
                        if (output.probs || output.sampled_logits) {
                            gsmpl->set_logits(n_vocab, output);
                            for (size_t i = 0; i < cur_p.size; ++i) {
                                if (cur_p.data[i].id == id) {
                                    cur_p.selected = i;
                                    break;
                                }
                            }
                        } else {
                            gsmpl->cur.assign(1, { id, 0.0f, 1.0f });
                            cur_p = { gsmpl->cur.data(), 1, 0, true };
                        }
                        return id;
                    }
                }
            }

            // Grammar rejected the unconstrained GPU token, grammar_first was requested, or reasoning budget is forcing:
            // fetch ONLY this row of raw logits from GPU VRAM and resample on CPU.
            const float * raw_logits = outputs->fetch_logits_ith(idx);
            GGML_ASSERT(raw_logits != nullptr && "failed to fetch raw logits for grammar/rbudget fallback");

            // Lossless top-256 grammar fast path: if top-k (k <= 256) is the first active chain stage and
            // >= k tokens in the global top-256 pass the grammar with logit strictly above the 256th token,
            // no token outside top-256 can enter the valid top-k set.
            bool fast_valid_done = false;
            if (!rbudget_forcing && grmr_active && common_sampler_fast_cpu_topk_enabled() &&
                gsmpl->params.n_probs == 0 && n_vocab > 1024) {
                const int n_stages = llama_sampler_chain_n(chain);
                int first_active = -1;
                const char * first_name = nullptr;
                for (int si = 0; si < n_stages; ++si) {
                    const llama_sampler * sub = llama_sampler_chain_get(chain, si);
                    const char * nm = sub ? llama_sampler_name(sub) : nullptr;
                    if (!nm || nm[0] == '?') continue;
                    first_active = si;
                    first_name   = (nm[0] == '+') ? nm + 1 : nm;
                    break;
                }
                const bool is_topk = first_active >= 0 && first_name != nullptr &&
                    std::strcmp(first_name, "top-k") == 0 &&
                    gsmpl->params.top_k > 0 && gsmpl->params.top_k <= 256;
                const bool is_greedy_only = first_active == n_stages - 1 && first_name != nullptr &&
                    std::strcmp(first_name, "greedy") == 0;
                const int need_k = is_topk ? gsmpl->params.top_k : (is_greedy_only ? 1 : 0);
                if (need_k > 0 && fast_top_k_f32(raw_logits, n_vocab, 256, gsmpl->cur)) {
                    const float min_256 = gsmpl->cur.back().logit;
                    cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, true };
                    llama_sampler_apply(grmr, &cur_p);
                    gsmpl->cur.erase(
                        std::remove_if(gsmpl->cur.begin(), gsmpl->cur.end(),
                            [](const llama_token_data & t) { return t.logit == -INFINITY; }),
                        gsmpl->cur.end());
                    if ((int) gsmpl->cur.size() >= need_k && gsmpl->cur[(size_t) need_k - 1].logit > min_256) {
                        gsmpl->cur.resize((size_t) need_k);
                        cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, true };
                        if (is_greedy_only) {
                            cur_p.selected = 0;
                            fast_valid_done = true;
                        } else {
                            for (int si = first_active + 1; si < n_stages; ++si) {
                                llama_sampler_apply(llama_sampler_chain_get(chain, si), &cur_p);
                            }
                            fast_valid_done = (cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size);
                        }
                    }
                }
            }

            if (!fast_valid_done) {
                gsmpl->set_raw_logits(n_vocab, raw_logits);
                llama_sampler_apply(rbudget, &cur_p);
                if (grmr_active) {
                    llama_sampler_apply(grmr, &cur_p);
                }
                // chain is active on the GPU backend, so apply each stage explicitly on CPU for this fallback row
                for (int i = 0; i < llama_sampler_chain_n(chain); ++i) {
                    llama_sampler_apply(llama_sampler_chain_get(chain, i), &cur_p);
                }
            }

            GGML_ASSERT(cur_p.selected != -1 && "no selected token during grammar/rbudget fallback sampling");
            return cur_p.data[cur_p.selected].id;
        }
    }

    // Direct AVX2 1-pass top-k / argmax fast path on raw logits:
    // avoids writing n_vocab (~3 MiB) llama_token_data entries and calling std::nth_element
    // when top-k (k <= 256) or greedy is the first active sampler in chain.
    bool used_fast_topk = false;
    if (common_sampler_fast_cpu_topk_enabled() &&
        gsmpl->params.n_probs == 0 &&
        !grammar_first &&
        output.probs == nullptr &&
        output.sampled_logits == nullptr &&
        output.logits != nullptr &&
        n_vocab > 64) {
        bool rbudget_noop = (rbudget == nullptr);
        if (!rbudget_noop) {
            const auto st = common_reasoning_budget_get_state(rbudget);
            rbudget_noop = (st != REASONING_BUDGET_FORCING && st != REASONING_BUDGET_WAITING_UTF8);
        }
        if (rbudget_noop) {
            const int n_stages = llama_sampler_chain_n(chain);
            int first_active = -1;
            const char * first_name = nullptr;
            for (int si = 0; si < n_stages; ++si) {
                const llama_sampler * sub = llama_sampler_chain_get(chain, si);
                const char * nm = sub ? llama_sampler_name(sub) : nullptr;
                if (!nm || nm[0] == '?') {
                    continue;
                }
                first_active = si;
                first_name   = (nm[0] == '+') ? nm + 1 : nm;
                break;
            }
            if (first_active >= 0 && first_name != nullptr) {
                if (std::strcmp(first_name, "top-k") == 0 &&
                    gsmpl->params.top_k > 0 && gsmpl->params.top_k <= 256 &&
                    n_vocab > gsmpl->params.top_k * 8) {
                    if (fast_top_k_f32(output.logits, n_vocab, gsmpl->params.top_k, gsmpl->cur)) {
                        cur_p = { gsmpl->cur.data(), gsmpl->cur.size(), -1, true };
                        for (int si = first_active + 1; si < n_stages; ++si) {
                            llama_sampler_apply(llama_sampler_chain_get(chain, si), &cur_p);
                        }
                        used_fast_topk = (cur_p.selected >= 0 && (size_t) cur_p.selected < cur_p.size);
                    }
                } else if (std::strcmp(first_name, "greedy") == 0 && first_active == n_stages - 1) {
                    if (fast_top_k_f32(output.logits, n_vocab, 1, gsmpl->cur)) {
                        cur_p = { gsmpl->cur.data(), 1, 0, true };
                        used_fast_topk = true;
                    }
                }
            }
        }
    }

    if (!used_fast_topk) {
        gsmpl->set_logits(n_vocab, output);

        // apply reasoning budget first
        llama_sampler_apply(rbudget, &cur_p);

        if (grammar_first && grammar_should_apply(gsmpl)) {
            llama_sampler_apply(grmr, &cur_p);
        }

        llama_sampler_apply(chain, &cur_p);
    }

    id = cur_p.data[cur_p.selected].id;

    if (grammar_first || !grammar_should_apply(gsmpl)) {
        return id;
    }

    // check if it the sampled token fits the grammar (grammar-based rejection sampling)
    {
        llama_token_data       single_token_data       = { id, 1.0f, 0.0f };
        llama_token_data_array single_token_data_array = { &single_token_data, 1, -1, false };

        llama_sampler_apply(grmr, &single_token_data_array);

        const bool is_valid = single_token_data_array.data[0].logit != -INFINITY;
        if (is_valid) {
            return id;
        }
    }

    // resampling:
    // if the token is not valid, sample again, but first apply the grammar sampler and then the sampling chain
    bool fetched_raw = false;
    if (output.logits == nullptr) {
        const float * raw_logits = outputs->fetch_logits_ith(idx);
        if (raw_logits != nullptr) {
            gsmpl->set_raw_logits(n_vocab, raw_logits);
            fetched_raw = true;
        } else {
            gsmpl->set_logits(n_vocab, output);
        }
    } else {
        gsmpl->set_logits(n_vocab, output);
    }

    llama_sampler_apply(rbudget,  &cur_p);

    if (grammar_should_apply(gsmpl)) {
        llama_sampler_apply(grmr,  &cur_p);
    }

    if (fetched_raw) {
        for (int i = 0; i < llama_sampler_chain_n(chain); ++i) {
            llama_sampler_apply(llama_sampler_chain_get(chain, i), &cur_p);
        }
    } else {
        llama_sampler_apply(chain, &cur_p);
    }

    GGML_ASSERT(cur_p.selected != -1 && "no selected token during sampling - check your sampling configuration");

    id = cur_p.data[cur_p.selected].id;

    return id;
}

llama_token common_sampler_sample(struct common_sampler * gsmpl, struct llama_context * ctx, int idx, bool grammar_first) {
    const auto * outputs = llama_get_sampling_outputs(ctx);
    return common_sampler_sample_from_outputs(gsmpl, outputs, idx, grammar_first);
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    return common_sampler_sample_and_accept_n(gsmpl, llama_get_sampling_outputs(ctx), idxs, draft, grammar_first);
}

std::vector<llama_token> common_sampler_sample_and_accept_n(common_sampler * gsmpl, const llama_sampling_outputs * outputs, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1 && "idxs.size() must be draft.size() + 1");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = outputs->vocab;

    size_t i = 0;
    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);

        // do not accept draft tokens after an EOG - they are not output but would stay in the context
        // on replay the last token is from the target and can be EOG, so a trailing EOG is still accepted
        if (draft[i] != id || (llama_vocab_is_eog(vocab, id) && i + 1 < draft.size())) {
            break;
        }
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

static float prob_of(const llama_token_data * data, size_t n, llama_token id) {
    for (size_t k = 0; k < n; ++k) {
        if (data[k].id == id) {
            return data[k].p;
        }
    }
    return 0.0f;
}

// Accept a drafted token with probability min(1, p/q), else draw from norm(max(0, p - q)).
// Preserves the target distribution exactly, and accepts more often than matching does when the
// draft samples instead of taking its argmax.
std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    return common_sampler_sample_and_accept_n_rejection(gsmpl, llama_get_sampling_outputs(ctx), idxs, draft, draft_q, grammar_first);
}

std::vector<llama_token> common_sampler_sample_and_accept_n_rejection(common_sampler * gsmpl, const llama_sampling_outputs * outputs, const std::vector<int> & idxs, const llama_tokens & draft, const std::vector<std::vector<llama_token_data>> & draft_q, bool grammar_first) {
    GGML_ASSERT(idxs.size()    == draft.size() + 1 && "idxs.size() must be draft.size() + 1");
    GGML_ASSERT(draft_q.size() == draft.size() && "draft_q must have one entry per draft token");

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    // draws come from the sampler's own stream, so they stay independent of what was drafted
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);

    std::vector<llama_token_data> residual;

    std::vector<llama_token_data> cand; // candidate array masked by the grammar, if there is one

    size_t i = 0;
    for (; i < draft.size(); i++) {
        // leaves the target distribution in the candidate array
        const llama_token id_tgt = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[i], grammar_first);

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const auto & q     = draft_q[i];

        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        // a candidate the grammar rejects carries no probability, whatever the target thinks
        auto p_raw = [&](size_t k) {
            return masked && cand[k].logit == -INFINITY ? 0.0f : cur_p->data[k].p;
        };

        // masking drops probability mass, so rescale what is left or the residual is over-weighted
        float p_sum = 0.0f;
        if (masked) {
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_sum += p_raw(k);
            }
        }

        const float p_norm = masked && p_sum > 0.0f ? 1.0f/p_sum : 1.0f;

        auto p_of = [&](size_t k) {
            return p_raw(k)*p_norm;
        };

        // q_x is never 0 for a token the draft produced, but guard the divide
        const float q_x = prob_of(q.data(), q.size(), draft[i]);

        float p_x = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            if (cur_p->data[k].id == draft[i]) {
                p_x = p_of(k);
                break;
            }
        }

        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
            common_sampler_accept(gsmpl, draft[i], true);
            result.push_back(draft[i]);
            continue;
        }

        // rejected: tokens outside q's support keep all of p
        residual.clear();
        float sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float r = p_of(k) - prob_of(q.data(), q.size(), cur_p->data[k].id);
            if (r > 0.0f) {
                residual.push_back({ cur_p->data[k].id, 0.0f, r });
                sum += r;
            }
        }

        llama_token id = id_tgt;
        if (sum > 0.0f) {
            float u = uni(gsmpl->rng) * sum;
            id = residual.back().id;
            for (const auto & e : residual) {
                u -= e.p;
                if (u <= 0.0f) {
                    id = e.id;
                    break;
                }
            }
        }

        common_sampler_accept(gsmpl, id, true);
        result.push_back(id);

        break;
    }

    if (i == draft.size()) {
        const llama_token id = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);

        result.push_back(id);
    }

    return result;
}

common_sampler_tree_result common_sampler_sample_and_accept_tree(
        common_sampler * gsmpl,
        const llama_sampling_outputs * outputs,
        const std::vector<int> & idxs,
        const llama_tokens & draft,
        const std::vector<int32_t> & draft_parent,
        bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(draft_parent.size() == draft.size());

    common_sampler_tree_result res;
    res.tokens.reserve(idxs.size());
    res.path_nodes.reserve(idxs.size());

    int32_t cur_node = 0;
    res.path_nodes.push_back(0);

    while (true) {
        const llama_token id = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[cur_node], grammar_first);
        common_sampler_accept(gsmpl, id, true);
        res.tokens.push_back(id);

        int32_t matched_child = -1;
        for (size_t i = 0; i < draft.size(); ++i) {
            if (draft_parent[i] == cur_node && draft[i] == id) {
                matched_child = (int32_t) (i + 1);
                break;
            }
        }
        if (matched_child >= 0) {
            res.path_nodes.push_back(matched_child);
            cur_node = matched_child;
        } else {
            break;
        }
    }

    return res;
}

common_sampler_tree_result common_sampler_sample_and_accept_tree_rejection(
        common_sampler * gsmpl,
        const llama_sampling_outputs * outputs,
        const std::vector<int> & idxs,
        const llama_tokens & draft,
        const std::vector<int32_t> & draft_parent,
        const std::vector<std::vector<llama_token_data>> & draft_q,
        bool grammar_first) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(draft_parent.size() == draft.size());
    GGML_ASSERT(draft_q.size() == draft.size());

    common_sampler_tree_result res;
    res.tokens.reserve(idxs.size());
    res.path_nodes.reserve(idxs.size());

    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<llama_token_data> cand;
    std::vector<float> p_res;
    std::vector<int32_t> children;

    int32_t cur_node = 0;
    res.path_nodes.push_back(0);

    while (true) {
        children.clear();
        for (size_t i = 0; i < draft.size(); ++i) {
            if (draft_parent[i] == cur_node) {
                children.push_back((int32_t) (i + 1));
            }
        }

        const llama_token id_tgt = common_sampler_sample_from_outputs(gsmpl, outputs, idxs[cur_node], grammar_first);

        if (children.empty()) {
            common_sampler_accept(gsmpl, id_tgt, true);
            res.tokens.push_back(id_tgt);
            break;
        }

        const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
        const bool masked = !grammar_first && grammar_should_apply(gsmpl);
        if (masked) {
            cand.assign(cur_p->data, cur_p->data + cur_p->size);
            llama_token_data_array arr = { cand.data(), cand.size(), -1, false };
            llama_sampler_apply(gsmpl->grmr, &arr);
        }

        p_res.resize(cur_p->size);
        float p_sum = 0.0f;
        for (size_t k = 0; k < cur_p->size; ++k) {
            const float pr = (masked && cand[k].logit == -INFINITY) ? 0.0f : cur_p->data[k].p;
            p_res[k] = pr;
            p_sum += pr;
        }
        if (p_sum > 0.0f) {
            const float inv = 1.0f / p_sum;
            for (size_t k = 0; k < cur_p->size; ++k) {
                p_res[k] *= inv;
            }
            p_sum = 1.0f;
        }

        int32_t accepted_child = -1;
        for (const int32_t child : children) {
            const llama_token x = draft[child - 1];
            const auto & q      = draft_q[child - 1];
            const float q_x     = prob_of(q.data(), q.size(), x);

            float p_x = 0.0f;
            if (p_sum > 0.0f) {
                for (size_t k = 0; k < cur_p->size; ++k) {
                    if (cur_p->data[k].id == x) {
                        p_x = p_res[k] / p_sum;
                        break;
                    }
                }
            }

            if (q_x > 0.0f && p_sum > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {
                accepted_child = child;
                common_sampler_accept(gsmpl, x, true);
                res.tokens.push_back(x);
                res.path_nodes.push_back(child);
                cur_node = child;
                break;
            }

            // reject child: exact residual p_res <- max(0, p_res / p_sum - q)
            if (p_sum > 0.0f) {
                const float inv_s = 1.0f / p_sum;
                float new_sum = 0.0f;
                for (size_t k = 0; k < cur_p->size; ++k) {
                    const float pk = p_res[k] * inv_s;
                    const float r  = pk > 0.0f ? (pk - prob_of(q.data(), q.size(), cur_p->data[k].id)) : 0.0f;
                    p_res[k] = r > 0.0f ? r : 0.0f;
                    new_sum += p_res[k];
                }
                p_sum = new_sum;
            }
            if (p_sum <= 1e-12f) {
                break;
            }
        }

        if (accepted_child < 0) {
            llama_token id = id_tgt;
            if (p_sum > 0.0f) {
                float u = uni(gsmpl->rng) * p_sum;
                for (size_t k = 0; k < cur_p->size; ++k) {
                    if (p_res[k] > 0.0f) {
                        id = cur_p->data[k].id;
                        u -= p_res[k];
                        if (u <= 0.0f) {
                            break;
                        }
                    }
                }
            }
            common_sampler_accept(gsmpl, id, true);
            res.tokens.push_back(id);
            break;
        }
    }

    return res;
}

std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const llama_tokens & draft, bool grammar_first) {
    std::vector<int> idxs(draft.size() + 1);
    for (size_t i = 0; i < idxs.size(); ++i) {
        idxs[i] = i;
    }

    return common_sampler_sample_and_accept_n(gsmpl, ctx, idxs, draft, grammar_first);
}

uint32_t common_sampler_get_seed(const struct common_sampler * gsmpl) {
    return llama_sampler_get_seed(gsmpl->chain);
}

bool common_sampler_reasoning_budget_force(struct common_sampler * gsmpl) {
    if (!gsmpl) {
        return false;
    }

    return common_reasoning_budget_force(gsmpl->rbudget);
}

// helpers

llama_token_data_array * common_sampler_get_candidates(struct common_sampler * gsmpl, bool do_sort) {
    const auto tm = gsmpl->tm();

    auto * res = &gsmpl->cur_p;

    if (do_sort && !res->sorted) {
        // remember the selected token before sorting
        const llama_token id = res->data[res->selected].id;

        std::sort(res->data, res->data + res->size, [](const llama_token_data & a, const llama_token_data & b) {
            return a.p > b.p;
        });

        // restore the selected token after sorting
        for (size_t i = 0; i < res->size; ++i) {
            if (res->data[i].id == id) {
                res->selected = i;
                break;
            }
        }

        res->sorted = true;
    }

    return res;
}

llama_token common_sampler_last(const struct common_sampler * gsmpl) {
    return gsmpl->prev.rat(0);
}

std::string common_sampler_print(const struct common_sampler * gsmpl) {
    std::string result = "logits ";

    for (int i = 0; i < llama_sampler_chain_n(gsmpl->chain); i++) {
        const auto * smpl = llama_sampler_chain_get(gsmpl->chain, i);
        result += std::string("-> ");
        result += std::string(llama_sampler_name(smpl)) + " ";
    }

    return result;
}

std::string common_sampler_prev_str(common_sampler * gsmpl, llama_context * ctx_main, int n) {
    n = std::min(n, (int) gsmpl->prev.size());

    if (n <= 0) {
        return "";
    }

    std::string result;
    result.reserve(8*n); // 8 is the average length of a token [citation needed], TODO: compute this from the vocab

    for (int i = n - 1; i >= 0; i--) {
        const llama_token id = gsmpl->prev.rat(i);

        GGML_ASSERT(id != LLAMA_TOKEN_NULL && "null token in the sampling history - should not happen");

        result += common_token_to_piece(ctx_main, id);
    }

    return result;
}

char common_sampler_type_to_chr(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return 'd';
        case COMMON_SAMPLER_TYPE_TOP_K:       return 'k';
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return 'y';
        case COMMON_SAMPLER_TYPE_TOP_P:       return 'p';
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return 's';
        case COMMON_SAMPLER_TYPE_MIN_P:       return 'm';
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return 't';
        case COMMON_SAMPLER_TYPE_XTC:         return 'x';
        case COMMON_SAMPLER_TYPE_INFILL:      return 'i';
        case COMMON_SAMPLER_TYPE_PENALTIES:   return 'e';
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return 'a';
        default : return '?';
    }
}

std::string common_sampler_type_to_str(enum common_sampler_type cnstr) {
    switch (cnstr) {
        case COMMON_SAMPLER_TYPE_DRY:         return "dry";
        case COMMON_SAMPLER_TYPE_TOP_K:       return "top_k";
        case COMMON_SAMPLER_TYPE_TYPICAL_P:   return "typ_p";
        case COMMON_SAMPLER_TYPE_TOP_P:       return "top_p";
        case COMMON_SAMPLER_TYPE_TOP_N_SIGMA: return "top_n_sigma";
        case COMMON_SAMPLER_TYPE_MIN_P:       return "min_p";
        case COMMON_SAMPLER_TYPE_TEMPERATURE: return "temperature";
        case COMMON_SAMPLER_TYPE_XTC:         return "xtc";
        case COMMON_SAMPLER_TYPE_INFILL:      return "infill";
        case COMMON_SAMPLER_TYPE_PENALTIES:   return "penalties";
        case COMMON_SAMPLER_TYPE_ADAPTIVE_P:  return "adaptive_p";
        default : return "";
    }
}

std::vector<common_sampler_type> common_sampler_types_from_names(const std::vector<std::string> & names) {
    // sampler names can be written multiple ways; generate aliases from canonical names
    static const auto sampler_name_map = []{
        // canonical sampler name mapping
        std::unordered_map<std::string, common_sampler_type> canonical_name_map {
            { "dry",         COMMON_SAMPLER_TYPE_DRY         },
            { "top_k",       COMMON_SAMPLER_TYPE_TOP_K       },
            { "top_p",       COMMON_SAMPLER_TYPE_TOP_P       },
            { "top_n_sigma", COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
            { "typ_p",       COMMON_SAMPLER_TYPE_TYPICAL_P   },
            { "min_p",       COMMON_SAMPLER_TYPE_MIN_P       },
            { "temperature", COMMON_SAMPLER_TYPE_TEMPERATURE },
            { "xtc",         COMMON_SAMPLER_TYPE_XTC         },
            { "infill",      COMMON_SAMPLER_TYPE_INFILL      },
            { "penalties",   COMMON_SAMPLER_TYPE_PENALTIES   },
            { "adaptive_p",  COMMON_SAMPLER_TYPE_ADAPTIVE_P  }
        };
        std::unordered_map<std::string, common_sampler_type> alias_name_map;
        for (const auto & entry : canonical_name_map) {
            const std::string & canonical = entry.first;
            if (canonical.find('_') == std::string::npos) {
                continue;
            }
            // kebab-case: "top-k", "min-p", etc.
            {
                std::string kebab_case = canonical;
                std::replace(kebab_case.begin(), kebab_case.end(), '_', '-');
                alias_name_map.insert({kebab_case, entry.second});
            }
            // no dash: "topk", "minp", etc.
            {
                std::string no_dash = canonical;
                no_dash.erase(std::remove(no_dash.begin(), no_dash.end(), '_'), no_dash.end());
                alias_name_map.insert({no_dash, entry.second});
            }
        }
        // misc. aliases
        alias_name_map.insert({"nucleus", COMMON_SAMPLER_TYPE_TOP_P});
        alias_name_map.insert({"temp",    COMMON_SAMPLER_TYPE_TEMPERATURE});
        alias_name_map.insert({"typ",     COMMON_SAMPLER_TYPE_TYPICAL_P});
        // include aliases + canonical names in the complete mapping
        alias_name_map.merge(canonical_name_map);
        return alias_name_map;
    }();

    std::vector<common_sampler_type> samplers;
    samplers.reserve(names.size());

    for (const auto & name : names) {
        std::string name_lower = name;
        std::transform(name_lower.begin(), name_lower.end(), name_lower.begin(), ::tolower);
        auto sampler = sampler_name_map.find(name_lower);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
            continue;
        }
        LOG_WRN("%s: unable to match sampler by name '%s'\n", __func__, name_lower.c_str());
    }

    return samplers;
}

std::vector<common_sampler_type> common_sampler_types_from_chars(const std::string & chars) {
    std::unordered_map<char, common_sampler_type> sampler_name_map = {
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_DRY),         COMMON_SAMPLER_TYPE_DRY },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_K),       COMMON_SAMPLER_TYPE_TOP_K },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TYPICAL_P),   COMMON_SAMPLER_TYPE_TYPICAL_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_P),       COMMON_SAMPLER_TYPE_TOP_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TOP_N_SIGMA), COMMON_SAMPLER_TYPE_TOP_N_SIGMA },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_MIN_P),       COMMON_SAMPLER_TYPE_MIN_P },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_TEMPERATURE), COMMON_SAMPLER_TYPE_TEMPERATURE },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_XTC),         COMMON_SAMPLER_TYPE_XTC },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_INFILL),      COMMON_SAMPLER_TYPE_INFILL },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_PENALTIES),   COMMON_SAMPLER_TYPE_PENALTIES },
        { common_sampler_type_to_chr(COMMON_SAMPLER_TYPE_ADAPTIVE_P),  COMMON_SAMPLER_TYPE_ADAPTIVE_P },
    };

    std::vector<common_sampler_type> samplers;
    samplers.reserve(chars.size());

    for (const auto & c : chars) {
        const auto sampler = sampler_name_map.find(c);
        if (sampler != sampler_name_map.end()) {
            samplers.push_back(sampler->second);
        } else {
            LOG_WRN("%s: unable to match sampler by char '%c'\n", __func__, c);
        }
    }

    return samplers;
}

void common_sampling_add_preserved_tokens(common_params_sampling & sampling, const llama_vocab * vocab, const std::vector<std::string> & tokens) {
    GGML_ASSERT(vocab != nullptr);
    for (const auto & t : tokens) {
        auto ids = common_tokenize(vocab, t, false, true);
        if (ids.size() == 1) {
            sampling.preserved_tokens.insert(ids[0]);
        }
    }
}

void common_sampling_add_grammar_triggers(common_params_sampling & sampling, const llama_vocab * vocab, std::vector<common_grammar_trigger> triggers) {
    GGML_ASSERT(vocab != nullptr);
    for (auto & trigger : triggers) {
        if (trigger.type == COMMON_GRAMMAR_TRIGGER_TYPE_WORD) {
            const auto & word = trigger.value;
            auto ids = common_tokenize(vocab, word, false, true);
            if (ids.size() == 1) {
                auto token = ids[0];
                if (std::find(sampling.preserved_tokens.begin(), sampling.preserved_tokens.end(), (llama_token) token) == sampling.preserved_tokens.end()) {
                    throw std::runtime_error("Grammar trigger word should be marked as preserved token: " + word);
                }
                common_grammar_trigger token_trigger;
                token_trigger.type  = COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN;
                token_trigger.value = word;
                token_trigger.token = token;
                sampling.grammar_triggers.push_back(std::move(token_trigger));
            } else {
                sampling.grammar_triggers.push_back({COMMON_GRAMMAR_TRIGGER_TYPE_WORD, word});
            }
        } else {
            sampling.grammar_triggers.push_back(std::move(trigger));
        }
    }
    if (sampling.grammar_lazy && sampling.grammar_triggers.empty()) {
        throw std::runtime_error("Error: no triggers set for lazy grammar!");
    }
}
