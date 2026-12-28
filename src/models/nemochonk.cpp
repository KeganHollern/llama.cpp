#include "models.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

void llama_model_nemochonk::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,  hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_EPS,      hparams.f_norm_eps);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key(LLM_KV_SSM_CONV_KERNEL,              hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,               hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,               hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK,           hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,              hparams.ssm_n_group);
    ml.get_key(LLM_KV_SSM_DECAY_MIN,                hparams.ssm_decay_min, false);
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,       hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_MOE_LATENT_SIZE,              hparams.moe_latent_size);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,          hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,         hparams.expert_weights_scale);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,          hparams.expert_weights_norm);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,           hparams.expert_gating_func);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);

    hparams.ssm_householder_count = 3;
    hparams.relu_clamp            = 16.0f;

    std::string bias;
    ml.get_key(LLM_KV_ROUTER_BIAS_SPACE, bias);
    if (bias != "score" && bias != "logit") {
        throw std::runtime_error("unsupported NemoChonk router bias space");
    }
    hparams.router_bias_on_logits = bias == "logit";
    if (hparams.ssm_d_state != 128 || hparams.ssm_dt_rank != hparams.ssm_n_group ||
        hparams.ssm_n_group == 0 || hparams.ssm_n_group > 256 ||
        hparams.ssm_d_inner != 64*hparams.ssm_n_group ||
        hparams.ssm_d_conv != 4 || hparams.dsv4_hc_mult != 3 ||
        hparams.expert_gating_func != LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID ||
        hparams.n_expert_shared != 1 || hparams.indexer_top_k == 0) {
        throw std::runtime_error("unsupported NemoChonk configuration");
    }
    if (hparams.n_embd == 0 || hparams.n_embd > INT32_MAX) {
        throw std::runtime_error("invalid NemoChonk embedding length");
    }
    const uint64_t max_elements = INT64_MAX / sizeof(float);
    const uint64_t max_width    = std::min<uint64_t>(INT32_MAX, max_elements / hparams.n_embd);
    if (hparams.indexer_head_size == 0 || hparams.indexer_n_head == 0 ||
            hparams.indexer_n_head > max_width / hparams.indexer_head_size) {
        throw std::runtime_error("invalid NemoChonk indexer dimensions");
    }
    if (hparams.n_head() == 0 || hparams.n_embd_head_k() == 0 ||
            hparams.n_embd_head_k() != hparams.n_embd_head_v() ||
            hparams.n_head() > max_width / hparams.n_embd_head_k()) {
        throw std::runtime_error("invalid NemoChonk attention dimensions");
    }
    if (hparams.n_layer_nextn > 1 || hparams.n_layer() == 0) {
        throw std::runtime_error("invalid NemoChonk layer count");
    }
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        hparams.is_recr_impl[i] = hparams.n_head_kv(i) == 0;
        if (i >= hparams.n_layer() && (hparams.is_recr(i) || !hparams.n_ff_exp(i) || hparams.n_ff(i))) {
            throw std::runtime_error("expected a NemoChonk MTP attention and MoE layer");
        }
        if (!hparams.is_recr(i) && (hparams.n_head_kv(i) != 1 || hparams.n_head(i) != hparams.n_head())) {
            throw std::runtime_error(format("invalid NemoChonk attention head counts in layer %u", i));
        }
        if (hparams.n_ff(i) > max_width) {
            throw std::runtime_error(format("invalid NemoChonk FFN size in layer %u", i));
        }
        if (hparams.n_ff_exp(i) == 0) {
            continue;
        }
        if (hparams.n_expert_used(i) == 0 || hparams.n_expert_used(i) > hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk active expert count in layer %u", i));
        }
        if (hparams.moe_latent_size == 0 || hparams.moe_latent_size > max_width ||
                hparams.n_ff_exp(i) > max_width ||
                hparams.n_ff_exp(i) > max_elements / hparams.moe_latent_size / hparams.n_expert) {
            throw std::runtime_error(format("invalid NemoChonk expert dimensions in layer %u", i));
        }
    }
}

void llama_model_nemochonk::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_stream = hparams.dsv4_hc_mult;

    tok_embd     = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,   "weight"), {n_embd, n_vocab}, 0);
    output       = create_tensor(tn(LLM_TENSOR_OUTPUT,       "weight"), {n_embd, n_vocab}, 0);
    const bool draft = n_layer_nextn > 0;
    if (draft && !ml.load_mtp) {
        throw std::runtime_error("load the NemoChonk MTP head as a draft model");
    }
    if (!draft) {
        output_norm  = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,  "weight"), {n_embd}, 0);
        hc_head_read = create_tensor(tn(LLM_TENSOR_HC_HEAD_READ, "weight"), {n_stream}, 0);
    }

    for (int i = draft ? n_layer : 0; i < n_layer_all; ++i) {
        auto & l = layers[i];

        l.attn_norm     = create_tensor(tn(LLM_TENSOR_ATTN_NORM,     "weight", i), {n_embd}, 0);
        if (draft) {
            l.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2*n_embd, n_embd}, 0);
            l.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, 0);
            l.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, 0);
            l.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, 0);
        } else {
            l.hc_attn_read  = create_tensor(tn(LLM_TENSOR_HC_ATTN_READ,  "weight", i), {n_stream}, 0);
            l.hc_attn_write = create_tensor(tn(LLM_TENSOR_HC_ATTN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_attn_mix   = create_tensor(tn(LLM_TENSOR_HC_ATTN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (hparams.is_recr(i)) {
            const int64_t h = hparams.ssm_n_group;
            const int64_t d = hparams.ssm_d_state*h;
            const int64_t v = hparams.ssm_d_inner;
            const int64_t r = hparams.ssm_householder_count;
            const int64_t k = hparams.ssm_d_conv;

            l.wq         = create_tensor(tn(LLM_TENSOR_ATTN_Q,       "weight", i), {n_embd, d}, 0);
            l.wk         = create_tensor(tn(LLM_TENSOR_ATTN_K,       "weight", i), {n_embd, d*r}, 0);
            l.wv         = create_tensor(tn(LLM_TENSOR_ATTN_V,       "weight", i), {n_embd, v*r}, 0);
            l.wo         = create_tensor(tn(LLM_TENSOR_ATTN_OUT,     "weight", i), {v, n_embd}, 0);
            l.wg         = create_tensor(tn(LLM_TENSOR_ATTN_GATE,    "weight", i), {n_embd, v}, 0);
            l.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,   "weight", i), {k, d + r*(d + v)}, 0);
            l.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,    "weight", i), {n_embd, h}, 0);
            l.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,     "weight", i), {n_embd, h*r}, 0);
            l.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN, "weight", i), {h}, 0);
            l.ssm_dt_b   = create_tensor(tn(LLM_TENSOR_SSM_DT,       "bias",   i), {h}, 0);
            l.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,     "weight", i), {v}, 0);
        } else {
            const int64_t h = hparams.indexer_n_head;
            const int64_t d = hparams.indexer_head_size;

            l.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), {n_embd, n_embd_head_k*n_head}, 0);
            l.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), {n_embd, hparams.n_embd_k_gqa(i)}, 0);
            l.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), {n_embd, hparams.n_embd_v_gqa(i)}, 0);
            l.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), {n_embd_head_v*n_head, n_embd}, 0);

            l.indexer_q_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "weight", i), {n_embd}, 0);
            l.indexer_q_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM,   "bias",   i), {n_embd}, 0);
            l.indexer_k_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "weight", i), {d}, 0);
            l.indexer_k_norm_b = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,   "bias",   i), {d}, 0);
            l.indexer_attn_q_b = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B, "weight", i), {n_embd, d*h}, 0);
            l.indexer_attn_k   = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,   "weight", i), {n_embd, d}, 0);
            l.indexer_proj     = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,     "weight", i), {n_embd, h}, 0);
        }

        if (!hparams.n_ff(i) && !hparams.n_ff_exp(i)) {
            continue;
        }

        l.ffn_norm     = create_tensor(tn(LLM_TENSOR_FFN_NORM,     "weight", i), {n_embd}, 0);
        if (!draft) {
            l.hc_ffn_read  = create_tensor(tn(LLM_TENSOR_HC_FFN_READ,  "weight", i), {n_stream}, 0);
            l.hc_ffn_write = create_tensor(tn(LLM_TENSOR_HC_FFN_WRITE, "weight", i), {n_stream}, 0);
            l.hc_ffn_mix   = create_tensor(tn(LLM_TENSOR_HC_FFN_MIX,   "weight", i), {n_stream, n_stream}, 0);
        }

        if (!hparams.n_ff_exp(i)) {
            l.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, hparams.n_ff(i)}, 0);
            l.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {hparams.n_ff(i), n_embd}, 0);
        } else {
            const int64_t d = hparams.moe_latent_size;
            const int64_t f = hparams.n_ff_exp(i);

            if (!draft) {
                l.hc_moe_read = create_tensor(tn(LLM_TENSOR_HC_MOE_READ, "weight", i), {n_stream}, 0);
            }
            l.ffn_pre_exp_norm = create_tensor(tn(LLM_TENSOR_FFN_PRE_EXP_NORM, "weight", i), {n_embd}, draft ? TENSOR_NOT_REQUIRED : 0);
            l.ffn_gate_inp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,     "weight", i), {n_embd, n_expert}, 0);
            l.ffn_exp_probs_b  = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B,  "bias",   i), {n_expert}, 0);
            l.ffn_latent_down  = create_tensor(tn(LLM_TENSOR_FFN_LATENT_DOWN,  "weight", i), {n_embd, d}, 0);
            l.ffn_latent_up    = create_tensor(tn(LLM_TENSOR_FFN_LATENT_UP,    "weight", i), {d, n_embd}, 0);
            l.ffn_routed_norm  = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_NORM,  "weight", i), {d}, 0);
            l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", i), {d, f, n_expert}, 0);
            l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    "weight", i), {f, d, n_expert}, 0);
            l.ffn_up_shexp     = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,     "weight", i), {n_embd, f}, 0);
            l.ffn_down_shexp   = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,   "weight", i), {f, n_embd}, 0);
        }
    }
}

std::unique_ptr<llm_graph_context> llama_model_nemochonk::build_arch_graph(const llm_graph_params & params) const {
    return std::make_unique<graph>(params);
}

llama_model_nemochonk::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const bool draft = params.gtype == LLM_GRAPH_TYPE_DECODER_MTP;
    if (draft != (hparams.n_layer_nextn > 0)) {
        throw std::runtime_error("NemoChonk requires a separate --mtp draft GGUF");
    }
    auto * inp = build_inp_mem_hybrid();
    const int il_mtp = hparams.n_layer();
    if (draft && cparams.mtp_draft_steps > 1 && ubatch.token != nullptr &&
        n_tokens >= cparams.mtp_draft_steps && n_outputs == 1 &&
        inp->get_attn()->get_v_idxs()->ne[0] == n_tokens &&
        inp->get_attn()->self_attn_mask.rows == nullptr &&
        inp->get_attn()->mctx->get_k(ctx0, il_mtp)->ne[3] == 1) {
        build_mtp_unrolled(inp, cparams.mtp_draft_steps);
        return;
    }
    auto * ids = build_inp_out_ids();
    auto * x = draft ? build_mtp(inp) : build_trunk(inp);
    if (crop_before_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    res->t_h_nextn = x;
    if (crop_after_nextn(ids)) {
        x = ggml_get_rows(ctx0, x, ids);
    }
    cb(x, "result_norm", -1);
    res->t_embd = x;
    res->t_logits = build_lora_mm(model.output, x);
    cb(res->t_logits, "result_output", -1);
}

ggml_tensor * llama_model_nemochonk::graph::build_trunk(llm_graph_input_mem_hybrid * inp) {
    auto * x = build_inp_embd(model.tok_embd);

    const int64_t n_stream = hparams.dsv4_hc_mult;
    auto * streams = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, x, 1, n_embd*n_tokens), n_stream, n_embd*n_tokens, 1, 1);
    auto read = [&](ggml_tensor * weights, ggml_tensor * norm, int il) {
        auto * sum = build_lora_mm(weights, streams);
        return build_norm(ggml_reshape_2d(ctx0, sum, n_embd, n_tokens), norm, nullptr, LLM_NORM_RMS, il);
    };
    auto write_mixed = [&](ggml_tensor * mixed, ggml_tensor * weights, ggml_tensor * update) {
        auto * w = ggml_reshape_2d(ctx0, weights, 1, n_stream);
        auto * u = ggml_reshape_2d(ctx0, update, 1, n_embd*n_tokens);
        streams = ggml_add(ctx0, mixed, build_lora_mm(w, u));
    };

    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        auto * attn_mixed = build_lora_mm(l.hc_attn_mix, streams);
        ggml_build_forward_expand(gf, attn_mixed);
        auto * cur      = read(l.hc_attn_read, l.attn_norm, il);
        res->t_layer_inp[il] = cur;
        auto * shortcut = l.hc_moe_read ? read(l.hc_moe_read, l.ffn_pre_exp_norm, il) : nullptr;
        cb(cur, "attn_norm", il);
        ggml_build_forward_expand(gf, cur);
        if (hparams.is_recr(il)) {
            cur = build_gdp(inp->get_recr(), cur, il);
        } else {
            cur = build_mqa(inp, cur, il);
        }
        write_mixed(attn_mixed, l.hc_attn_write, cur);
        if (l.ffn_norm) {
            auto * ffn_mixed = build_lora_mm(l.hc_ffn_mix, streams);
            ggml_build_forward_expand(gf, ffn_mixed);
            cur = read(l.hc_ffn_read, l.ffn_norm, il);
            ggml_build_forward_expand(gf, cur);
            if (shortcut) {
                cur = build_moe(cur, shortcut, il);
            } else {
                cur = build_ffn(cur,
                        l.ffn_up,   nullptr,
                        nullptr,    nullptr,
                        l.ffn_down, nullptr,
                        nullptr,
                        LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
            }
            write_mixed(ffn_mixed, l.hc_ffn_write, cur);
        }
        cb(streams, "l_out", il);
    }
    auto * out = read(model.hc_head_read, model.output_norm, -1);
    res->t_layer_inp[n_layer] = out;
    return out;
}

ggml_tensor * llama_model_nemochonk::graph::build_mtp(llm_graph_input_mem_hybrid * inp) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    auto * e = ubatch.token ? ggml_get_rows(ctx0, model.tok_embd, input->tokens) : input->embd;
    auto * h = input->h;
    res->add_input(std::move(input));

    e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
    auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
    auto * residual = ggml_add(ctx0, x, build_mqa(inp, cur, il));
    cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
    auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
    cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
    return build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);
}

void llama_model_nemochonk::graph::build_mtp_unrolled(llm_graph_input_mem_hybrid * inp, int32_t n_unroll) {
    const int il = hparams.n_layer();
    const auto & l = model.layers[il];
    ggml_build_forward_expand(gf, inp->get_recr()->s_copy);

    ASSERT_EMBD_OR_TOKEN(ubatch);
    auto input = std::make_unique<llm_graph_input_embd_h>(n_embd, n_embd);
    input->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    input->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_set_input(input->tokens);
    ggml_set_input(input->embd);
    input->h = build_inp_embd_state(input.get(), n_embd);
    ggml_tensor * inp_tokens = input->tokens;
    ggml_tensor * inp_h      = input->h;
    res->add_input(std::move(input));

    const int64_t n_real = n_tokens - (n_unroll - 1);
    ggml_tensor * step_tok = nullptr;
    ggml_tensor * step_h   = nullptr;

    for (int32_t step = 0; step < n_unroll; ++step) {
        const int64_t t0 = (step == 0) ? 0 : (n_real + step - 1);
        const int64_t nt = (step == 0) ? n_real : 1;
        const int64_t n_fut_zero = (step == 0) ? (n_unroll - 1) : 0;

        ggml_tensor * tok_in = (step == 0) ? ggml_view_1d(ctx0, inp_tokens, n_real, 0) : step_tok;
        ggml_tensor * e = ggml_get_rows(ctx0, model.tok_embd, tok_in);
        ggml_tensor * h = (step == 0) ? ggml_view_2d(ctx0, inp_h, n_embd, n_real, inp_h->nb[1], 0) : step_h;

        e = build_norm(e, l.nextn.enorm, nullptr, LLM_NORM_RMS, il);
        h = build_norm(h, l.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
        auto * x = build_lora_mm(l.nextn.eh_proj, ggml_concat(ctx0, e, h, 0));
        auto * cur = build_norm(x, l.attn_norm, nullptr, LLM_NORM_RMS, il);
        auto * residual = ggml_add(ctx0, x, build_mqa_step(inp, cur, il, t0, nt, n_fut_zero));
        cur = build_norm(residual, l.ffn_norm, nullptr, LLM_NORM_RMS, il);
        auto * routed = l.ffn_pre_exp_norm ? build_norm(x, l.ffn_pre_exp_norm, nullptr, LLM_NORM_RMS, il) : cur;
        cur = ggml_add(ctx0, residual, build_moe(cur, routed, il));
        cur = build_norm(cur, l.nextn.shared_head_norm, nullptr, LLM_NORM_RMS, il);

        ggml_tensor * cur_out = (nt > 1)
            ? ggml_view_2d(ctx0, cur, n_embd, 1, cur->nb[1], (nt - 1) * cur->nb[1])
            : cur;
        cb(cur_out, "result_norm", -1);

        ggml_tensor * logits = build_lora_mm(model.output, cur_out);
        cb(logits, "result_output", -1);

        constexpr int32_t k_prob = 16;
        ggml_tensor * logits_1d  = ggml_reshape_1d(ctx0, logits, logits->ne[0]);
        ggml_tensor * top_k      = ggml_top_k(ctx0, logits_1d, k_prob);
        ggml_tensor * top_logits = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, logits_1d, 1, logits_1d->ne[0]), top_k), k_prob);
        ggml_tensor * best_i     = ggml_argmax(ctx0, top_logits);
        ggml_tensor * tok_s      = ggml_reshape_1d(ctx0,
                ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, top_k, 1, k_prob), best_i), 1);
        cb(tok_s, "mtp_draft_tok", step);
        ggml_build_forward_expand(gf, tok_s);
        res->t_mtp_draft.push_back(tok_s);

        ggml_tensor * top_probs = ggml_soft_max(ctx0, top_logits);
        ggml_tensor * p_s       = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, top_probs, 1, k_prob), best_i);
        ggml_build_forward_expand(gf, p_s);
        res->t_mtp_draft_p.push_back(p_s);

        if (step + 1 < n_unroll) {
            step_tok = tok_s;
            step_h   = cur_out;
        } else {
            res->t_h_nextn = cur_out;
        }
    }
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa_step(
        llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, int64_t t0, int64_t nt, int64_t n_fut_zero) {
    const auto & l = model.layers[il];
    auto * attn = inp->get_attn();
    const auto * mctx_cur = attn->mctx;

    auto * q_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, nt);
    auto * k_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), nt);
    auto * v_cur = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), nt);

    auto * k_idxs_s = ggml_view_1d(ctx0, attn->get_k_idxs(), nt, t0 * sizeof(int64_t));
    auto * v_idxs_s = ggml_view_1d(ctx0, attn->get_v_idxs(), nt, t0 * sizeof(int64_t));
    auto * raw_mask = attn->self_attn_mask.raw;
    auto * raw_mask_s = ggml_view_4d(ctx0, raw_mask,
            raw_mask->ne[0], nt, raw_mask->ne[2], raw_mask->ne[3],
            raw_mask->nb[1], raw_mask->nb[2], raw_mask->nb[3],
            t0 * raw_mask->nb[1]);

    auto * mask = build_indexer_mask_step(inp, x, il, t0, nt, n_fut_zero, k_idxs_s, raw_mask_s);

    if (attn->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, attn->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, attn->self_k_rot[il]);
    }
    if (attn->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, attn->self_v_rot[il]);
    }
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs_s, il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs_s, il));

    auto * k = mctx_cur->get_k(ctx0, il);
    auto * v = mctx_cur->get_v(ctx0, il);
    auto * kq_mask = mask ? mask : raw_mask_s;

    ggml_tensor * cur = build_attn_mha(q_cur, k, v, kq_mask, nullptr, nullptr, nullptr, nullptr, nullptr, mask ? hparams.indexer_top_k : 0,
            1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
    cb(cur, "kqv_out", il);

    if (attn->self_v_rot[il]) {
        cur = ggml_reshape_3d(ctx0, cur, n_embd_head_v, n_head, nt);
        cur = llama_mul_mat_hadamard(ctx0, cur, attn->self_v_rot[il]);
        cur = ggml_reshape_2d(ctx0, cur, n_embd_head_v * n_head, nt);
    }
    if (l.wo) {
        cur = build_lora_mm(l.wo, cur);
    }
    return cur;
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask_step(
        llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il,
        int64_t t0, int64_t nt, int64_t n_fut_zero,
        ggml_tensor * k_idxs_s, ggml_tensor * raw_mask_s) {
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, nt);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, k_idxs_s, il));

    if (n_fut_zero > 0) {
        auto * fut_idxs = ggml_view_1d(ctx0, attn->get_k_idxs(), n_fut_zero, (t0 + nt) * sizeof(int64_t));
        auto * k_fut = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, dim, 1, n_fut_zero), 0.0f);
        ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k_fut, fut_idxs, il));
    }

    if (cache->get_n_kv() <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, nt, 1);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, nt, 1, 1);

    auto * mask_f16 = raw_mask_s->type == GGML_TYPE_F16 ? raw_mask_s : ggml_cast(ctx0, raw_mask_s, GGML_TYPE_F16);
    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(raw_mask_s, indices, il);
}

static ggml_tensor * nemochonk_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;
    ggml_tensor * args[] = { top_k, score, nullptr, nullptr };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[3] = { (int32_t) n_kv, (int32_t) n_group, 1 };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));
    return res;
}

ggml_tensor * llama_model_nemochonk::graph::build_mqa(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    auto * q = ggml_reshape_3d(ctx0, build_lora_mm(l.wq, x), n_embd_head_k, n_head, n_tokens);
    auto * k = ggml_reshape_3d(ctx0, build_lora_mm(l.wk, x), n_embd_head_k, hparams.n_head_kv(il), n_tokens);
    auto * v = ggml_reshape_3d(ctx0, build_lora_mm(l.wv, x), n_embd_head_v, hparams.n_head_kv(il), n_tokens);
    ggml_tensor * sel_rows = nullptr;
    auto * mask = build_indexer_mask(inp, x, il, &sel_rows);
    if (sel_rows != nullptr && inp->get_attn()->mctx->get_k_scale(il) == nullptr && inp->get_attn()->mctx->get_v_scale(il) == nullptr) {
        auto * attn_inp = inp->get_attn();
        const auto * mctx_cur = attn_inp->mctx;
        if (attn_inp->self_k_rot[il]) {
            q = llama_mul_mat_hadamard(ctx0, q, attn_inp->self_k_rot[il]);
            k = llama_mul_mat_hadamard(ctx0, k, attn_inp->self_k_rot[il]);
        }
        if (attn_inp->self_v_rot[il]) {
            v = llama_mul_mat_hadamard(ctx0, v, attn_inp->self_v_rot[il]);
        }
        ggml_build_forward_expand(gf, q);
        ggml_build_forward_expand(gf, v);
        ggml_build_forward_expand(gf, k);
        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k, attn_inp->get_k_idxs(), il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v, attn_inp->get_v_idxs(), il));
        ggml_tensor * kv_k = mctx_cur->get_k(ctx0, il);
        ggml_tensor * kv_v = mctx_cur->get_v(ctx0, il);
        const int64_t n_group = mask->ne[1] / sel_rows->ne[1];
        const int64_t n_pad   = n_group * sel_rows->ne[1] - n_tokens;
        GGML_ASSERT(kv_k->ne[3] == 1 && mask->ne[1] == n_group * sel_rows->ne[1] && n_pad >= 0);
        ggml_tensor * sel = ggml_reshape_4d(ctx0, mask, mask->ne[0], n_group, 1, sel_rows->ne[1]);
        ggml_tensor * q_in = n_pad > 0 ? ggml_pad(ctx0, q, 0, 0, n_pad, 0) : q;
        ggml_tensor * cur = build_attn_mha(q_in, kv_k, kv_v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0,
                1.0f/sqrtf(n_embd_head_k), il, mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il));
        if (n_pad > 0) {
            cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
        }
        cb(cur, "kqv_out", il);
        if (attn_inp->self_v_rot[il]) {
            cur = llama_mul_mat_hadamard(ctx0, cur, attn_inp->self_v_rot[il]);
        }
        return l.wo ? build_lora_mm(l.wo, cur) : cur;
    }
    return build_attn(inp->get_attn(), l.wo, nullptr, q, k, v, nullptr, nullptr, nullptr, 1.0f/sqrtf(n_embd_head_k), il, mask, mask ? hparams.indexer_top_k : 0);
}

ggml_tensor * llama_model_nemochonk::graph::build_moe(ggml_tensor * x, ggml_tensor * routed, int il) {
    const auto & l = model.layers[il];
    auto * logits = build_lora_mm(l.ffn_gate_inp, routed);
    auto * latent = build_lora_mm(l.ffn_latent_down, routed);
    latent = build_moe_ffn(latent,
            l.ffn_gate_inp,
            l.ffn_up_exps,
            nullptr,
            l.ffn_down_exps,
            l.ffn_exp_probs_b,
            hparams.n_expert, hparams.n_expert_used(il),
            LLM_FFN_RELU_SQR, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il, logits);
    latent = build_norm(latent, l.ffn_routed_norm, nullptr, LLM_NORM_RMS, il);
    auto * shared = build_ffn(x,
            l.ffn_up_shexp,   nullptr,
            nullptr,          nullptr,
            l.ffn_down_shexp, nullptr,
            nullptr,
            LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);
    return ggml_add(ctx0, shared, build_lora_mm(l.ffn_latent_up, latent));
}

ggml_tensor * llama_model_nemochonk::graph::build_indexer_mask(llm_graph_input_mem_hybrid * inp, ggml_tensor * x, int il, ggml_tensor ** sel_rows) {
    if (sel_rows) {
        *sel_rows = nullptr;
    }
    const auto & l = model.layers[il];
    const auto * cache = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)->get_idx();
    const auto * attn = inp->get_attn();
    const int64_t dim = hparams.indexer_head_size;
    const int64_t heads = hparams.indexer_n_head;

    auto * k = build_lora_mm(l.indexer_attn_k, x);
    k = build_norm(k, l.indexer_k_norm, l.indexer_k_norm_b, LLM_NORM, il);
    k = ggml_reshape_3d(ctx0, k, dim, 1, n_tokens);
    ggml_build_forward_expand(gf, cache->cpy_k(ctx0, k, attn->get_k_idxs(), il));

    const int64_t n_kv = cache->get_n_kv();
    if (n_kv <= hparams.indexer_top_k) {
        return nullptr;
    }

    auto * keys = cache->get_k(ctx0, il);
    const int64_t streams = keys->ne[3];
    const int64_t tokens = n_tokens / streams;
    auto * q = build_norm(x, l.indexer_q_norm, l.indexer_q_norm_b, LLM_NORM, il);
    q = ggml_reshape_4d(ctx0, build_lora_mm(l.indexer_attn_q_b, q), dim, heads, tokens, streams);
    auto * weights = ggml_scale(ctx0, build_lora_mm(l.indexer_proj, x), 1.0f/sqrtf(float(dim*heads)));
    weights = ggml_reshape_4d(ctx0, weights, heads, tokens, 1, streams);

    auto * mask = attn->self_attn_mask.raw;
    auto * mask_f16 = mask->type == GGML_TYPE_F16 ? mask : ggml_cast(ctx0, mask, GGML_TYPE_F16);

    static const bool use_kv_rows = []() {
        const char * e = std::getenv("LLAMA_NEMOCHONK_KV_ROWS");
        return e ? (std::atoi(e) != 0) : true;
    }();
    if (use_kv_rows && sel_rows != nullptr && cparams.flash_attn && cparams.fused_top_k_mask && streams == 1) {
        static const int64_t idx_chunk_cfg = []() {
            const char * e = std::getenv("LLAMA_NEMOCHONK_IDX_CHUNK");
            int64_t v = e ? std::atoi(e) : 64;
            return std::max<int64_t>(8, (v / 8) * 8);
        }();
        const int64_t n_top   = hparams.indexer_top_k;
        const int64_t n_group = (tokens <= 8 * (int64_t) ubatch.n_seqs_unq && tokens <= 64) ? 1 : 8;
        const int64_t n_res   = std::min<int64_t>(GGML_PAD(n_kv, 256), n_group * GGML_PAD(n_top, 256));
        const int64_t chunk   = (tokens > idx_chunk_cfg && n_kv > 16384) ? idx_chunk_cfg : tokens;

        if (chunk >= tokens) {
            auto * scores  = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
            cb(scores, "indexer_score", il);
            auto * indices = ggml_top_k(ctx0, scores, n_top);
            cb(indices, "indexer_top_k", il);
            *sel_rows = nemochonk_top_k_rows(ctx0, indices, scores, n_kv, n_res, n_group, GGML_TYPE_I32);
            auto * sel = nemochonk_top_k_rows(ctx0, indices, scores, n_kv, n_res, n_group, GGML_TYPE_F16);
            cb(*sel_rows, "indexer_sel_rows", il);
            cb(sel, "indexer_sel", il);
            return sel;
        }

        // Reuse the same mask chunk views across all MQA layers so ggml_backend_sched
        // copies each host->GPU mask slice only once instead of once per layer.
        if (idx_mask_src != mask_f16 || idx_mask_chunk != chunk) {
            idx_mask_src   = mask_f16;
            idx_mask_chunk = chunk;
            idx_mask_chunks.clear();
            for (int64_t t0 = 0; t0 < tokens; t0 += chunk) {
                const int64_t nt_c = std::min<int64_t>(chunk, tokens - t0);
                idx_mask_chunks.push_back(ggml_view_4d(
                        ctx0, mask_f16, n_kv, nt_c, 1, 1,
                        mask_f16->nb[1], mask_f16->nb[2], mask_f16->nb[3], (size_t) t0 * mask_f16->nb[1]));
            }
        }

        ggml_tensor * rows_all = nullptr;
        ggml_tensor * sel_all  = nullptr;
        for (size_t ci = 0; ci < idx_mask_chunks.size(); ++ci) {
            const int64_t t0   = (int64_t) ci * chunk;
            const int64_t nt_c = std::min<int64_t>(chunk, tokens - t0);
            auto * q_c = ggml_view_4d(ctx0, q, dim, heads, nt_c, 1, q->nb[1], q->nb[2], q->nb[3], (size_t) t0 * q->nb[2]);
            auto * w_c = ggml_view_4d(ctx0, weights, heads, nt_c, 1, 1, weights->nb[1], weights->nb[2], weights->nb[3], (size_t) t0 * weights->nb[1]);
            auto * m_c = idx_mask_chunks[ci];
            auto * scores_c  = ggml_lightning_indexer(ctx0, q_c, keys, w_c, m_c);
            auto * indices_c = ggml_top_k(ctx0, scores_c, n_top);
            auto * rows_c    = nemochonk_top_k_rows(ctx0, indices_c, scores_c, n_kv, n_res, n_group, GGML_TYPE_I32);
            auto * sel_c     = nemochonk_top_k_rows(ctx0, indices_c, scores_c, n_kv, n_res, n_group, GGML_TYPE_F16);
            ggml_build_forward_expand(gf, rows_c);
            ggml_build_forward_expand(gf, sel_c);
            rows_all = rows_all ? ggml_concat(ctx0, rows_all, rows_c, 1) : rows_c;
            sel_all  = sel_all  ? ggml_concat(ctx0, sel_all,  sel_c,  1) : sel_c;
        }
        *sel_rows = rows_all;
        cb(*sel_rows, "indexer_sel_rows", il);
        cb(sel_all, "indexer_sel", il);
        return sel_all;
    }

    auto * scores = ggml_lightning_indexer(ctx0, q, keys, weights, mask_f16);
    cb(scores, "indexer_score", il);
    auto * indices = ggml_top_k(ctx0, scores, hparams.indexer_top_k);
    cb(indices, "indexer_top_k", il);
    return build_top_k_mask(mask, indices, il);
}

ggml_tensor * llama_model_nemochonk::graph::build_gdp(llm_graph_input_rs * inp, ggml_tensor * x, int il) {
    const auto & l = model.layers[il];
    const int64_t h = hparams.ssm_n_group;
    const int64_t d = hparams.ssm_d_state;
    const int64_t v = hparams.ssm_d_inner/h;
    const int64_t r = hparams.ssm_householder_count;
    const int64_t t = ubatch.n_seq_tokens;
    const int64_t s = ubatch.n_seqs;
    const int64_t d_conv = hparams.ssm_d_conv;
    const int64_t n_conv = d_conv - 1;
    const int64_t q_ch = h*d;
    const int64_t k_ch = r*h*d;
    const int64_t v_ch = r*h*v;
    const int64_t channels = q_ch + k_ch + v_ch;
    GGML_ASSERT(ubatch.equal_seqs() && t*s == n_tokens);

    static const bool use_single_conv = getenv("LLAMA_NEMOCHONK_SINGLE_CONV") ? atoi(getenv("LLAMA_NEMOCHONK_SINGLE_CONV")) != 0 : true;

    ggml_tensor * q     = nullptr;
    ggml_tensor * k     = nullptr;
    ggml_tensor * value = nullptr;

    if (use_single_conv) {
        auto * qp = build_lora_mm(l.wq, x);
        auto * kp = build_lora_mm(l.wk, x);
        auto * vp = build_lora_mm(l.wv, x);
        ggml_build_forward_expand(gf, qp);
        ggml_build_forward_expand(gf, kp);
        ggml_build_forward_expand(gf, vp);
        auto * qkv = ggml_concat(ctx0, ggml_concat(ctx0, qp, kp, 0), vp, 0);
        ggml_build_forward_expand(gf, qkv);
        qkv = ggml_reshape_3d(ctx0, qkv, channels, t, s);
        auto * conv  = build_conv_state(inp, inp->mctx->get_r_l(il), qkv, d_conv, channels, il);
        auto * conv_out = ggml_ssm_conv(ctx0, conv, l.ssm_conv1d);
        if (inp && inp->tree_parent != nullptr) {
            conv_out->src[2] = inp->tree_parent;
        }
        auto * mixed = ggml_silu(ctx0, conv_out);

        if (t == 1 && s == 1) {
            auto * q_in = ggml_view_4d(ctx0, mixed, d, h, 1, 1, d*mixed->nb[0], d*h*mixed->nb[0], mixed->nb[1], 0);
            auto * k_in = ggml_view_4d(ctx0, mixed, d, h, r, 1, d*mixed->nb[0], d*h*mixed->nb[0], mixed->nb[1], q_ch*mixed->nb[0]);
            auto * v_in = ggml_view_4d(ctx0, mixed, v, h, r, 1, v*mixed->nb[0], v*h*mixed->nb[0], mixed->nb[1], (q_ch + k_ch)*mixed->nb[0]);
            q     = build_gdn_l2_norm(ctx0, q_in, 1e-6f);
            k     = build_gdn_l2_norm(ctx0, k_in, 1e-6f);
            value = v_in;
        } else {
            auto part = [&](int64_t offset, int64_t width, int64_t steps) {
                return ggml_view_4d(ctx0, mixed, width, h, steps, n_tokens,
                        width*mixed->nb[0], width*h*mixed->nb[0], mixed->nb[1], offset*mixed->nb[0]);
            };
            q     = ggml_reshape_4d(ctx0, build_gdn_l2_norm(ctx0, part(0,         d, 1), 1e-6f), d, h, t,   s);
            k     = ggml_reshape_4d(ctx0, build_gdn_l2_norm(ctx0, part(q_ch,      d, r), 1e-6f), d, h, t*r, s);
            value = ggml_reshape_4d(ctx0, ggml_cont(ctx0, part(q_ch + k_ch, v, r)),              v, h, t*r, s);
        }
    } else {
        auto * conv_states_all = inp->mctx->get_r_l(il);
        auto * conv_states_seq = build_rs(inp, conv_states_all, conv_states_all->ne[0], s);
        const auto kv_head = inp->mctx->get_head();
        const int64_t n_hist = n_conv + cparams.n_rs_seq + 1;
        const size_t elem_sz = ggml_element_size(conv_states_all);

        auto run_conv = [&](ggml_tensor * proj_w, int64_t ch_off, int64_t ch_len) -> ggml_tensor * {
            auto * xp = ggml_reshape_3d(ctx0, build_lora_mm(proj_w, x), ch_len, t, s);
            auto * cw = ggml_view_2d(ctx0, l.ssm_conv1d, d_conv, ch_len, l.ssm_conv1d->nb[1], ch_off * l.ssm_conv1d->nb[1]);
            ggml_tensor * conv_in = nullptr;
            if (cparams.rs_replay) {
                auto * hist_flat = ggml_view_2d(ctx0, conv_states_seq, n_hist * ch_len, s,
                        conv_states_seq->nb[1], n_hist * ch_off * elem_sz);
                auto * hist = ggml_reshape_3d(ctx0, hist_flat, ch_len, n_hist, s);
                auto * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, inp->rep_cols_r), xp, 1);
                conv_in = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
                const int64_t n_dst = (t <= cparams.n_rs_seq + 1) ? n_conv + t : n_conv;
                auto * tail = ggml_view_3d(ctx0, cols, ch_len, n_dst, s,
                        cols->nb[1], cols->nb[2], (n_conv + t - n_dst) * cols->nb[1]);
                auto * dst_slice = ggml_view_2d(ctx0, conv_states_all, n_hist * ch_len, conv_states_all->ne[1],
                        conv_states_all->nb[1], n_hist * ch_off * elem_sz);
                auto * dst_3d = ggml_reshape_3d(ctx0, dst_slice, ch_len, n_hist, conv_states_all->ne[1]);
                auto * dst_v  = ggml_view_3d(ctx0, dst_3d, ch_len, n_dst, s,
                        dst_3d->nb[1], dst_3d->nb[2], kv_head * dst_3d->nb[2]);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, dst_v));
            } else {
                auto * cs_flat = ggml_view_2d(ctx0, conv_states_seq, n_conv * ch_len, s,
                        conv_states_seq->nb[1], n_conv * ch_off * elem_sz);
                auto * cs_3d = ggml_reshape_3d(ctx0, cs_flat, n_conv, ch_len, s);
                conv_in = ggml_concat(ctx0, cs_3d, ggml_transpose(ctx0, xp), 0);
                build_conv_state_store(inp, conv_states_all, conv_in, n_conv, n_conv * ch_off * elem_sz);
            }
            auto * conv_out = ggml_ssm_conv(ctx0, conv_in, cw);
            if (inp && inp->tree_parent != nullptr) {
                conv_out->src[2] = inp->tree_parent;
            }
            return ggml_silu(ctx0, conv_out);
        };

        auto * mixed_q = run_conv(l.wq, 0,         q_ch);
        auto * mixed_k = run_conv(l.wk, q_ch,      k_ch);
        auto * mixed_v = run_conv(l.wv, q_ch+k_ch, v_ch);

        q     = build_gdn_l2_norm(ctx0, ggml_reshape_4d(ctx0, mixed_q, d, h, t,   s), 1e-6f);
        k     = build_gdn_l2_norm(ctx0, ggml_reshape_4d(ctx0, mixed_k, d, h, t*r, s), 1e-6f);
        value = ggml_reshape_4d(ctx0, mixed_v, v, h, t*r, s);
    }

    auto * beta = ggml_sigmoid(ctx0, build_lora_mm(l.ssm_beta, x));
    auto * g = ggml_softplus(ctx0, ggml_add(ctx0, build_lora_mm(l.ssm_alpha, x), l.ssm_dt_b));
    g = ggml_mul(ctx0, g, l.ssm_a);
    if (hparams.ssm_decay_min < 0.0f) {
        g = ggml_clamp(ctx0, g, hparams.ssm_decay_min, 0.0f);
    }

    auto * states = inp->mctx->get_s_l(il);
    auto * state  = ggml_reshape_4d(ctx0, build_rs(inp, states, hparams.n_embd_s(), s), d, v, h, s);
    auto * out = build_recurrent_attn(inp, states,
            q,
            k,
            value,
            ggml_reshape_4d(ctx0, g,    1, h, t,   s),
            ggml_reshape_4d(ctx0, beta, 1, h, t*r, s), state, il, r);
    out = ggml_reshape_2d(ctx0, out, v*h, n_tokens);
    out = ggml_mul(ctx0, out, ggml_silu(ctx0, build_lora_mm(l.wg, x)));
    out = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, out, v, h, n_tokens), hparams.f_norm_rms_eps);
    out = ggml_mul(ctx0, ggml_reshape_2d(ctx0, out, v*h, n_tokens), l.ssm_norm);
    return build_lora_mm(l.wo, out);
}
