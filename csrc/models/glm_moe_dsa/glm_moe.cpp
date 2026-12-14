#include "glm_moe.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../utils.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"
#include "glm_debug_dump.hpp"
#include "runtime/runtime.hpp"
#include <base/add.h>
#include <base/cast.h>
#include <base/cat.h>
#include <base/grouped_topk.h>
#include <base/moe_argsort_bincount.h>
#include <base/moe_expand_input.h>
#include <base/moe_sum_weighted.h>
#include <base/mul.h>
#include <base/silu_and_mul_quant.h>
#include <base/w4a8_group_gemm.h>
#include <cstdint>
#include <stdexcept>

namespace infinilm::models::glm_moe_dsa {

// ------------------------------------------------------------------ router
GlmTopKRouter::GlmTopKRouter(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmTopKRouter construction requires eager Runtime");
    }
    if (!model_config) {
        throw std::invalid_argument("GlmTopKRouter requires configuration");
    }
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        num_experts_ = model_config->get<size_t>("n_routed_experts");
        top_k_ = model_config->get<size_t>("num_experts_per_tok");
        num_expert_group_ = model_config->get_or<size_t>("n_group", 1);
        topk_group_ = model_config->get_or<size_t>("topk_group", 1);
        renormalize_ = model_config->get_or<bool>("norm_topk_prob", true);
        routed_scaling_factor_ = model_config->get_or<double>("routed_scaling_factor", 1.0);
        if (!num_experts_ || !top_k_ || top_k_ > num_experts_) {
            throw std::invalid_argument("GlmTopKRouter expert/topk geometry is invalid");
        }
        if (model_config->get_or<std::string>("scoring_func", "sigmoid") != "sigmoid") {
            throw std::invalid_argument("GlmTopKRouter only implements the sigmoid (noaux_tc) scorer");
        }
        weight_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size}, dtype);
        this->bind_weight("weight", weight_);
        e_score_correction_bias_ = infinilm::weights::Weight(runtime, {num_experts_}, infinilm::runtime::DataType::kFloat32);
        this->bind_weight("e_score_correction_bias", e_score_correction_bias_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
GlmTopKRouter::forward(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 2);
    const size_t ntoken = hidden_states->shape()[0];
    auto router_logits = infinilm::layers::linear::dense_projection(runtime, hidden_states, weight_.tensor(), std::nullopt, 1.0f);
    // GLM's e_score_correction_bias is ~34, where bf16 resolution (0.25) exceeds the sigmoid
    // score range. Select in fp32 like vLLM (`scores.float() + bias`) instead of the Score dtype.
    if (router_logits->dtype() != infinilm::runtime::DataType::kFloat32) {
        auto logits_f32 = infinilm::runtime::Tensor::empty(
            runtime, router_logits->shape(), infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::Cast::DefaultConfig(runtime.device().type()), router_logits, logits_f32);
        router_logits = logits_f32;
    }
    auto router_scores = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_}, infinilm::runtime::DataType::kFloat32);
    auto router_indices = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_}, infinilm::runtime::DataType::kInt32);
    // scoring_func 1 == sigmoid; the bias is added to the sigmoid score for
    // selection, matching GLM's noaux_tc router.
    infinilm::execution::submit<infini::ops::GroupedTopk>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::GroupedTopk::DefaultConfig(runtime.device().type()),
        router_logits, e_score_correction_bias_.tensor(),
        static_cast<int64_t>(num_expert_group_), static_cast<int64_t>(topk_group_),
        static_cast<int64_t>(top_k_), renormalize_, routed_scaling_factor_,
        static_cast<int64_t>(1), router_scores, router_indices);
    INFINILM_TRACE_OP(GroupedTopk, router_scores);
    if (debug::prefill_dump_active() && debug::claim_dump_slot(0)) {
        debug::dump_any(runtime, router_logits, "moe_router_logits");
        debug::dump_any(runtime, router_scores, "moe_router_scores");
        debug::dump_any(runtime, router_indices, "moe_router_indices");
    }
    return {router_scores, router_indices};
}

// ------------------------------------------------------------------ experts
GlmW4A8Experts::GlmW4A8Experts(infinilm::runtime::Runtime &runtime,
                               std::shared_ptr<infinilm::config::ModelConfig> model_config,
                               const engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmW4A8Experts construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit GlmW4A8Experts construction resources");
    }
    try {
        hidden_size_ = model_config->get<size_t>("hidden_size");
        num_experts_ = model_config->get<size_t>("n_routed_experts");
        top_k_ = model_config->get<size_t>("num_experts_per_tok");
        const size_t full_inter = model_config->get<size_t>("moe_intermediate_size");
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        communicator_ = rank_info.comm;
        if (full_inter % tp_size_ != 0 || (full_inter / tp_size_) % 2 != 0 || hidden_size_ % 2 != 0) {
            throw std::invalid_argument("GlmW4A8Experts requires moe_intermediate_size/tp and hidden_size to be even");
        }
        moe_intermediate_size_ = full_inter / tp_size_;
        const size_t half_hidden = hidden_size_ / 2;
        const size_t half_inter = moe_intermediate_size_ / 2;
        w1_ = infinilm::runtime::Tensor::empty_parameter(runtime, {num_experts_, 2 * moe_intermediate_size_, half_hidden}, infinilm::runtime::DataType::kInt8);
        s1_ = infinilm::runtime::Tensor::empty_parameter(runtime, {num_experts_, 2 * moe_intermediate_size_, 1}, infinilm::runtime::DataType::kFloat32);
        w2_ = infinilm::runtime::Tensor::empty_parameter(runtime, {num_experts_, hidden_size_, half_inter}, infinilm::runtime::DataType::kInt8);
        s2_ = infinilm::runtime::Tensor::empty_parameter(runtime, {num_experts_, hidden_size_, 1}, infinilm::runtime::DataType::kFloat32);

        const int tp_rank = rank_info.tp_rank;
        const int tp_size = rank_info.tp_size;
        for (size_t e = 0; e < num_experts_; ++e) {
            const auto p = std::to_string(e);
            auto gw = w1_->narrow({{0, e, 1}, {1, 0, moe_intermediate_size_}, {2, 0, half_hidden}})->view({moe_intermediate_size_, half_hidden});
            auto uw = w1_->narrow({{0, e, 1}, {1, moe_intermediate_size_, moe_intermediate_size_}, {2, 0, half_hidden}})->view({moe_intermediate_size_, half_hidden});
            auto dw = w2_->narrow({{0, e, 1}, {1, 0, hidden_size_}, {2, 0, half_inter}})->view({hidden_size_, half_inter});
            auto gs = s1_->narrow({{0, e, 1}, {1, 0, moe_intermediate_size_}, {2, 0, 1}})->view({1, moe_intermediate_size_});
            auto us = s1_->narrow({{0, e, 1}, {1, moe_intermediate_size_, moe_intermediate_size_}, {2, 0, 1}})->view({1, moe_intermediate_size_});
            auto ds = s2_->narrow({{0, e, 1}, {1, 0, hidden_size_}, {2, 0, 1}})->view({1, hidden_size_});
            this->bind_weight(p + ".gate_proj.weight", infinilm::weights::Weight(gw, 0, tp_rank, tp_size));
            this->bind_weight(p + ".up_proj.weight", infinilm::weights::Weight(uw, 0, tp_rank, tp_size));
            this->bind_weight(p + ".down_proj.weight", infinilm::weights::Weight(dw, 1, tp_rank, tp_size));
            this->bind_weight(p + ".gate_proj.weight_scale", infinilm::weights::Weight(gs, 1, tp_rank, tp_size));
            this->bind_weight(p + ".up_proj.weight_scale", infinilm::weights::Weight(us, 1, tp_rank, tp_size));
            this->bind_weight(p + ".down_proj.weight_scale", infinilm::weights::Weight(ds));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor GlmW4A8Experts::forward(infinilm::runtime::Runtime &runtime,
                                                  const infinilm::runtime::Tensor &hidden_states,
                                                  const infinilm::runtime::Tensor &topk_index,
                                                  const infinilm::runtime::Tensor &topk_weights,
                                                  std::optional<infinilm::runtime::Tensor> shared_output,
                                                  bool is_decode) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 2);
    if (!w1_) {
        throw std::runtime_error("GlmW4A8Experts: weights not ready");
    }
    const size_t m = hidden_states->size(0);
    const size_t total = m * top_k_;
    const int64_t fmt = is_decode ? 2 : 1;

    auto cnt = infinilm::runtime::Tensor::empty(runtime, {num_experts_}, infinilm::runtime::DataType::kInt32);
    auto sorted = infinilm::runtime::Tensor::empty(runtime, {total}, infinilm::runtime::DataType::kInt32);
    auto inv = infinilm::runtime::Tensor::empty(runtime, {total}, infinilm::runtime::DataType::kInt32);
    infinilm::execution::submit<infini::ops::MoeArgsortBincount>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeArgsortBincount::DefaultConfig(runtime.device().type()),
        topk_index, static_cast<int64_t>(num_experts_), cnt, sorted, inv);
    INFINILM_TRACE_OP(MoeArgsortBincount, cnt);
    const bool dump_moe = debug::prefill_dump_active() && debug::claim_dump_slot(1);
    if (dump_moe) {
        debug::dump_any(runtime, topk_index, "moe_topk_index");
        debug::dump_any(runtime, topk_weights, "moe_topk_weights_in");
        debug::dump_any(runtime, cnt, "moe_cnt");
        debug::dump_any(runtime, sorted, "moe_sorted");
        debug::dump_any(runtime, inv, "moe_inv");
    }

    // Prefill providers read expert counts on the host; decode reads them on
    // the device (packed activation layout).
    auto counts = is_decode ? cnt : cnt->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    if (dump_moe) {
        debug::dump_any(runtime, counts, "moe_counts_host");
        constexpr size_t kDumpExpert = 2;
        if (num_experts_ > kDumpExpert) {
            debug::dump_any(runtime, w1_->narrow({{0, kDumpExpert, 1}}), "moe_w1_e2");
            debug::dump_any(runtime, s1_->narrow({{0, kDumpExpert, 1}}), "moe_s1_e2");
            debug::dump_any(runtime, w2_->narrow({{0, kDumpExpert, 1}}), "moe_w2_e2");
            debug::dump_any(runtime, s2_->narrow({{0, kDumpExpert, 1}}), "moe_s2_e2");
        }
    }

    auto a1 = infinilm::runtime::Tensor::empty(runtime, {total, hidden_size_}, infinilm::runtime::DataType::kInt8);
    auto a1s = infinilm::runtime::Tensor::empty(runtime, {total, 1}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::MoeExpandInput>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeExpandInput::DefaultConfig(runtime.device().type()),
        hidden_states, inv, static_cast<int64_t>(top_k_), static_cast<int64_t>(128), fmt, a1, a1s);
    INFINILM_TRACE_OP(MoeExpandInput, a1);

    auto a2 = infinilm::runtime::Tensor::empty(runtime, {total, 2 * moe_intermediate_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::W4a8GroupGemm>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::W4a8GroupGemm::DefaultConfig(runtime.device().type()),
        a1, w1_, a1s, s1_, counts, std::nullopt, std::nullopt, true, is_decode, a2);
    INFINILM_TRACE_OP(W4a8GroupGemm, a2);

    auto a2q = infinilm::runtime::Tensor::empty(runtime, {total, moe_intermediate_size_}, infinilm::runtime::DataType::kInt8);
    auto a2s = infinilm::runtime::Tensor::empty(runtime, {total, 1}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::SiluAndMulQuant>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::SiluAndMulQuant::DefaultConfig(runtime.device().type()),
        a2, fmt, a2q, a2s);
    INFINILM_TRACE_OP(SiluAndMulQuant, a2q);

    auto a3 = infinilm::runtime::Tensor::empty(runtime, {total, hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::W4a8GroupGemm>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::W4a8GroupGemm::DefaultConfig(runtime.device().type()),
        a2q, w2_, a2s, s2_, counts, sorted, std::nullopt, true, is_decode, a3);
    INFINILM_TRACE_OP(W4a8GroupGemm, a3);

    auto out = infinilm::runtime::Tensor::empty(runtime, {m, hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::MoeSumWeighted>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeSumWeighted::DefaultConfig(runtime.device().type()),
        a3->view({m, top_k_, hidden_size_}), topk_weights, shared_output, 1.0, 1.0, out);
    INFINILM_TRACE_OP(MoeSumWeighted, out);
    if (dump_moe) {
        debug::dump_any(runtime, a1, "moe_a1");
        debug::dump_any(runtime, a1s, "moe_a1s");
        debug::dump_any(runtime, a2, "moe_a2");
        debug::dump_any(runtime, a3, "moe_a3");
        debug::dump_any(runtime, out, "moe_out");
        if (shared_output) {
            debug::dump_any(runtime, *shared_output, "moe_shared");
        }
    }

    if (tp_size_ > 1 && communicator_ != nullptr) {
        infinilm::engine::distributed::allreduce_(runtime, out, out, infinicclSum, communicator_);
    }
    return out;
}

// ------------------------------------------------------------------ moe
GlmMoE::GlmMoE(infinilm::runtime::Runtime &runtime,
               std::shared_ptr<infinilm::config::ModelConfig> model_config,
               size_t layer_idx,
               const engine::distributed::RankInfo &rank_info,
               backends::AttentionBackend attention_backend,
               const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmMoE construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit GlmMoE construction resources");
    }
    try {
        gate_ = this->bind_child("gate", std::make_shared<GlmTopKRouter>(runtime, model_config));
        experts_ = this->bind_child("experts", std::make_shared<GlmW4A8Experts>(runtime, model_config, rank_info));
        const size_t n_shared_experts = model_config->get_or<size_t>("n_shared_experts", 0);
        has_shared_experts_ = n_shared_experts > 0;
        if (has_shared_experts_) {
            auto shared_config_json = model_config->get_config_json();
            shared_config_json["intermediate_size"] = model_config->get<size_t>("moe_intermediate_size") * n_shared_experts;
            // Each rank contributes its TP shard of the shared expert; the MoE output
            // all-reduce below sums the shards once. Reducing inside the MLP would
            // replicate the full shared output on every rank and scale it by tp_size.
            shared_config_json["reduce_results"] = false;
            auto shared_config = std::make_shared<infinilm::config::ModelConfig>(shared_config_json);
            shared_experts_ = this->bind_child("shared_experts", std::make_shared<GlmDenseMLP>(runtime, shared_config, layer_idx, rank_info, attention_backend, ep_config));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor GlmMoE::forward(infinilm::runtime::Runtime &runtime,
                                          const infinilm::runtime::Tensor &hidden_states,
                                          bool is_decode) const {
    runtime.assertOwnerThread();
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});
    auto [routing_weights, selected_experts] = gate_->forward(runtime, hidden_states_reshaped);
    std::optional<infinilm::runtime::Tensor> shared_output;
    if (has_shared_experts_) {
        shared_output = shared_experts_->forward(runtime, hidden_states)->view({shape[0] * shape[1], shape[2]});
    }
    auto out = experts_->forward(runtime, hidden_states_reshaped, selected_experts, routing_weights, shared_output, is_decode);
    return out->view(shape);
}

} // namespace infinilm::models::glm_moe_dsa
