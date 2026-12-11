#include "gemma4_unified_text.hpp"

#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../models/models_registry.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_unified_decoder_layer.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

} // namespace

Gemma4TextModel::Gemma4TextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        const auto &dtype{model_config->get_dtype()};
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t vocab_size = model_config->get<size_t>("vocab_size");
        num_hidden_layers_ = model_config->get<size_t>("num_hidden_layers");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
        pp_size_ = rank.pp_size;

        // 目标模型形态校验（tiny/12B 实测一致；其它变体显式失败而不是静默错配）。
        if (model_config->get_or<size_t>("num_kv_shared_layers", 0) != 0) {
            throw std::invalid_argument(
                "gemma4_unified kv-shared layers (num_kv_shared_layers > 0) are not supported");
        }
        if (model_config->get_or<bool>("use_double_wide_mlp", false)) {
            throw std::invalid_argument("gemma4_unified use_double_wide_mlp=true is not supported");
        }
        const std::string hidden_activation = model_config->get_or<std::string>("hidden_activation", "gelu_pytorch_tanh");
        if (hidden_activation != "gelu_pytorch_tanh") {
            throw std::invalid_argument(
                "gemma4_unified hidden_activation must be gelu_pytorch_tanh, got " + hidden_activation);
        }
        const std::string bidirectional = model_config->get_or<std::string>("use_bidirectional_attention", "vision");
        if (bidirectional != "vision") {
            throw std::invalid_argument(
                "gemma4_unified use_bidirectional_attention must be \"vision\", got " + bidirectional);
        }

        // HF：EmbeddedScaledWordEmbedding，embed_scale = sqrt(hidden)（按权重 dtype 取整后相乘）。
        embed_scale_ = std::sqrt(static_cast<double>(hidden_size_));

        // 双制式 RoPE 参数（HF v5.10.0 序列化：rope_parameters.{sliding_attention, full_attention}）。
        const auto &json = model_config->get_config_json();
        nlohmann::json sliding_entry;
        nlohmann::json full_entry;
        if (json.contains("rope_parameters") && json["rope_parameters"].is_object()) {
            const auto &rp = json["rope_parameters"];
            if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
                sliding_entry = rp["sliding_attention"];
            }
            if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
                full_entry = rp["full_attention"];
            }
        }
        double theta_sliding = 10000.0;
        if (sliding_entry.contains("rope_theta") && !sliding_entry["rope_theta"].is_null()) {
            theta_sliding = sliding_entry["rope_theta"].get<double>();
        }
        double theta_full = 1000000.0;
        double partial_rotary_factor = 0.25;
        if (full_entry.contains("rope_theta") && !full_entry["rope_theta"].is_null()) {
            theta_full = full_entry["rope_theta"].get<double>();
        }
        if (full_entry.contains("partial_rotary_factor") && !full_entry["partial_rotary_factor"].is_null()) {
            partial_rotary_factor = full_entry["partial_rotary_factor"].get<double>();
        }
        // 层型与 rope_type 必须匹配（unknown type 显式失败，避免静默错配）。
        if (sliding_entry.contains("rope_type") && !sliding_entry["rope_type"].is_null()
            && sliding_entry["rope_type"].get<std::string>() != "default") {
            throw std::invalid_argument(
                "gemma4_unified sliding_attention requires rope_type=default, got "
                + sliding_entry["rope_type"].get<std::string>());
        }
        if (full_entry.contains("rope_type") && !full_entry["rope_type"].is_null()
            && full_entry["rope_type"].get<std::string>() != "proportional") {
            throw std::invalid_argument(
                "gemma4_unified full_attention requires rope_type=proportional, got "
                + full_entry["rope_type"].get<std::string>());
        }

        const size_t head_dim = model_config->get<size_t>("head_dim");
        const size_t global_head_dim = model_config->get_or<size_t>("global_head_dim", head_dim);
        const size_t max_pos = model_config->get<size_t>("max_position_embeddings");
        if (!(theta_sliding > 0.0) || !(theta_full > 0.0)
            || !(partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0)) {
            throw std::invalid_argument("gemma4_unified rope parameters are invalid");
        }

        // 滑窗层：标准 RoPE（θ=1e4，全维；GPT_NEOX 配对与框架其它模型一致）。
        sliding_rope_ = std::make_shared<infinilm::layers::RoPE>(
            runtime, head_dim, head_dim, max_pos, theta_sliding,
            infinilm::layers::RoPE::Algo::GPT_NEOX, dtype, runtime.device());
        // 全局层：proportional RoPE（θ=1e6，partial=0.25，表驱动）。
        const size_t rope_angles = static_cast<size_t>(partial_rotary_factor * static_cast<double>(global_head_dim)) / 2;
        global_rope_ = std::make_shared<ProportionalRoPE>(
            runtime, global_head_dim, max_pos, theta_full, rope_angles, dtype);

        // PP 模型分片：层区间按比例切分（与框架 TextModel 一致）。
        const auto [local_layer_begin, local_layer_end] = parallel::Topology(static_cast<size_t>(rank.tp_size), rank.pp_size, rank.pp_stage)
                                                              .layer_range(num_hidden_layers_);

        if (rank.pp_stage == 0) {
            embed_tokens_ = this->bind_child(
                "embed_tokens",
                std::make_shared<infinilm::layers::Embedding>(
                    runtime, vocab_size, hidden_size_, std::nullopt, dtype));
        }

        layers_.reserve(local_layer_end - local_layer_begin);
        for (size_t i = local_layer_begin; i < local_layer_end; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4DecoderLayer>(
                    runtime, model_config, i, rank, attention_backend, ep_config,
                    sliding_rope_, global_rope_)));
        }

        if (rank.pp_stage + 1 == rank.pp_size) {
            norm_ = this->bind_child(
                "norm",
                std::make_shared<infinilm::layers::RMSNorm>(
                    runtime, hidden_size_, rms_norm_eps, dtype));
        }

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4TextModel::embed_scaled(
    const infinilm::runtime::Tensor &input_ids,
    infinilm::runtime::Runtime &runtime) const {
    if (!embed_tokens_) {
        throw std::runtime_error(
            "gemma4_unified text embedding requires embed_tokens (PP stage 0 / PP=1)");
    }
    auto embeds = embed_tokens_->forward(runtime, input_ids);
    // ×√hidden：常量缩放张量按形状缓存（P1-C）。decode 形状固定 → 只 Fill 一次；
    // Fill(double) 按 dtype 取整，与 HF embed_scale.to(dtype) 一致；复用常量张量与
    // 逐次 Fill 位级一致。
    if (!embed_scale_tensor_ || embed_scale_tensor_->shape() != embeds->shape()
        || embed_scale_tensor_->dtype() != embeds->dtype()) {
        embed_scale_tensor_ = infinilm::runtime::Tensor::empty(runtime, embeds->shape(), embeds->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            embed_scale_tensor_, embed_scale_, embed_scale_tensor_);
    }
    auto hidden = infinilm::runtime::Tensor::empty(runtime, embeds->shape(), embeds->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        embeds, embed_scale_tensor_, hidden);
    INFINILM_TRACE_OP(Mul, hidden);
    return hidden;
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto input_ids = input.input_ids.value();
    auto embeds = embed_scaled(input_ids, runtime);
    return forward_embeds(embeds, input.position_ids.value(), forward_context);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &position_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (pp_size_ > 1) {
        throw std::runtime_error(
            "gemma4_unified text forward currently supports PP=1 only "
            "(pipeline hardening is tracked in the design doc DR-9)");
    }

    // 注意：inputs_embeds 必须已含 ×√hidden（embed_scaled 或 HF masked_scatter 之后的语义）。
    // B2.8（预注册 2026-12-11）：层间链式——每层尾部 4 合 1（post_ff_ln → 加 →
    // ×layer_scalar → 下一层 input_ln），下一层直接消费归一化输入；最后一层吸收 final
    // norm。发射账：每层 `input_ln + RmsNormAddScale` 2 次 → 尾 4 合 1 的 1 次。
    auto hidden = inputs_embeds;
    if (layers_.empty()) {
        return norm_->forward(runtime, hidden);
    }
    const auto first_next_weight = layers_.size() > 1 ? layers_[1]->input_norm_weight() : norm_->weight();
    auto chained = layers_.front()->forward_first(
        position_ids, hidden, first_next_weight, forward_context);
    hidden = chained.first;
    auto normed = chained.second;
    for (size_t i = 1; i < layers_.size(); ++i) {
        const auto next_weight = (i + 1 < layers_.size())
                                   ? layers_[i + 1]->input_norm_weight()
                                   : norm_->weight();
        auto step = layers_[i]->forward_chained(
            position_ids, normed, hidden, next_weight, forward_context);
        hidden = step.first;
        normed = step.second;
    }
    return normed;
}

} // namespace infinilm::models::gemma4_unified
