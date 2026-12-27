#include "qwen3_moe_for_causal_lm.hpp"
#include "../models_registry.hpp"
#include "engine/distributed/communication_group.hpp"
#include "execution/graph/graph.hpp"
#include <base/gemm.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeForCausalLM::Qwen3MoeForCausalLM(
    runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
    const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
    const layers::moe::EPConfig &ep_config)
    : TextCausalLM(runtime, config, rank, backend, ep_config) {
    if (runtime.device().type() != runtime::Device::Type::kIluvatar || rank.pp_size != 1
        || rank.tp_size <= 1 || !rank.comm || !config->get_or<bool>("tp_vocab_projection", false)
        || lm_head_->dtype() != runtime::DataType::kBFloat16
        || lm_head_->output_dtype() != runtime::DataType::kBFloat16
        || lm_head_->out_features() % (2 * size_t(rank.tp_size)) != 0) {
        return;
    }
    head_comm_ = rank.comm;
    rows_ = lm_head_->out_features() / rank.tp_size;
    first_row_ = rows_ * rank.tp_rank;
    // Copy is capture-safe on Iluvatar. Fill is not. Initialize only once.
    zeros_ = runtime::Tensor::empty(runtime, {lm_head_->out_features()}, lm_head_->dtype());
    runtime.setDeviceMemory(zeros_->data(), 0, zeros_->nbytes());
}

InfinilmModel::Output Qwen3MoeForCausalLM::forward(
    const Input &input, global_state::ForwardContext &context) const {
    if (!head_comm_ || context.pre_transpose || input.sample_all_positions
        || !input.input_ids || !*input.input_ids || (*input.input_ids)->numel() != 1) {
        return TextCausalLM::forward(input, context);
    }
    const auto weight = lm_head_->weight();
    const size_t k = lm_head_->in_features(), vocab = lm_head_->out_features();
    if (!weight || !weight->is_contiguous() || weight->shape() != runtime::Shape{vocab, k}
        || weight->dtype() != lm_head_->dtype()) {
        return TextCausalLM::forward(input, context);
    }

    auto &runtime = context.require_runtime();
    auto hidden = model_->forward(input, context);
    if (hidden->dtype() != weight->dtype() || hidden->shape() != runtime::Shape{1, 1, k}) {
        throw std::invalid_argument("TP vocabulary projection requires a single BF16 hidden row");
    }
    auto logits = runtime::Tensor::empty(runtime, {vocab}, weight->dtype());
    logits->copy_from(runtime, zeros_);
    auto local = logits->narrow({{0, first_row_, rows_}})->view({1, rows_});
    // Explicit transpose keeps the large-vocabulary BLAS path. A permuted
    // slice may instead select a GEMV with a different reduction order.
    execution::submit<infini::ops::Gemm>(
        runtime, execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(runtime.device().type()), hidden->contiguous(runtime)->view({1, k}),
        weight->narrow({{0, first_row_, rows_}}), std::optional<runtime::Tensor>{},
        std::optional<float>{lm_head_->alpha()}, std::optional<float>{0.0F},
        std::optional<int>{}, std::optional<int>{1}, local);
    INFINILM_TRACE_OP(Gemm, local);

    // Each aligned pair has exactly one writer. Integer sum transports the
    // two BF16 bit patterns intact, including signed zeros and subnormals.
    auto owner = std::make_shared<execution::graph::GraphTensor>(runtime, logits);
    auto words = runtime::Tensor::from_blob(logits->data(), {vocab / 2},
                                            runtime::DataType::kInt32, runtime.device(), owner);
    engine::distributed::allreduce_(runtime, words, words, infinicclSum, head_comm_);
    return {logits->view({1, 1, vocab}), hidden};
}

namespace {
void validate_w8a8_layout(const nlohmann::json &quant) {
    const auto &groups = quant.at("config_groups");
    const auto matches = [&](const char *name, const char *layout, const char *target) {
        return groups.contains(name) && groups.at(name).contains("iluvatar")
            && groups.at(name).at("iluvatar").value("gemm_format", "") == layout
            && groups.at(name).value("targets", nlohmann::json{}) == nlohmann::json::array({target});
    };
    if (quant.value("format", "") != "iluvatar-mixed" || groups.size() != 2
        || !matches("routed_experts", "NN", R"(re:.*\.experts)")
        || !matches("dense_linears", "TN", R"(re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$)")) {
        throw std::invalid_argument("Qwen3MoE W8A8 requires NN routed experts and TN attention projections");
    }
}
} // namespace

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_moe_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("qwen3_moe" != model_type) {
        throw std::runtime_error("create_qwen3_moe_model_config: model_type is not qwen3_moe");
    }
    const auto &json = model_config->get_config_json();
    const auto scheme = model_config->get_quant_scheme();
    if (scheme == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
        validate_w8a8_layout(json.at("quantization_config"));
    } else if (scheme != quantization::QuantScheme::NONE) {
        throw std::invalid_argument("Qwen3MoE requires dense or W8A8 weights");
    }
    if ((json.contains("decoder_sparse_step") && model_config->get<int64_t>("decoder_sparse_step") != 1)
        || (json.contains("mlp_only_layers") && (!json.at("mlp_only_layers").is_array() || !json.at("mlp_only_layers").empty()))) {
        throw std::invalid_argument("Qwen3MoE requires decoder_sparse_step=1 and empty mlp_only_layers");
    }
    for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers", "head_dim", "num_attention_heads", "num_key_value_heads", "num_experts", "num_experts_per_tok", "moe_intermediate_size"}) {
        if (model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument("Qwen3MoE Factory requires positive dimensions");
        }
    }
    const size_t experts = model_config->get<size_t>("num_experts");
    const size_t topk = model_config->get<size_t>("num_experts_per_tok");
    const size_t hidden = model_config->get<size_t>("hidden_size");
    const size_t mid = model_config->get<size_t>("moe_intermediate_size");
    const size_t heads = model_config->get<size_t>("num_attention_heads");
    const size_t kv_heads = model_config->get<size_t>("num_key_value_heads");
    const size_t head_dim = model_config->get<size_t>("head_dim");
    const size_t index_limit = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (topk > experts || heads % kv_heads != 0
        || hidden > index_limit || mid > index_limit / 2
        || heads > index_limit / head_dim
        || hidden > std::numeric_limits<size_t>::max() / experts / 2 / mid / sizeof(uint16_t)) {
        throw std::invalid_argument("Qwen3MoE Factory configuration geometry is invalid");
    }
    if (json.contains("moe_align_block_size")) {
        const auto block = model_config->get<int64_t>("moe_align_block_size");
        if (block <= 0 || block > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("Qwen3MoE requires positive int32 moe_align_block_size");
        }
    }
    (void)model_config->get<bool>("norm_topk_prob");
    const double epsilon = model_config->get<double>("rms_norm_eps");
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        throw std::invalid_argument("Qwen3MoE Factory requires finite positive rms_norm_eps");
    }
    return model_config;
}

} // namespace infinilm::models::qwen3_moe

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    qwen3_moe,
    infinilm::models::qwen3_moe::Qwen3MoeForCausalLM,
    infinilm::models::qwen3_moe::create_qwen3_moe_model_config);
} // namespace
