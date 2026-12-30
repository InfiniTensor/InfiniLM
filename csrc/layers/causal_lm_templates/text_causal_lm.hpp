#include "../../models/models_registry.hpp"
#include "execution/submit.hpp"
#include <exception>
#pragma once

#include "../../global_state/forward_context.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../models/infinilm_model.hpp"
#include "../linear/dense.hpp"
#include "../linear/linear.hpp"
#include "runtime/device.hpp"
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace infinilm::layers::causal_lm_templates::detail {

inline std::optional<infinilm::runtime::DataType> prepare_lm_head_output_dtype(
    const config::ModelConfig &model_config, const infinilm::runtime::Device &device,
    infinilm::runtime::DataType weight_dtype) {
    const auto &json = model_config.get_config_json();
    std::optional<infinilm::runtime::DataType> requested_output_dtype;
    if (json.contains("lm_head_output_dtype")) {
        const auto &value = json.at("lm_head_output_dtype");
        if (!value.is_string() || value.get<std::string>() != "float32") {
            throw std::invalid_argument(
                "lm_head_output_dtype must be the string 'float32' when present");
        }
        requested_output_dtype = infinilm::runtime::DataType::kFloat32;
    }
    return linear::prepare_lm_head_output_dtype(device, weight_dtype, requested_output_dtype);
}

// Keep vocabulary rows contiguous so a local slice can be projected
// without copying, while a single request can use the complete head.
class RowMajorHead final : public linear::ReplicatedLinear {
public:
    using infinilm::nn::Linear::Linear;
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool) override {
        infinilm::nn::Linear::process_weights_after_loading(runtime, false);
    }
};

template <typename Model, typename = void>
struct KvOnlyPrepareCapability : std::false_type {};

template <typename Model>
struct KvOnlyPrepareCapability<Model, std::void_t<decltype(Model::kv_only_prepare)>>
    : std::bool_constant<Model::kv_only_prepare> {};
} // namespace infinilm::layers::causal_lm_templates::detail

namespace infinilm::layers::causal_lm_templates {

/**
 * @brief Text Causal Language Modeling class
 *
 * A generic template class for Causal Language Modeling.
 *
 * @tparam Model The base model type (e.g., Qwen3Model, Qwen3MoeModel)
 *
 * Usage example:
 * @code
 * using Qwen3CausalLM = TextCausalLM<Qwen3Model>;
 * @endcode
 */
template <typename Model>
class TextCausalLM : public InfinilmModel {
public:
    TextCausalLM(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                 const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
        models::validate_runtime_construction(model_config, runtime, rank_info);
        const auto head_output_dtype = detail::prepare_lm_head_output_dtype(
            *model_config, runtime.device(), model_config->get_dtype());
        int32_t shift_value = -1;
        infinilm::runtime::Tensor shift_host; // Live until BODY catch drain or successful fence.
        try {

            model_config_ = model_config;

            size_t hidden_size = model_config->get<size_t>("hidden_size");
            size_t vocab_size = model_config->get<size_t>("vocab_size");
            const auto &dtype{model_config->get_dtype()};
            pp_size_ = static_cast<size_t>(rank_info.pp_size);
            pp_stage_ = static_cast<size_t>(rank_info.pp_stage);

            model_ = this->bind_child("model", std::make_shared<Model>(runtime, model_config, rank_info, attention_backend, ep_config));
            if (is_last_pp_stage()) {
                const auto *tp_head = std::getenv("INFINILM_MARS_TP_HEAD");
                if (runtime.device().type() == infinilm::runtime::Device::Type::kMars
                    && tp_head && std::string(tp_head) == "1"
                    && (model_config->get_config_json().value("model_type", std::string{}) == "qwen3_moe"
                        || model_config->get_config_json().value("model_type", std::string{}) == "fm9g7b")
                    && dtype == infinilm::runtime::DataType::kBFloat16 && !head_output_dtype
                    && rank_info.tp_size == 8 && rank_info.comm && vocab_size % 8 == 0
                    && !model_config->get_config_json().value("tie_word_embeddings", false)) {
                    vocab_comm_ = rank_info.comm;
                    vocab_parts_ = rank_info.tp_size;
                    if (model_config->get_config_json().value("model_type", std::string{}) == "fm9g7b") {
                        local_vocab_offset_ = rank_info.tp_rank * (vocab_size / vocab_parts_);
                        lm_head_ = this->bind_child("lm_head", std::make_shared<detail::RowMajorHead>(
                                                                   runtime, hidden_size, vocab_size, false, dtype, head_output_dtype));
                    } else {
                        lm_head_ = this->bind_child("lm_head", std::make_shared<linear::ColumnParallelLinear>(
                                                                   runtime, hidden_size, vocab_size, false, dtype, rank_info.tp_rank, rank_info.tp_size));
                    }
                } else {
                    lm_head_ = this->bind_child("lm_head", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden_size, vocab_size, false, dtype, head_output_dtype));
                }
                shift_host = infinilm::runtime::Tensor::from_blob(&shift_value, {1}, infinilm::runtime::DataType::kInt32,
                                                                  infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
                last_token_shift_ = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
                last_token_shift_->copy_from(runtime, shift_host);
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

    /**
     * @brief Forward pass: compute language modeling logits
     */
    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override {
        if (forward_context.runtime == nullptr) {
            throw std::invalid_argument("language model forward requires an explicit Runtime");
        }
        auto hidden_states = model_->forward(input, forward_context);
        if (!is_last_pp_stage()) {
            return {infinilm::runtime::Tensor(), hidden_states};
        }

        auto lm_head_input = hidden_states;
        if (!input.sample_all_positions && input.input_offsets.has_value()) {
            const size_t num_requests = input.input_offsets.value()->numel() - 1;
            const bool is_packed_prefill = hidden_states->ndim() == 3
                                        && hidden_states->size(0) == 1
                                        && hidden_states->size(1) > num_requests;
            if (is_packed_prefill) {
                auto end_offsets = input.input_offsets.value()->narrow(
                    {{0, 1, num_requests}});
                auto last_token_positions = infinilm::runtime::Tensor::empty((*forward_context.runtime), end_offsets->shape(), end_offsets->dtype());
                infinilm::execution::submit<infini::ops::Add>(
                    (*forward_context.runtime), infini::ops::Add::DefaultConfig((*forward_context.runtime).device().type()), end_offsets, last_token_shift_, last_token_positions);
                INFINILM_TRACE_OP(Add, last_token_positions);
                auto packed_hidden = hidden_states->view(
                    {hidden_states->size(1), hidden_states->size(2)});
                auto gathered_hidden = infinilm::runtime::Tensor::empty(
                    *forward_context.runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
                infinilm::execution::submit<infini::ops::Embedding>(
                    *forward_context.runtime,
                    infini::ops::Embedding::DefaultConfig(forward_context.runtime->device().type()),
                    last_token_positions, packed_hidden, gathered_hidden);
                INFINILM_TRACE_OP(Embedding, gathered_hidden);
                lm_head_input = gathered_hidden->view({1, num_requests, hidden_states->size(2)});
            }
        }

        auto logits = project_logits(*forward_context.runtime, lm_head_input);
        return {logits, hidden_states};
    }

    bool supports_kv_only_prepare() const override {
        return detail::KvOnlyPrepareCapability<Model>::value;
    }

    infinilm::runtime::Tensor logits_from_hidden(infinilm::runtime::Runtime &runtime,
                                                 const infinilm::runtime::Tensor &hidden_states) const {
        if (!lm_head_) {
            throw std::runtime_error("TextCausalLM::logits_from_hidden called on a non-last pipeline stage");
        }
        auto lm_head_input = hidden_states;
        return project_logits(runtime, lm_head_input);
    }

    Model &model() { return *model_; }

protected:
    std::shared_ptr<Model> model_;
    std::shared_ptr<infinilm::nn::BaseLinear> lm_head_;

private:
    infinicclComm_t vocab_comm_{nullptr};
    size_t vocab_parts_{1};
    std::optional<size_t> local_vocab_offset_;

    infinilm::runtime::Tensor project_logits(infinilm::runtime::Runtime &runtime,
                                             infinilm::runtime::Tensor &input) const {
        if (vocab_parts_ == 1 || (local_vocab_offset_ && input->numel() == lm_head_->in_features())) {
            return lm_head_->forward(runtime, input);
        }
        auto local = local_vocab_offset_
                       ? linear::dense_projection(runtime, input->contiguous(runtime),
                                                  lm_head_->weight()->narrow({{0, *local_vocab_offset_, lm_head_->out_features() / vocab_parts_}}),
                                                  std::nullopt, lm_head_->alpha())
                       : lm_head_->forward(runtime, input);
        // AllGather produces rank-major shards. Restore row-major full vocabulary
        // logits before any sampler or logits consumer sees the result.
        auto shape = local->shape();
        const size_t width = shape.back();
        const size_t rows = local->numel() / width;
        auto gathered = infinilm::runtime::Tensor::empty(runtime, {vocab_parts_, rows, width}, local->dtype());
        infinilm::engine::distributed::allgather_(runtime, gathered, local, vocab_comm_);
        shape.back() *= vocab_parts_;
        return gathered->permute({1, 0, 2})->contiguous(runtime)->view(shape);
    }

    bool is_last_pp_stage() const { return pp_stage_ + 1 == pp_size_; }

    size_t pp_size_{1};
    size_t pp_stage_{0};
    infinilm::runtime::Tensor last_token_shift_;
};

} // namespace infinilm::layers::causal_lm_templates
