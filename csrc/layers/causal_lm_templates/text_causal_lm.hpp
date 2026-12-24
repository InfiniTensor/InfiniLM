#include "../../models/models_registry.hpp"
#include "execution/submit.hpp"
#include <exception>
#pragma once

#include "../../global_state/forward_context.hpp"

#include "../../models/infinilm_model.hpp"
#include "../linear/linear.hpp"
#include "runtime/device.hpp"
#include <cstdint>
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
                const bool want_parallel_lm_head = model_config->get_or<bool>("tp_parallel_lm_head", false)
                                                && rank_info.tp_size > 1 && rank_info.comm != nullptr
                                                && vocab_size % static_cast<size_t>(rank_info.tp_size) == 0
                                                && (!head_output_dtype.has_value() || *head_output_dtype == dtype);
                if (want_parallel_lm_head) {
                    tp_size_ = static_cast<size_t>(rank_info.tp_size);
                    tp_comm_ = rank_info.comm;
                    lm_head_parallel_ = this->bind_child(
                        "lm_head",
                        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                            runtime, hidden_size, vocab_size, false, dtype,
                            rank_info.tp_rank, rank_info.tp_size));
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

        auto logits = compute_logits(*forward_context.runtime, lm_head_input);
        if (std::getenv("INFINILM_DEBUG_LOGITS") != nullptr && forward_context.runtime->device().index() == 0) {
            forward_context.runtime->syncStream();
            auto cpu_logits = logits->to(*forward_context.runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
            auto first = cpu_logits->narrow({{cpu_logits->ndim() - 1, 0, 16}});
            std::cerr << "[Qwen4 logits first16] " << first << std::endl;
        }
        return {logits, hidden_states};
    }

    bool supports_kv_only_prepare() const override {
        return detail::KvOnlyPrepareCapability<Model>::value;
    }

    infinilm::runtime::Tensor logits_from_hidden(infinilm::runtime::Runtime &runtime,
                                                 const infinilm::runtime::Tensor &hidden_states) const {
        if (!lm_head_ && !lm_head_parallel_) {
            throw std::runtime_error("TextCausalLM::logits_from_hidden called on a non-last pipeline stage");
        }
        auto lm_head_input = hidden_states;
        return compute_logits(runtime, lm_head_input);
    }

    Model &model() { return *model_; }
    const Model &model() const { return *model_; }

protected:
    std::shared_ptr<Model> model_;
    infinilm::runtime::Tensor compute_logits(infinilm::runtime::Runtime &runtime,
                                             infinilm::runtime::Tensor &lm_head_input) const {
        if (!lm_head_parallel_) {
            return lm_head_->forward(runtime, lm_head_input);
        }
        auto local_logits = lm_head_parallel_->forward(runtime, lm_head_input);
        const auto &shape = local_logits->shape();
        const size_t local_vocab = shape.back();
        const size_t full_vocab = local_vocab * tp_size_;
        const size_t leading = local_logits->numel() / local_vocab;
        auto out_shape = shape;
        out_shape.back() = full_vocab;
        if (leading == 1) {
            auto full_logits = infinilm::runtime::Tensor::empty(runtime, out_shape, local_logits->dtype());
            infinilm::engine::distributed::allgather_(runtime, full_logits, local_logits, tp_comm_);
            return full_logits;
        }
        auto gathered = infinilm::runtime::Tensor::empty(
            runtime, {tp_size_, leading, local_vocab}, local_logits->dtype());
        infinilm::engine::distributed::allgather_(
            runtime, gathered, local_logits->view({leading, local_vocab}), tp_comm_);
        auto full_2d = infinilm::runtime::Tensor::empty(
            runtime, {leading, full_vocab}, local_logits->dtype());
        for (size_t r = 0; r < tp_size_; ++r) {
            auto src_r = gathered->narrow({{0, r, 1}})->view({leading, local_vocab});
            auto dst_r = full_2d->narrow({{1, r * local_vocab, local_vocab}});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                src_r, false, dst_r);
        }
        return full_2d->view(out_shape);
    }

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> lm_head_parallel_;
    size_t tp_size_ = 1;
    infinicclComm_t tp_comm_ = nullptr;

private:
    bool is_last_pp_stage() const { return pp_stage_ + 1 == pp_size_; }

    size_t pp_size_{1};
    size_t pp_stage_{0};
    infinilm::runtime::Tensor last_token_shift_;
};

} // namespace infinilm::layers::causal_lm_templates
