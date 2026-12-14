#include "models/qwen3_moe/qwen3_moe_sparse_moe_block.hpp"

#include "execution/submit.hpp"
#include "layers/linear/dense.hpp"
#include "layers/moe/ep/ep_config.hpp"
#include "models/models_registry.hpp"
#include "runtime/runtime.hpp"
#include <base/topk_softmax.h>
#include <exception>
#include <stdexcept>

// V2 links these definitions instead of the eager-only legacy router and block.
// The expert packing, dispatch, collective and weight names remain shared.
namespace infinilm::models::qwen3_moe {

Qwen3MoeTopKRouter::Qwen3MoeTopKRouter(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                       const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        runtime_borrowed_ = &runtime; // caller/worker retains the actual owner.
        const auto &dtype{model_config->get_dtype()};

        size_t hidden_size = model_config->get<size_t>("hidden_size");
        size_t num_experts = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        norm_topk_prob_ = model_config->get<bool>("norm_topk_prob");

        ASSERT((num_experts > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts));

        weight_ = infinilm::weights::Weight(runtime, {num_experts, hidden_size}, dtype);
        this->bind_weight("weight", weight_);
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

void Qwen3MoeTopKRouter::validate_runtime(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    if (&runtime != runtime_borrowed_) {
        throw std::invalid_argument("V2 MoE router Runtime differs from construction owner");
    }
    if (!hidden_states || hidden_states->device() != runtime.device() || weight_->device() != runtime.device()) {
        throw std::invalid_argument("V2 MoE router input/weight device mismatch");
    }
}

std::tuple<runtime::Tensor, runtime::Tensor> Qwen3MoeTopKRouter::forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states) const {
    validate_runtime(runtime, hidden_states);
    ASSERT(hidden_states->ndim() == 2);
    const auto rows = hidden_states->size(0);
    auto logits = runtime::Tensor::empty(runtime, {rows, weight_->size(0)}, hidden_states->dtype());
    layers::linear::dense_projection(runtime, hidden_states, weight_.tensor(), std::nullopt, 1.0f, std::nullopt, false, logits);
    auto scores = runtime::Tensor::empty(runtime, {rows, num_experts_per_tok_}, runtime::DataType::kFloat32);
    auto indices = runtime::Tensor::empty(runtime, scores->shape(), runtime::DataType::kInt32);
    auto scratch = runtime::Tensor::empty(runtime, scores->shape(), runtime::DataType::kInt32);
    infini::ops::TopkSoftmaxConfig config{0.0f, 0.0f};
    config.set_implementation_index(infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    execution::submit<infini::ops::TopkSoftmax>(runtime, config, logits, std::optional<runtime::Tensor>{},
                                                std::optional<runtime::Tensor>{}, norm_topk_prob_, scores, indices, scratch);
    INFINILM_TRACE_OP(MoeTopkSoftmax, scores);
    return {scores, indices};
}

Qwen3MoeSparseMoeBlock::Qwen3MoeSparseMoeBlock(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<config::ModelConfig> model_config, size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                                               const layers::moe::EPConfig &ep_config) {
    (void)attention_backend;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        gate_ = this->bind_child("gate", std::make_shared<Qwen3MoeTopKRouter>(runtime, model_config, rank_info, ep_config));
        experts_ = this->bind_child("experts", std::make_shared<Qwen3MoeExperts>(runtime, model_config, rank_info, ep_config));
        fused_moe_ = this->bind_child("fused_moe", std::make_shared<layers::moe::FusedMoE>(runtime, model_config, rank_info, ep_config, layer_idx));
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

runtime::Tensor Qwen3MoeSparseMoeBlock::forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states) const {
    gate_->validate_runtime(runtime, hidden_states);
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    auto flattened = hidden_states->view({shape[0] * shape[1], shape[2]});
    auto [scores, ids] = gate_->forward(runtime, flattened);
    const layers::moe::TopKOutput topk{scores, ids, runtime::Tensor{}};
    // Each layer owns its runner. The next norm consumes its output on the same
    // rank stream before that runner can reuse it; the tensor never leaves V2.
    auto output = fused_moe_->forward(runtime, flattened, topk, experts_->moe_weights(runtime));
    return output->view(shape);
}

} // namespace infinilm::models::qwen3_moe
