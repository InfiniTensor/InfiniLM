#include "qwen3_next_sparse_moe_block.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../../layers/quantization/quantization.hpp"
#include "../../weights/weights.hpp"
#include "execution/submit.hpp"
#include <base/moe_append_shared_route.h>
#include <base/topk_softmax_shared_route.h>

#include "runtime/runtime.hpp"
#include <spdlog/spdlog.h>

#include "../../engine/distributed/communication_group.hpp"

#include <exception>
#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_next {

Qwen3NextSharedExpert::Qwen3NextSharedExpert(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !model_config || rank_info.device != runtime.device()
        || rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Next construction requires matching eager Runtime/rank");
    }
    (void)attention_backend;
    (void)ep_config;
    device_ = runtime.device();
    const auto dtype = model_config->get_dtype();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t intermediate_size = model_config->get<size_t>("shared_expert_intermediate_size");
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, hidden_size, intermediate_size, "gate_proj", "up_proj", register_fn,
            quantization_method, false, dtype, rank_info);
        down_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size, hidden_size, quantization_method, false, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

infinilm::runtime::Tensor Qwen3NextSharedExpert::forward(infinilm::runtime::Runtime &runtime,
                                                         const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    return down_proj_->forward(runtime, intermediate);
}

namespace {

// The shared expert can join the routed experts only when its weights are
// plain dense, every expert is local, its intermediate size matches the
// routed experts' (the runner has one shape for all), and the unfused
// routing fallback is available.
bool can_fuse_shared_expert(const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
                            const layers::moe::EPConfig &ep_config,
                            infinilm::runtime::Device::Type device_type) {
    const auto quantization = model_config->get_quantization_method();
    return model_config->get_or<bool>("fuse_shared_expert_into_routed", true)
        && !infini::ops::MoeAppendSharedRoute::active_implementation_indices(device_type).empty()
        && ep_config.backend == layers::moe::EPBackend::Disabled
        && model_config->get<size_t>("shared_expert_intermediate_size")
               == model_config->get<size_t>("moe_intermediate_size")
        && quantization
        && quantization->get_quant_scheme() == infinilm::quantization::QuantScheme::NONE;
}

} // namespace

Qwen3NextSparseMoeBlock::Qwen3NextSparseMoeBlock(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx, const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config, bool allow_expert_fusion) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !model_config || rank_info.device != runtime.device()
        || rank_info.tp_size <= 0 || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Next construction requires matching eager Runtime/rank");
    }
    try {
        gate_ = std::make_shared<infinilm::layers::moe::TopKRouter>(runtime, model_config);
        this->bind_child("gate", gate_);
        fuse_shared_expert_ = allow_expert_fusion && can_fuse_shared_expert(model_config, ep_config, runtime.device().type());
        spdlog::info(
            "Qwen3NextSparseMoeBlock layer {}: shared expert {}",
            layer_idx,
            fuse_shared_expert_ ? "fused into the routed experts"
                                : "kept as a separate MLP");
        experts_ = std::make_shared<infinilm::layers::moe::FusedMoeExperts>(
            runtime, model_config, rank_info, ep_config, fuse_shared_expert_ ? 1 : 0);
        this->bind_child("experts", experts_);
        if (fuse_shared_expert_) {
            // The shared expert loads straight into the reserved slot with the
            // same tensor-parallel sharding the routed experts use, so no
            // expert weights are copied or duplicated.
            const size_t rank = experts_->expert_tp_rank();
            const size_t size = experts_->expert_tp_size();
            const size_t intermediate = model_config->get<size_t>("moe_intermediate_size") / size;
            const auto gate_up = experts_->reserved_gate_up(0);
            this->bind_weight("shared_expert.gate_proj.weight",
                              infinilm::weights::Weight(gate_up->narrow({{0, 0, intermediate}}), 0, rank, size));
            this->bind_weight("shared_expert.up_proj.weight",
                              infinilm::weights::Weight(gate_up->narrow({{0, intermediate, intermediate}}), 0, rank, size));
            this->bind_weight("shared_expert.down_proj.weight",
                              infinilm::weights::Weight(experts_->reserved_down(0), 1, rank, size));
            local_experts_ = experts_->routed_experts();
        }
        fused_moe_ = std::make_shared<infinilm::layers::moe::FusedMoE>(
            runtime, model_config, rank_info, ep_config, layer_idx, fuse_shared_expert_ ? 1 : 0,
            allow_expert_fusion && model_config->get_or<bool>("moe_fused_decode", true));
        this->bind_child("fused_moe", fused_moe_);
        if (!fuse_shared_expert_) {
            shared_expert_ = std::make_shared<Qwen3NextSharedExpert>(runtime, model_config, rank_info, attention_backend, ep_config);
            this->bind_child("shared_expert", shared_expert_);
        }
        shared_expert_gate_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, model_config->get<size_t>("hidden_size"), 1, false, model_config->get_dtype());
        this->bind_child("shared_expert_gate", shared_expert_gate_);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        std::rethrow_exception(failure);
    }
}

void Qwen3NextSparseMoeBlock::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    if (!fuse_shared_expert_ || !gate_ || !shared_expert_gate_) {
        return;
    }
    auto gw = gate_->weight_tensor();
    auto sw = shared_expert_gate_->weight();
    if (!gw || !sw || gw->ndim() != 2 || sw->ndim() != 2
        || gw->size(1) != sw->size(1) || gw->dtype() != sw->dtype()) {
        return;
    }
    const size_t total = gw->size(0) + sw->size(0);
    const size_t padded = (total + 15) / 16 * 16;
    auto merged = infinilm::runtime::Tensor::empty(runtime, {padded, gw->size(1)}, gw->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()), merged, 0.0, merged);
    merged->narrow({{0, 0, gw->size(0)}})->copy_from(runtime, gw);
    merged->narrow({{0, gw->size(0), sw->size(0)}})->copy_from(runtime, sw);
    runtime.syncStream();
    merged_gate_weight_ = merged;
}

infinilm::runtime::Tensor Qwen3NextSparseMoeBlock::forward(infinilm::runtime::Runtime &runtime,
                                                           const infinilm::runtime::Tensor &hidden_states) const {
    ASSERT(hidden_states->ndim() == 3);

    auto shape = hidden_states->shape();
    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});

    if (fuse_shared_expert_) {
        const size_t tokens = hidden_states_reshaped->size(0);
        infinilm::runtime::Tensor routing_weights;
        infinilm::runtime::Tensor selected_experts;
        infinilm::runtime::Tensor gate_logit;
        infinilm::runtime::Tensor router_logits;
        if (merged_gate_weight_ && tokens == 1) {
            auto both = infinilm::layers::linear::dense_projection(
                runtime, hidden_states_reshaped, merged_gate_weight_, std::nullopt, 1.0F, std::nullopt, false);
            // Slice the row as 1-D and re-view each half: a [1, 1] column slice of the
            // [1, padded] projection keeps the padded row stride, so it is not
            // contiguous, which `MoeAppendSharedRoute` requires of `shared_weight`.
            const auto row = both->view({merged_gate_weight_->size(0)});
            router_logits = row->narrow({{0, 0, local_experts_}})->view({1, local_experts_});
            gate_logit = row->narrow({{0, local_experts_, 1}})->view({1, 1});
        } else {
            router_logits = infinilm::layers::linear::dense_projection(
                runtime, hidden_states_reshaped, gate_->weight_tensor(), std::nullopt, 1.0F);
            gate_logit = shared_expert_gate_->forward(runtime, hidden_states_reshaped);
        }
        // `MoeAppendSharedRoute` requires a contiguous shared weight; the
        // merged-gate fast path re-views its slice as 1-D for exactly this.
        const bool shared_route_fused = !infini::ops::TopkSoftmaxSharedRoute::active_implementation_indices(runtime.device().type()).empty()
                                     && gate_->can_route_shared()
                                     && gate_logit->is_contiguous();
        if (shared_route_fused) {
            // The topk softmax also appends the always-selected shared expert,
            // so there is no separate routing-table launch.
            infinilm::runtime::Tensor token_expert_indices;
            std::tie(routing_weights, selected_experts, token_expert_indices) = gate_->route_logits_shared(
                runtime, router_logits, gate_logit,
                static_cast<int64_t>(local_experts_));
            infinilm::layers::moe::TopKOutput topk_output{
                routing_weights, selected_experts, token_expert_indices};
            return fused_moe_->forward(runtime, hidden_states_reshaped, topk_output, experts_->moe_weights())
                ->view(shape);
        }
        std::tie(routing_weights, selected_experts) = gate_->route_logits(runtime, router_logits);
        const size_t topk = routing_weights->size(1);
        auto fused_weights = infinilm::runtime::Tensor::empty(
            runtime, {tokens, topk + 1}, infinilm::runtime::DataType::kFloat32);
        auto fused_ids = infinilm::runtime::Tensor::empty(
            runtime, {tokens, topk + 1}, selected_experts->dtype());
        // Negative `shared_expert` tells `MoeAppendSharedRoute` to apply sigmoid inline.
        infinilm::execution::submit<infini::ops::MoeAppendSharedRoute>(
            runtime, infini::ops::MoeAppendSharedRoute::DefaultConfig(runtime.device().type()), routing_weights,
            selected_experts, gate_logit, -(static_cast<int64_t>(local_experts_) + 1), fused_weights,
            fused_ids);
        infinilm::layers::moe::TopKOutput topk_output{
            fused_weights, fused_ids, infinilm::runtime::Tensor()};
        return fused_moe_->forward(runtime, hidden_states_reshaped, topk_output, experts_->moe_weights())
            ->view(shape);
    }
    auto [routing_weights, selected_experts] = gate_->forward(runtime, hidden_states_reshaped);
    infinilm::layers::moe::TopKOutput topk_output{
        routing_weights,
        selected_experts,
        infinilm::runtime::Tensor(),
    };
    auto routed_states = fused_moe_->forward(
        runtime, hidden_states_reshaped,
        topk_output,
        experts_->moe_weights());

    auto shared_states = shared_expert_->forward(runtime, hidden_states);
    auto hidden_states_for_gate = hidden_states;
    const auto ops_input = shared_expert_gate_->forward(runtime, hidden_states_for_gate);
    auto shared_gate = infinilm::runtime::Tensor::empty(runtime, ops_input->shape(), ops_input->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()), ops_input, shared_gate);
    INFINILM_TRACE_OP(Sigmoid, shared_gate);
    shared_gate = shared_gate->as_strided(shared_states->shape(), {shared_gate->stride(0), shared_gate->stride(1), 0});
    {
        auto ops_output = infinilm::runtime::Tensor::empty(runtime, shared_states->shape(), shared_states->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), shared_states, shared_gate, ops_output);
        INFINILM_TRACE_OP(Mul, ops_output);
        shared_states = std::move(ops_output);
    }

    auto routed_states_3d = routed_states->as_strided(
        {shape[0], shape[1], shape[2]},
        {static_cast<infinilm::runtime::Stride>(shape[1] * shape[2]), static_cast<infinilm::runtime::Stride>(shape[2]), 1});
    auto ops_output = infinilm::runtime::Tensor::empty(runtime, routed_states_3d->shape(), routed_states_3d->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), routed_states_3d, shared_states, ops_output);
    INFINILM_TRACE_OP(Add, ops_output);
    return ops_output;
}

} // namespace infinilm::models::qwen3_next
