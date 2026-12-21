// GateUpSwiglu is in the internal section of the generated Ops header.
#ifndef INFINI_INTERNAL_V4
#define INFINI_INTERNAL_V4 1
#endif
#include "mlp.hpp"
#include "../../global_state/global_state.hpp"
#include "../../weights/weights.hpp"
#include "../moe/ep/ep_config.hpp"
#include "fused_activation.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <cstdlib>
#include <exception>
#include <limits>
#include <string_view>

namespace infinilm::layers::mlp {

MLP::MLP(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
         size_t layer_idx, const engine::distributed::RankInfo &rank_info,
         backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    (void)layer_idx;
    (void)attention_backend;
    (void)ep_config; // MLP does not consume EP resources.
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("MLP construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit MLP construction resources");
    }
    if (model_config->get<int64_t>("hidden_size") <= 0 || model_config->get<int64_t>("intermediate_size") <= 0) {
        throw std::invalid_argument("Explicit MLP requires positive dimensions");
    }
    hidden_size_ = model_config->get<size_t>("hidden_size");
    intermediate_size_ = model_config->get<size_t>("intermediate_size");
    const auto dtype = model_config->get_dtype();
    const size_t bytes = infinilm::runtime::dsize(dtype), limit = std::numeric_limits<size_t>::max();
    if (intermediate_size_ % static_cast<size_t>(rank_info.tp_size) != 0 || intermediate_size_ > limit / 2
        || hidden_size_ > limit / (2 * intermediate_size_)
        || 2 * intermediate_size_ * hidden_size_ > limit / bytes) {
        throw std::length_error("Explicit MLP projection size or TP geometry is invalid");
    }
    use_bias_ = model_config->get_or<bool>("mlp_bias", false);
    auto quantization_method = model_config->get_quantization_method();
    try {
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); };
        // Failed GateUp construction drains its own still-live BaseLinear parameters before returning an error.
        gate_up_proj_ = std::make_shared<layers::linear::GateUpParallelLinear>(
            runtime, hidden_size_, intermediate_size_, "gate_proj", "up_proj", register_fn,
            quantization_method, use_bias_, dtype, rank_info);
        down_proj_ = std::make_shared<layers::linear::RowParallelLinear>(
            runtime, intermediate_size_, hidden_size_, quantization_method,
            use_bias_, dtype, rank_info.tp_rank, rank_info.tp_size, rank_info.comm);
        // Keep the member owner alive if map insertion throws.
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void MLP::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    runtime.assertOwnerThread();
    packed_gate_up_ = {};
#if defined(INFINI_OPS_PACKED_GATE_UP)
    using Layout = infini::ops::internal::PackedGateUp;
    using Op = infini::ops::internal::GateUpSwiglu;
    const auto *opt = std::getenv("INFINILM_MOORE_PACKED_GATE_UP");
    if (!opt || std::string_view(opt) != "1" || pre_transpose || use_bias_ || hidden_size_ != Layout::kReduction
        || gate_up_proj_->get_quantization()->get_quant_scheme() != quantization::QuantScheme::NONE
        || gate_up_proj_->alpha() != 1.0f || gate_up_proj_->output_dtype() != runtime::DataType::kBFloat16) {
        return;
    }
    const auto slots = Op::active_implementation_indices(runtime.device().type());
    if (std::find(slots.begin(), slots.end(), 1) == slots.end()) {
        return;
    }
    const auto weight = gate_up_proj_->weight();
    if (!weight || weight->dtype() != runtime::DataType::kBFloat16 || !weight->is_contiguous()
        || weight->ndim() != 2 || weight->size(1) != hidden_size_ || !weight->size(0)
        || weight->size(0) > 65536 || weight->size(0) % 32 || reinterpret_cast<uintptr_t>(weight->data()) % 16) {
        return;
    }
    if (runtime.isGraphRecording() || weight->device() != runtime.device()) {
        throw std::logic_error("Invalid runtime for gate/up weight preparation");
    }
    // Keep the original checkpoint layout for prefill and eager calls.
    auto packed = runtime::Tensor::empty(runtime, {weight->size(0), Layout::kStride}, runtime::DataType::kUInt8);
    try {
        Layout::Prepare(execution::detail::view(weight), execution::detail::view(packed), reinterpret_cast<void *>(runtime.stream()));
        runtime.syncStream();
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
    packed_gate_up_ = std::move(packed);
#endif
}

infinilm::runtime::Tensor MLP::forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &hidden_states, bool local) const {
    runtime::Tensor intermediate;
#if defined(INFINI_OPS_PACKED_GATE_UP)
    // The packed kernel uses a 16-row tile. At low utilization its
    // preparation and synchronization cost outweighs the smaller reads.
    if (packed_gate_up_ && runtime.isGraphRecording() && hidden_states->dtype() == runtime::DataType::kBFloat16
        && hidden_states->is_contiguous() && hidden_states->ndim() >= 1 && hidden_states->shape().back() == hidden_size_
        && hidden_states->numel() >= 8 * hidden_size_ && hidden_states->numel() <= 16 * hidden_size_
        && reinterpret_cast<uintptr_t>(hidden_states->data()) % 16 == 0) {
        auto shape = hidden_states->shape();
        shape.back() = packed_gate_up_->size(0) / 2;
        const auto rows = hidden_states->numel() / hidden_size_;
        intermediate = runtime::Tensor::empty(runtime, shape, hidden_states->dtype());
        infini::ops::Config config;
        config.set_implementation_index(1);
        execution::submit<infini::ops::internal::GateUpSwiglu>(runtime, config,
                                                               hidden_states->view({rows, hidden_size_}), packed_gate_up_, intermediate->view({rows, shape.back()}));
    } else
#endif
    {
        auto hidden_states_mutable = hidden_states;
        // GateUpParallelLinear produces the packed [gate, up] layout expected here.
        auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
        auto activation_shape = gate_up->shape();
        if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
            throw std::runtime_error("SiluAndMul input last dim must be even.");
        }
        activation_shape.back() /= 2;
        intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
        infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    }
    if (local) {
        if (use_bias_) {
            throw std::invalid_argument("Cannot defer reduction for a biased down projection");
        }
        return down_proj_->BaseLinear::forward(runtime, intermediate);
    }
    auto output = down_proj_->forward(runtime, intermediate);
    return output;
}
} // namespace infinilm::layers::mlp
