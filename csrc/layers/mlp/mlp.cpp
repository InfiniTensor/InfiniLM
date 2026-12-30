#if defined(WITH_MARS) && !defined(INFINI_INTERNAL_V4)
#define INFINI_INTERNAL_V4 1
#endif
#include "mlp.hpp"
#include "../../global_state/global_state.hpp"
#include "../../weights/weights.hpp"
#include "../moe/ep/ep_config.hpp"
#include "../quantization/mars_blocked_linear.hpp"
#include "../quantization/none_quantization.hpp"
#include "fused_activation.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <exception>
#include <limits>
#include <string_view>

namespace infinilm::layers::mlp {

namespace {
// Each TP shard retains all of its channels. Pad gate and up independently
// so the packed SiLU split and the down projection share the same stride.
class MarsAlignedMLP final : public quantization::NoneQuantization {
    bool use_blocked_;
    static constexpr size_t width = 3696;
    static constexpr size_t aligned = 3712;

public:
    explicit MarsAlignedMLP(bool blocked) : use_blocked_(blocked) {}
    std::shared_ptr<quantization::BaseQuantization> process_weights_after_loading(
        runtime::Runtime &rt, quantization::ParamsMap &params, bool transpose, int dim) const override {
        if (!transpose) {
            return nullptr;
        }
        const auto source = params.at("weight");
        const bool gate = dim == 0;
        const auto expected = gate ? runtime::Shape{2 * width, 8192} : runtime::Shape{8192, width};
        if ((dim != 0 && dim != 1) || source->shape() != expected || source->device() != rt.device()) {
            throw std::invalid_argument("Unexpected Mars MLP shard");
        }
        const auto shape = gate ? runtime::Shape{2 * aligned, 8192} : runtime::Shape{8192, aligned};
        auto padded = runtime::Tensor::empty_parameter(rt, shape, source->dtype());
        try {
            rt.setDeviceMemoryAsync(padded->data(), 0, padded->nbytes(), rt.stream());
            if (!gate) {
                // Keep [out, in] for the row projection on Mars.
                padded->narrow({{1, 0, width}})->copy_from(rt, source);
                params.at("weight") = padded;
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
                if (use_blocked_) {
                    return quantization::MarsBlockedLinear::pack(rt, params);
                }
#endif
                return std::const_pointer_cast<quantization::BaseQuantization>(shared_from_this());
            }
            for (size_t i = 0; i < 2; ++i) {
                padded->narrow({{0, i * aligned, width}})->copy_from(rt, source->narrow({{0, i * width, width}}));
            }
            params.at("weight") = padded;
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
            if (use_blocked_) {
                return quantization::MarsBlockedLinear::pack(rt, params);
            }
#endif
            auto result = NoneQuantization::process_weights_after_loading(rt, params, true, dim);
            rt.syncStream(); // Transpose consumed the temporary padded source.
            return result;
        } catch (...) {
            try {
                rt.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }

    std::vector<quantization::SplitParam> split_params(
        const std::unordered_map<std::string, weights::Weight> &params,
        const std::vector<quantization::SplitInfo> &splits,
        int dim, int rank, int size, int heads) const override {
        auto logical = splits;
        // Before load the source is unpadded. Published views exclude both tails.
        if (dim == 0 && params.at("weight")->size(1) == 2 * aligned) {
            logical.at(1).start = aligned;
        }
        return NoneQuantization::split_params(params, logical, dim, rank, size, heads);
    }
};
} // namespace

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
    const auto *align = std::getenv("INFINILM_MARS_ALIGN_MLP");
    if (align && std::string_view(align) == "1"
        && runtime.device().type() == infinilm::runtime::Device::Type::kMars
        && model_config->get_or<std::string>("model_type", "") == "fm9g7b"
        && dtype == infinilm::runtime::DataType::kBFloat16 && !use_bias_
        && rank_info.tp_size == 8 && hidden_size_ == 8192 && intermediate_size_ == 3696 * 8
        && quantization_method && quantization_method->get_quant_scheme() == quantization::QuantScheme::NONE) {
        bool blocked = false;
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
        blocked = model_config->get_or<float>("scale_depth", 1.f) == 1.f && quantization::MarsBlockedLinear::enabled();
#endif
        quantization_method = std::make_shared<MarsAlignedMLP>(blocked);
    }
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

infinilm::runtime::Tensor MLP::forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &hidden_states) const {
    auto hidden_states_mutable = hidden_states;
    // GateUpParallelLinear produces the packed [gate, up] layout expected here.
    auto gate_up = gate_up_proj_->forward(runtime, hidden_states_mutable);
    auto activation_shape = gate_up->shape();
    if (activation_shape.empty() || activation_shape.back() % 2 != 0) {
        throw std::runtime_error("SiluAndMul input last dim must be even.");
    }
    activation_shape.back() /= 2;
    auto intermediate = infinilm::runtime::Tensor::empty(runtime, activation_shape, gate_up->dtype());
    infinilm::layers::mlp::packed_activation_into(runtime, intermediate, gate_up);
    auto output = down_proj_->forward(runtime, intermediate);
    return output;
}
} // namespace infinilm::layers::mlp
