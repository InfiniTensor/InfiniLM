#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#include "expert_weights.hpp"
#include "runtime/runtime.hpp"

#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace infinilm::models::deepseek_v4 {

W8A8ExpertWeights::W8A8ExpertWeights(runtime::Runtime &rt, size_t experts, size_t hidden,
                                     size_t intermediate, size_t rank, size_t ranks, bool shared) {
    using runtime::DataType;
    using runtime::Tensor;
    using weights::Weight;
    if (!experts || !hidden || !intermediate || !ranks || rank >= ranks
        || intermediate % ranks || (shared && experts != 1)) {
        throw std::invalid_argument("Invalid DeepSeek V4 W8A8 expert TP geometry");
    }
    const auto local = intermediate / ranks;
    const auto limit = std::numeric_limits<size_t>::max();
    if (local > limit / 2 || experts > limit / (2 * local) / hidden
        || experts > limit / hidden / sizeof(float)
        || experts > limit / (2 * local) / sizeof(float)) {
        throw std::overflow_error("DeepSeek V4 W8A8 expert weight size overflows");
    }

    // Packed TN stores 32 signed weights per 16 bytes. Shard the
    // byte axis after validating that a TP boundary never splits a tile.
    size_t pack = 1;
#if defined(INFINILM_V4_PACKED_INT4)
    if (!shared) {
        if (hidden % 32 || local % 32) {
            throw std::invalid_argument("Invalid INT4 shard alignment");
        }
        pack = 2;
    }
#endif
    gate_up_ = Tensor::empty_parameter(rt, {experts, 2 * local, hidden / pack}, DataType::kInt8);
    gate_up_scale_ = Tensor::empty_parameter(rt, {experts, 2 * local, 1}, DataType::kFloat32);
    down_ = Tensor::empty_parameter(rt, {experts, hidden, local / pack}, DataType::kInt8);
    down_scale_ = Tensor::empty_parameter(rt, {experts, hidden, 1}, DataType::kFloat32);

    for (size_t expert = 0; expert < experts; ++expert) {
        const auto prefix = shared ? std::string{} : std::to_string(expert) + ".";
        const auto select_gate = [&](const Tensor &pack, size_t offset) {
            return pack->narrow({{0, expert, 1}, {1, offset, local}})->squeeze(0);
        };
        bind_weight(prefix + "w1.weight", Weight(select_gate(gate_up_, 0), 0, rank, ranks));
        bind_weight(prefix + "w3.weight", Weight(select_gate(gate_up_, local), 0, rank, ranks));
        auto scale_view = [&](size_t offset) {
            auto scale = select_gate(gate_up_scale_, offset);
            return pack == 2 ? scale->view({1, local}) : scale;
        };
        bind_weight(prefix + "w1.weight_scale", Weight(scale_view(0), pack == 2 ? 1 : 0, rank, ranks));
        bind_weight(prefix + "w3.weight_scale", Weight(scale_view(local), pack == 2 ? 1 : 0, rank, ranks));
        bind_weight(prefix + "w2.weight", Weight(down_->narrow({{0, expert, 1}})->squeeze(0), 1, rank, ranks));
        auto scale = down_scale_->narrow({{0, expert, 1}})->squeeze(0);
        bind_weight(prefix + "w2.weight_scale", Weight(pack == 2 ? scale->view({1, hidden}) : scale));
    }
}

void W8A8ExpertWeights::process_weights_after_loading(runtime::Runtime &rt, bool) {
#if defined(INFINILM_V4_PACKED_INT4)
    if (rt.device().type() != runtime::Device::Type::kIluvatar) {
        return;
    }
    auto enabled = [](const char *name) {
        auto value = std::getenv(name);
        return value && std::string_view(value) == "1";
    };
    // Reuse the parameter allocation. Each byte holds the pair k and k+16,
    // so the TN-to-NN conversion is a byte permutation of 32-channel tiles.
    if (enabled("INFINILM_DSV4_EXPERT_NN") && down_->shape() == runtime::Shape{256, 4096, 128}) {
        auto packed = down_->view({256, 128, 2, 16, 8, 16})->permute({0, 4, 2, 5, 1, 3})->contiguous(rt);
        auto target = down_->view({256, 256, 2048});
        target->copy_from(rt, packed->view(target->shape()));
        down_ = target;
    }
    if (enabled("INFINILM_DSV4_SHARED_NN") && gate_up_->shape() == runtime::Shape{1, 512, 4096}) {
        auto packed = gate_up_->permute({0, 2, 1})->contiguous(rt);
        auto target = gate_up_->view(packed->shape());
        target->copy_from(rt, packed);
        gate_up_ = target;
    }
#endif
}

} // namespace infinilm::models::deepseek_v4
#endif
