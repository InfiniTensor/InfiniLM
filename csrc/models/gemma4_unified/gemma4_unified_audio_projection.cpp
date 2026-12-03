#include "gemma4_unified_audio_projection.hpp"
#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4UnifiedAudioProjection::Gemma4UnifiedAudioProjection(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    const auto &json = model_config->get_config_json();
    if (!json.contains("audio_config") || !json.at("audio_config").is_object()) {
        throw std::invalid_argument("Gemma4Unified audio path requires audio_config");
    }
    const auto &audio = json.at("audio_config");
    if (!audio.contains("audio_embed_dim") || !audio.at("audio_embed_dim").is_number_integer()) {
        throw std::invalid_argument("Gemma4Unified audio requires audio_embed_dim");
    }
    const size_t embed_dim = static_cast<size_t>(audio.at("audio_embed_dim").get<int64_t>());
    const size_t hidden = model_config->get<size_t>("hidden_size");
    const double eps = audio.value("rms_norm_eps", 1e-6);
    if (embed_dim == 0 || hidden == 0) {
        throw std::invalid_argument("Gemma4Unified audio geometry must be positive");
    }

    try {
        embedding_pre_projection_norm_ = this->bind_child(
            "embedding_pre_projection_norm",
            std::make_shared<Gemma4RMSNorm>(runtime, embed_dim, eps, dtype, false));
        embedding_projection_ = this->bind_child(
            "embedding_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, embed_dim, hidden, false, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

Tensor Gemma4UnifiedAudioProjection::forward(Runtime &runtime,
                                             const Tensor &input_features) const {
    runtime.assertOwnerThread();
    if (input_features->ndim() != 2) {
        throw std::invalid_argument("Gemma4Unified audio projection expects [frames, audio_embed_dim]");
    }
    auto normalized = embedding_pre_projection_norm_->forward(runtime, input_features);
    return embedding_projection_->forward(runtime, normalized);
}

} // namespace infinilm::models::gemma4_unified
