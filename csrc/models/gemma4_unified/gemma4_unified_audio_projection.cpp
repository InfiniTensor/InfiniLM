#include "gemma4_unified_audio_projection.hpp"

#include "../../execution/submit.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/runtime.hpp"

#include <memory>
#include <stdexcept>
#include <utility>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

std::shared_ptr<infinilm::config::ModelConfig> require_audio_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 audio projection requires a config");
    }
    return model_config;
}

} // namespace

Gemma4UnifiedAudioProjection::Gemma4UnifiedAudioProjection(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    model_config = require_audio_config(model_config);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    if (!spec.audio) {
        throw std::invalid_argument(
            "Gemma4 audio projection requires audio_config");
    }
    const auto &audio = *spec.audio;
    dtype_ = spec.dtype;
    audio_embed_dim_ = audio.audio_embed_dim;
    output_proj_dims_ = audio.output_proj_dims;
    rms_norm_eps_ = audio.rms_norm_eps;
    construction_owner_ = &runtime;

    embedding_projection_ = std::make_shared<infinilm::nn::Linear>(
        runtime, output_proj_dims_, spec.hidden_size, false, dtype_);
    this->bind_child("embedding_projection", embedding_projection_);

    unit_rms_weight_ = Tensor::empty(runtime, {output_proj_dims_}, dtype_);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        unit_rms_weight_, 1.0, unit_rms_weight_);
}

Tensor Gemma4UnifiedAudioProjection::forward(
    Runtime &runtime,
    const Tensor &inputs) const {
    if (construction_owner_ == nullptr) {
        throw std::logic_error("Gemma4 audio projection was not constructed");
    }
    construction_owner_->assertOwnerThread();
    if (&runtime != construction_owner_ || runtime.device() != inputs->device()) {
        throw std::invalid_argument(
            "Gemma4 audio projection Runtime and tensor must share a device");
    }
    if (inputs->ndim() != 2 || inputs->size(1) != output_proj_dims_) {
        throw std::invalid_argument(
            "Gemma4 audio projection expects [N, audio_embed_dim]");
    }
    auto normed = Tensor::empty(runtime, inputs->shape(), dtype_);
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), inputs,
        unit_rms_weight_, static_cast<float>(rms_norm_eps_), normed);
    return embedding_projection_->forward(runtime, normed);
}

} // namespace infinilm::models::gemma4_unified
