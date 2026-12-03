#include "gemma4_unified_image_projection.hpp"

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

std::shared_ptr<infinilm::config::ModelConfig> require_vision_config(
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 image projection requires a config");
    }
    return model_config;
}

} // namespace

Gemma4UnifiedVisionEmbedder::Gemma4UnifiedVisionEmbedder(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    model_config = require_vision_config(model_config);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    if (!spec.vision) {
        throw std::invalid_argument(
            "Gemma4 vision embedder requires vision_config");
    }
    const auto &vision = *spec.vision;
    dtype_ = spec.dtype;
    patch_dim_ = vision.patch_dim;
    mm_embed_dim_ = vision.mm_embed_dim;
    posemb_size_ = vision.posemb_size;
    rms_norm_eps_ = vision.rms_norm_eps;
    construction_owner_ = &runtime;

    patch_ln1_ = std::make_shared<infinilm::layers::LayerNorm>(
        runtime, patch_dim_, vision.layer_norm_eps, dtype_);
    this->bind_child("patch_ln1", patch_ln1_);
    patch_dense_ = std::make_shared<infinilm::nn::Linear>(
        runtime, patch_dim_, mm_embed_dim_, true, dtype_);
    this->bind_child("patch_dense", patch_dense_);
    patch_ln2_ = std::make_shared<infinilm::layers::LayerNorm>(
        runtime, mm_embed_dim_, vision.layer_norm_eps, dtype_);
    this->bind_child("patch_ln2", patch_ln2_);

    pos_embedding_ = this->bind_weight(
        "pos_embedding",
        infinilm::weights::Weight(
            runtime, {posemb_size_, 2, mm_embed_dim_}, dtype_));
    pos_norm_ = std::make_shared<infinilm::layers::LayerNorm>(
        runtime, mm_embed_dim_, vision.layer_norm_eps, dtype_);
    this->bind_child("pos_norm", pos_norm_);

    // pos_embedding is [mm_posemb_size, 2, mm_embed_dim] in row-major order, so
    // flattening it yields interleaved (x, y) rows: x row for position p is
    // 2 * p, y row is 2 * p + 1. Keep the scalar 1 used to form the y index.
    pos_one_ = Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt64);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()), pos_one_,
        1.0, pos_one_);

    unit_rms_weight_ = Tensor::empty(runtime, {mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        unit_rms_weight_, 1.0, unit_rms_weight_);
}

Tensor Gemma4UnifiedVisionEmbedder::forward(
    Runtime &runtime,
    const Tensor &pixel_values,
    const Tensor &positions) const {
    if (construction_owner_ == nullptr) {
        throw std::logic_error("Gemma4 vision embedder was not constructed");
    }
    construction_owner_->assertOwnerThread();
    if (&runtime != construction_owner_ || runtime.device() != pixel_values->device()
        || runtime.device() != positions->device()) {
        throw std::invalid_argument(
            "Gemma4 vision embedder Runtime and tensors must share a device");
    }
    if (pixel_values->ndim() != 2 || pixel_values->size(1) != patch_dim_
        || positions->ndim() != 2 || positions->size(1) != 2
        || positions->dtype() != infinilm::runtime::DataType::kInt64
        || positions->size(0) != pixel_values->size(0)) {
        throw std::invalid_argument(
            "Gemma4 vision embedder expects pixel_values [N, patch_dim] and "
            "positions [N, 2]");
    }
    const size_t num_patches = pixel_values->size(0);
    if (num_patches == 0) {
        return Tensor::empty(runtime, {0, mm_embed_dim_}, dtype_);
    }

    auto hidden = patch_ln1_->forward(runtime, pixel_values);
    hidden = patch_dense_->forward(runtime, hidden);
    hidden = patch_ln2_->forward(runtime, hidden);

    auto pos_table = pos_embedding_->view({posemb_size_ * 2, mm_embed_dim_});
    auto x_index = positions->narrow({{1, 0, 1}})
                       ->contiguous(runtime)
                       ->view({num_patches});
    auto y_index = positions->narrow({{1, 1, 1}})
                       ->contiguous(runtime)
                       ->view({num_patches});
    auto x_offset_index = Tensor::empty(
        runtime, {num_patches}, infinilm::runtime::DataType::kInt64);
    auto y_offset_index = Tensor::empty(
        runtime, {num_patches}, infinilm::runtime::DataType::kInt64);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), x_index,
        x_index, x_offset_index);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), y_index,
        y_index, y_offset_index);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), y_offset_index,
        pos_one_, y_offset_index);

    auto x_embedding = Tensor::empty(
        runtime, {num_patches, mm_embed_dim_}, dtype_);
    auto y_embedding = Tensor::empty(
        runtime, {num_patches, mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        x_offset_index, pos_table, x_embedding);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Embedding::DefaultConfig(runtime.device().type()), y_offset_index,
        pos_table, y_embedding);

    auto with_pos = Tensor::empty(runtime, hidden->shape(), dtype_);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), hidden,
        x_embedding, with_pos);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()), with_pos,
        y_embedding, with_pos);
    hidden = pos_norm_->forward(runtime, with_pos);

    auto normed = Tensor::empty(runtime, hidden->shape(), dtype_);
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), hidden,
        unit_rms_weight_, static_cast<float>(rms_norm_eps_), normed);
    return normed;
}

Gemma4UnifiedImageProjection::Gemma4UnifiedImageProjection(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    model_config = require_vision_config(model_config);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    if (!spec.vision) {
        throw std::invalid_argument(
            "Gemma4 image projection requires vision_config");
    }
    const auto &vision = *spec.vision;
    dtype_ = spec.dtype;
    output_proj_dims_ = vision.output_proj_dims;
    rms_norm_eps_ = vision.rms_norm_eps;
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

Tensor Gemma4UnifiedImageProjection::forward(
    Runtime &runtime,
    const Tensor &inputs) const {
    if (construction_owner_ == nullptr) {
        throw std::logic_error("Gemma4 image projection was not constructed");
    }
    construction_owner_->assertOwnerThread();
    if (&runtime != construction_owner_ || runtime.device() != inputs->device()) {
        throw std::invalid_argument(
            "Gemma4 image projection Runtime and tensor must share a device");
    }
    if (inputs->ndim() != 2 || inputs->size(1) != output_proj_dims_) {
        throw std::invalid_argument(
            "Gemma4 image projection expects [N, output_proj_dims]");
    }
    auto normed = Tensor::empty(runtime, inputs->shape(), dtype_);
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()), inputs,
        unit_rms_weight_, static_cast<float>(rms_norm_eps_), normed);
    return embedding_projection_->forward(runtime, normed);
}

} // namespace infinilm::models::gemma4_unified
