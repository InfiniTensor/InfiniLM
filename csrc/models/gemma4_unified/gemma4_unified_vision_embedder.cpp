#include "gemma4_unified_vision_embedder.hpp"

#include <exception>
#include <memory>
#include <stdexcept>

#include "runtime/device.hpp"
#include "runtime/runtime.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"

namespace infinilm::models::gemma4_unified {

namespace {
// The HF patch_ln1/patch_ln2/pos_norm are bare torch.nn.LayerNorm modules with
// the default eps=1e-5 (vision_config.rms_norm_eps only serves the weight-free
// RMSNorm before the multimodal projection).
constexpr double kTorchLayerNormEps = 1e-5;
} // namespace

Gemma4VisionPatchTower::Gemma4VisionPatchTower(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> vision_config,
    const engine::distributed::RankInfo &rank) {
    (void)rank; // the patch tower is a replicated module (no TP split; same
                // as the siglip_vision precedent)
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Gemma4VisionPatchTower construction requires eager Runtime");
    }
    try {
        const auto &dtype{vision_config->get_dtype()};
        dtype_ = dtype;
        const size_t patch_size = vision_config->get<size_t>("patch_size");
        const size_t pooling_kernel_size = vision_config->get_or<size_t>("pooling_kernel_size", 3);
        mm_embed_dim_ = vision_config->get<size_t>("mm_embed_dim");
        mm_posemb_size_ = vision_config->get<size_t>("mm_posemb_size");
        // HF: model_patch_size is derived as
        // patch_size*pooling_kernel_size (default 48).
        const size_t model_patch_size = patch_size * pooling_kernel_size;
        patch_dim_ = model_patch_size * model_patch_size * 3;

        patch_ln1_ = this->bind_child(
            "patch_ln1",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, patch_dim_, kTorchLayerNormEps, dtype));
        patch_dense_ = this->bind_child(
            "patch_dense",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, patch_dim_, mm_embed_dim_, true, dtype));
        patch_ln2_ = this->bind_child(
            "patch_ln2",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, mm_embed_dim_, kTorchLayerNormEps, dtype));

        // The original checkpoint key is the bare "pos_embedding"
        // ([mm_posemb_size, 2, mm_embed_dim]).
        pos_embedding_ = this->bind_weight(
            "pos_embedding",
            infinilm::weights::Weight(runtime, {mm_posemb_size_, 2, mm_embed_dim_}, dtype));

        pos_norm_ = this->bind_child(
            "pos_norm",
            std::make_shared<infinilm::layers::LayerNorm>(runtime, mm_embed_dim_, kTorchLayerNormEps, dtype));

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

infinilm::runtime::Tensor Gemma4VisionPatchTower::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixel_values,
    const infinilm::runtime::Tensor &image_position_ids) const {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        // Same as the existing minicpmv precedent: dynamic multimodal
        // metadata does not participate in graph recording.
        throw std::invalid_argument(
            "gemma4_unified vision forward is not recording-qualified; use an eager Runtime");
    }
    if (pixel_values->ndim() != 2 || pixel_values->size(1) != patch_dim_) {
        throw std::invalid_argument(
            "gemma4_unified vision forward expects pixel_values [n_patches, patch_dim]");
    }
    const size_t n = pixel_values->size(0);
    if (image_position_ids->ndim() != 2 || image_position_ids->size(0) != n
        || image_position_ids->size(1) != 2) {
        throw std::invalid_argument(
            "gemma4_unified vision forward expects image_position_ids [n_patches, 2]");
    }
    if (pixel_values->dtype() != dtype_) {
        throw std::invalid_argument(
            "gemma4_unified vision forward requires pixel_values in the model dtype "
            "(metax has no Cast implementation; convert in the processor instead)");
    }
    const auto device_type = runtime.device().type();

    // Factorized 2D positions: HF pos_embs =
    // pos_embedding[x][0] + pos_embedding[y][1]. The clamp and valid multiply
    // are done by the processor (-1 padding rows sit at the tail and are
    // cropped away by the span).
    auto pos_weight = pos_embedding_->view({mm_posemb_size_, 2 * mm_embed_dim_});
    auto x_ids = image_position_ids->narrow({{1, 0, 1}})->contiguous(runtime)->view({n});
    auto y_ids = image_position_ids->narrow({{1, 1, 1}})->contiguous(runtime)->view({n});
    auto x_rows = infinilm::runtime::Tensor::empty(runtime, {n, 2 * mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(device_type), x_ids, pos_weight, x_rows);
    INFINILM_TRACE_OP(Embedding, x_rows);
    auto y_rows = infinilm::runtime::Tensor::empty(runtime, {n, 2 * mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(device_type), y_ids, pos_weight, y_rows);
    INFINILM_TRACE_OP(Embedding, y_rows);
    auto x_parts = x_rows->view({n, 2, mm_embed_dim_})
                       ->narrow({{1, 0, 1}})
                       ->view({n, mm_embed_dim_})
                       ->contiguous(runtime);
    auto y_parts = y_rows->view({n, 2, mm_embed_dim_})
                       ->narrow({{1, 1, 1}})
                       ->view({n, mm_embed_dim_})
                       ->contiguous(runtime);
    auto pos = infinilm::runtime::Tensor::empty(runtime, {n, mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device_type), x_parts, y_parts, pos);
    INFINILM_TRACE_OP(Add, pos);

    // Patch tower: LN1 -> Dense(+bias) -> LN2 -> +pos -> pos_norm
    // (LN with eps=1e-5).
    auto hidden = patch_ln1_->forward(runtime, pixel_values);
    auto dense_input = hidden; // linear forward takes a non-const ref
    auto embedded = patch_dense_->forward(runtime, dense_input);
    auto normed = patch_ln2_->forward(runtime, embedded);
    auto with_pos = infinilm::runtime::Tensor::empty(runtime, {n, mm_embed_dim_}, dtype_);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device_type), normed, pos, with_pos);
    INFINILM_TRACE_OP(Add, with_pos);
    return pos_norm_->forward(runtime, with_pos);
}

} // namespace infinilm::models::gemma4_unified
