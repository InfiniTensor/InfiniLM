#include "gemma4_unified_image_projection.hpp"
#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"

#include <base/embedding.h>

#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4_unified {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

namespace {
size_t positive(const nlohmann::json &json, const char *key) {
    if (!json.contains(key) || !json.at(key).is_number_integer() || json.at(key).get<int64_t>() <= 0) {
        throw std::invalid_argument(std::string("Gemma4Unified vision requires positive '") + key + "'");
    }
    return static_cast<size_t>(json.at(key).get<int64_t>());
}
} // namespace

Gemma4UnifiedImageProjection::Gemma4UnifiedImageProjection(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    const auto &json = model_config->get_config_json();
    if (!json.contains("vision_config") || !json.at("vision_config").is_object()) {
        throw std::invalid_argument("Gemma4Unified image path requires vision_config");
    }
    const auto &vision = json.at("vision_config");
    const size_t patch_size = positive(vision, "patch_size");
    const size_t pooling = positive(vision, "pooling_kernel_size");
    mm_embed_dim_ = positive(vision, "mm_embed_dim");
    const size_t posemb_size = positive(vision, "mm_posemb_size");
    const double eps = vision.value("rms_norm_eps", 1e-6);
    const size_t hidden = positive(json, "hidden_size");
    const size_t model_patch = patch_size * pooling;
    const size_t patch_dim = model_patch * model_patch * 3;

    try {
        patch_ln1_ = this->bind_child("patch_ln1", std::make_shared<infinilm::layers::LayerNorm>(
                                                       runtime, patch_dim, eps, dtype));
        patch_dense_ = this->bind_child("patch_dense", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                                           runtime, patch_dim, mm_embed_dim_, true, dtype));
        patch_ln2_ = this->bind_child("patch_ln2", std::make_shared<infinilm::layers::LayerNorm>(
                                                       runtime, mm_embed_dim_, eps, dtype));
        pos_norm_ = this->bind_child("pos_norm", std::make_shared<infinilm::layers::LayerNorm>(
                                                     runtime, mm_embed_dim_, eps, dtype));
        embedding_pre_projection_norm_ = this->bind_child(
            "multimodal_embedder.embedding_pre_projection_norm",
            std::make_shared<Gemma4RMSNorm>(runtime, mm_embed_dim_, eps, dtype, false));
        embedding_projection_ = this->bind_child(
            "multimodal_embedder.embedding_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, mm_embed_dim_, hidden, false, dtype));
        pos_embedding_ = this->bind_weight(
            "pos_embedding", infinilm::weights::Weight(runtime, {posemb_size * 2, mm_embed_dim_}, dtype));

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

Tensor Gemma4UnifiedImageProjection::forward(Runtime &runtime,
                                             const Tensor &pixel_values,
                                             const Tensor &position_indices) const {
    runtime.assertOwnerThread();
    if (pixel_values->ndim() != 2 || position_indices->ndim() != 2
        || pixel_values->size(0) != position_indices->size(0)) {
        throw std::invalid_argument("Gemma4Unified image projection expects aligned [patches, dim] tensors");
    }
    auto mutable_pixels = pixel_values;
    auto h = patch_ln1_->forward(runtime, mutable_pixels);
    h = patch_dense_->forward(runtime, h);
    h = patch_ln2_->forward(runtime, h);

    // Factorized lookup: the processor emits flattened indices (pos * 2 + axis)
    // and strips padding patches.  The x/y embedding rows are summed with two
    // lookups and an Add so the path only depends on always-available ops
    // (the generic Sum kernel is not provided for the MetaX backend).
    auto indices = position_indices->contiguous(runtime);
    auto pos_table = pos_embedding_.tensor();
    const size_t num_patches = indices->size(0);
    auto x_index = indices->narrow({{1, 0, 1}})->contiguous(runtime)->view({num_patches});
    auto y_index = indices->narrow({{1, 1, 1}})->contiguous(runtime)->view({num_patches});
    auto x_embed = Tensor::empty(runtime, {num_patches, mm_embed_dim_}, pos_table->dtype());
    auto y_embed = Tensor::empty(runtime, {num_patches, mm_embed_dim_}, pos_table->dtype());
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        x_index, pos_table, x_embed);
    INFINILM_TRACE_OP(Embedding, x_embed);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        y_index, pos_table, y_embed);
    INFINILM_TRACE_OP(Embedding, y_embed);
    auto pos_sum = Tensor::empty(runtime, {num_patches, mm_embed_dim_}, x_embed->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        x_embed, y_embed, pos_sum);
    INFINILM_TRACE_OP(Add, pos_sum);

    auto with_pos = Tensor::empty(runtime, h->shape(), h->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        h, pos_sum, with_pos);
    INFINILM_TRACE_OP(Add, with_pos);

    h = pos_norm_->forward(runtime, with_pos);
    h = embedding_pre_projection_norm_->forward(runtime, h);
    return embedding_projection_->forward(runtime, h);
}

} // namespace infinilm::models::gemma4_unified
