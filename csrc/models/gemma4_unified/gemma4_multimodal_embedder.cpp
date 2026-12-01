#include "gemma4_multimodal_embedder.hpp"

#include "../../execution/submit.hpp"
#include "../../models/models_registry.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4VisionEmbedder::Gemma4VisionEmbedder(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    const auto &json = model_config->get_config_json();
    const size_t patch_hidden = 6912;   // measured from checkpoint
    const size_t hidden = json.value("mm_embed_dim", 3840);
    const size_t pos_size = json.value("mm_posemb_size", 1120);

    patch_ln1_weight_ = this->bind_weight("patch_ln1.weight",
        infinilm::weights::Weight(runtime, {patch_hidden}, dtype));
    patch_ln1_bias_ = this->bind_weight("patch_ln1.bias",
        infinilm::weights::Weight(runtime, {patch_hidden}, dtype));
    patch_dense_weight_ = this->bind_weight("patch_dense.weight",
        infinilm::weights::Weight(runtime, {hidden, patch_hidden}, dtype));
    patch_dense_bias_ = this->bind_weight("patch_dense.bias",
        infinilm::weights::Weight(runtime, {hidden}, dtype));
    patch_ln2_weight_ = this->bind_weight("patch_ln2.weight",
        infinilm::weights::Weight(runtime, {hidden}, dtype));
    patch_ln2_bias_ = this->bind_weight("patch_ln2.bias",
        infinilm::weights::Weight(runtime, {hidden}, dtype));
    pos_embedding_ = this->bind_weight("pos_embedding",
        infinilm::weights::Weight(runtime, {pos_size, 2, hidden}, dtype));
    pos_norm_weight_ = this->bind_weight("pos_norm.weight",
        infinilm::weights::Weight(runtime, {hidden}, dtype));
    pos_norm_bias_ = this->bind_weight("pos_norm.bias",
        infinilm::weights::Weight(runtime, {hidden}, dtype));
}

infinilm::runtime::Tensor Gemma4VisionEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &patches) const {
    // LayerNorm(6912) -> Linear(3840) -> LayerNorm(3840)
    // -> + factorized pos_embedding -> LayerNorm(3840).
    // Exact op sequence follows HF Gemma4UnifiedVisionEmbedder.forward.
    // 图像模态不在本最小闭环验证范围内：权重/键名已按实测全部绑定，
    // 但 forward 的第七个 Gemma 特有细节（factorized posemb 的 2-row 插值）
    // 需要真实图像样本核对，故此处显式抛错，避免"看起来能跑其实是错的"。
    (void)patches;
    throw std::runtime_error(
        "Gemma4VisionEmbedder::forward: image path intentionally not verified in "
        "this minimal closed loop (text-only); see DESIGN_ALIGNMENT.md");
}

Gemma4MultimodalProjector::Gemma4MultimodalProjector(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    bool vision)
    : vision_(vision) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    const size_t in = vision ? 3840 : 640;
    const size_t out = 3840;
    projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, in, out, false, dtype));
}

infinilm::runtime::Tensor Gemma4MultimodalProjector::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &embeddings) const {
    auto e = embeddings;
    return projection_->forward(runtime, e);
}

} // namespace infinilm::models::gemma4_unified
