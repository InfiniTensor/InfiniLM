#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::runtime {
class Runtime;
}
namespace infinilm::engine::distributed {
struct RankInfo;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

// Gated GELU-tanh MLP used by Gemma4-Unified. The stock InfiniLM MLP is
// SiLU-only, so this component keeps the upstream activation semantics inside
// the Gemma4 files and reuses the existing linear and Gelu operators.
class Gemma4UnifiedMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedMLP(infinilm::runtime::Runtime &runtime,
                     std::shared_ptr<infinilm::config::ModelConfig> model_config,
                     size_t layer_idx,
                     const engine::distributed::RankInfo &rank_info,
                     ::infinilm::backends::AttentionBackend attention_backend,
                     const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::nn::Linear> gate_proj_;
    std::shared_ptr<infinilm::nn::Linear> up_proj_;
    std::shared_ptr<infinilm::nn::Linear> down_proj_;
};

class Gemma4UnifiedTextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextDecoderLayer(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        size_t layer_idx,
        const engine::distributed::RankInfo &rank_info,
        ::infinilm::backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4UnifiedAttention> self_attn_;
    std::shared_ptr<Gemma4UnifiedMLP> mlp_;
    infinilm::runtime::Tensor layer_scalar_;
};

class Gemma4UnifiedTextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextModel(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        ::infinilm::backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    // Runs the decoder stack on already-merged input embeddings. The
    // image+text path uses this after scattering image soft tokens into the
    // text embeddings.
    infinilm::runtime::Tensor forward_embeddings(
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &positions,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens(
        const infinilm::runtime::Tensor &input_ids,
        infinilm::global_state::ForwardContext &forward_context) const;

    size_t hidden_size() const { return hidden_size_; }

private:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4UnifiedTextDecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    infinilm::runtime::Tensor embed_scale_;
    size_t hidden_size_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
};

} // namespace infinilm::models::gemma4_unified
