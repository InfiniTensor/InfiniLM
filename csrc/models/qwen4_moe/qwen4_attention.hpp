#pragma once
#include "../qwen3_5/qwen3_5_attention.hpp"
namespace infinilm::models::qwen4_moe {
class Qwen4Attention final : public qwen3_5::Qwen35Attention {
public:
    Qwen4Attention(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> config, size_t layer, const engine::distributed::RankInfo &rank, ::infinilm::backends::AttentionBackend backend);

private:
    infinilm::runtime::Tensor attend_paged(const infinilm::runtime::Tensor &positions, const infinilm::runtime::Tensor &hidden,
                                           infinilm::runtime::Tensor &q, infinilm::runtime::Tensor &k, infinilm::runtime::Tensor &v,
                                           infinilm::global_state::ForwardContext &context) const override;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> query_norm_, key_norm_;
    float eps_{}, theta_{};
};
} // namespace infinilm::models::qwen4_moe
