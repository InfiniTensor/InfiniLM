#pragma once

#include "../qwen3_5/qwen3_5_attention.hpp"

namespace infinilm::models::qwen4_moe {

class Qwen4Attention : public qwen3_5::Qwen35Attention {
public:
    Qwen4Attention(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                   size_t layer, const engine::distributed::RankInfo &rank,
                   backends::AttentionBackend backend);

    runtime::Tensor forward(const runtime::Tensor &positions, const runtime::Tensor &hidden,
                            global_state::ForwardContext &context);

    void reset_index_cache(runtime::Runtime &runtime, const runtime::Tensor &kv);

private:
    std::shared_ptr<layers::linear::ReplicatedLinear> projection_;
    weights::Weight q_delta_, k_delta_;
    runtime::Tensor compressed_, suffix_, trig_;
    float eps_ = 0;
};

} // namespace infinilm::models::qwen4_moe
