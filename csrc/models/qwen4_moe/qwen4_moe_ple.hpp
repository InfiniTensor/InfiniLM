#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::qwen4_moe {

class Qwen4MoePLELayer : public infinilm::weights::ModelWeights {
public:
    Qwen4MoePLELayer(infinilm::runtime::Runtime &runtime,
                     std::shared_ptr<infinilm::config::ModelConfig> model_config,
                     size_t layer_idx,
                     const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &input_ids,
        infinilm::global_state::ForwardContext &forward_context);

    // INFINILM_QWEN4_PLE_REFERENCE=1 selects the host n-gram path, which is
    // kept as the numerical reference for the GPU path.
    static bool ple_reference_enabled();

  protected:
    infinilm::runtime::Tensor forward_gpu(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &input_ids,
        infinilm::global_state::ForwardContext &forward_context);

    infinilm::runtime::Tensor forward_reference(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &input_ids,
        infinilm::global_state::ForwardContext &forward_context);

    // [batch, hc_hidden_size_, state_len] view of the capacity-sized pool.
    infinilm::runtime::Tensor gpu_conv_state(
        infinilm::runtime::Runtime &runtime, size_t batch,
        infinilm::runtime::DataType dtype);

  public:

    void process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    // state_capacity is the cache's batch capacity. State buffers are sized
    // for it once, so their addresses stay stable for every batch size a
    // decode graph is captured with.
    void reset_state(size_t state_capacity = 0) {
        ngram_history_.clear();
        history_gpu_.reset();
        history_rows_ = 0;
        short_conv_state_.clear();
        short_conv_state_gpu_.reset();
        short_conv_state_rows_ = 0;
        state_capacity_ = state_capacity;
    }

protected:
    size_t layer_idx_;
    size_t hidden_size_;
    size_t hc_count_;
    size_t hc_hidden_size_;
    size_t ple_embed_dim_;
    size_t ngram_size_;
    size_t heads_per_ngram_;
    size_t ngram_heads_;
    size_t split_ngram_parts_;
    size_t eos_token_id_;
    size_t conv_kernel_size_;
    size_t short_conv_dilation_;
    size_t shard_rows_;
    double rms_norm_eps_;

    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> norm_key_;
    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> norm_query_;
    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> norm_conv_;
    std::array<infinilm::runtime::Tensor, 4> norm_key_weights_cpu_;
    std::array<infinilm::runtime::Tensor, 4> norm_query_weights_cpu_;
    std::array<infinilm::runtime::Tensor, 4> norm_conv_weights_cpu_;
    infinilm::runtime::Tensor norm_key_scale_;
    infinilm::runtime::Tensor norm_query_scale_;
    infinilm::runtime::Tensor norm_conv_scale_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> key_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> value_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> key_proj_cpu_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> value_proj_cpu_;
    infinilm::weights::Weight conv1d_weight_;
    infinilm::weights::Weight layer_multipliers_;
    infinilm::weights::Weight ngram_heads_vocab_sizes_;
    infinilm::weights::Weight ngram_heads_offsets_;
    std::vector<infinilm::runtime::Tensor> embedding_shards_;

    std::shared_ptr<infinilm::runtime::Runtime> cpu_runtime_;
    infinilm::runtime::Tensor embedding_shard_ptrs_gpu_;
    // One row per batch slot. The n-gram update is in place, so a replayed
    // decode graph always reads the history written by the previous step.
    infinilm::runtime::Tensor history_gpu_;
    size_t history_rows_{0};
    size_t state_capacity_{0};
    infinilm::runtime::Tensor embedding_table_cpu_;
    infinilm::runtime::Tensor conv_weight_cpu_;
    infinilm::runtime::Tensor layer_multipliers_cpu_;
    infinilm::runtime::Tensor ngram_heads_vocab_sizes_cpu_;
    infinilm::runtime::Tensor ngram_heads_offsets_cpu_;
    infinilm::runtime::Tensor short_conv_state_gpu_;
    size_t short_conv_state_rows_ = 0;

    std::vector<std::vector<int64_t>> ngram_history_;
    std::vector<std::vector<std::uint16_t>> short_conv_state_;
};

} // namespace infinilm::models::qwen4_moe
