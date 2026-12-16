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

public:
    void process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    void reset_state() {
        ngram_history_.clear();
        short_conv_state_.clear();
        history_pool_.reset();
        conv_state_pool_.reset();
        pool_rows_ = 0;
    }

    // Per-request PLE state, indexed by the request's recurrent state slot.
    // Called from reset_cache, once the cache's recurrent pools exist.
    void ensure_state_pools(
        infinilm::runtime::Runtime &runtime,
        const infinilm::global_state::ForwardContext &forward_context,
        infinilm::runtime::DataType dtype);

    // Rows a decode warmup writes through this layer. The graph compiler
    // backs them up and restores them after capture.
    std::vector<infinilm::runtime::Tensor> graph_prepare_views(size_t warmup_row) const {
        std::vector<infinilm::runtime::Tensor> views;
        if (history_pool_ && warmup_row < history_pool_->size(0)) {
            views.push_back(history_pool_->narrow({{0, warmup_row, 1}}));
        }
        if (conv_state_pool_ && warmup_row < conv_state_pool_->size(0)) {
            views.push_back(conv_state_pool_->narrow({{0, warmup_row, 1}}));
        }
        return views;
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
    infinilm::runtime::Tensor packed_norm_key_;
    infinilm::runtime::Tensor packed_norm_query_;
    infinilm::runtime::Tensor packed_norm_conv_;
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
    std::vector<infinilm::runtime::Tensor> resident_shards_;
    // Row 0 is the canonical fresh row: EOS-padded history, zero conv state.
    infinilm::runtime::Tensor history_pool_;    // [rows, ngram_size_ - 1]
    infinilm::runtime::Tensor conv_state_pool_; // [rows, hc_hidden_size_, state_len]
    size_t pool_rows_{0};
    // The n-gram embedding table is sharded by whole checkpoint shards across
    // tensor-parallel ranks; each rank looks up its resident shards and the
    // partial vectors are summed with an all-reduce.
    infinilm::runtime::DataType embedding_dtype_{infinilm::runtime::DataType::kBFloat16};
    size_t tp_size_{1};
    size_t shard_first_{0};
    size_t shard_count_{0};
    infinicclComm_t comm_{nullptr};
    infinilm::runtime::Tensor embedding_table_cpu_;
    infinilm::runtime::Tensor conv_weight_cpu_;
    infinilm::runtime::Tensor layer_multipliers_cpu_;
    infinilm::runtime::Tensor ngram_heads_vocab_sizes_cpu_;
    infinilm::runtime::Tensor ngram_heads_offsets_cpu_;

    std::vector<std::vector<int64_t>> ngram_history_;
    std::vector<std::vector<std::uint16_t>> short_conv_state_;
};

} // namespace infinilm::models::qwen4_moe
