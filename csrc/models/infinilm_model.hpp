#pragma once
#include <unordered_set>

#include "../backends/attention_backends.hpp"
#include "../cache/cache.hpp"
#include "../config/model_config.hpp"
#if defined(INFINILM_V4_BLOCK_FP8)
#include "../execution/graph/graph.hpp"
#endif
#include "../layers/quantization/w4_model_plan.hpp"
#include "../weights/weights.hpp"
#include "runtime/tensor.hpp"
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#include "execution/graph/graph.hpp"
#endif

#include <optional>
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#include <utility>
#endif
#include <vector>

#if defined(INFINILM_V4_DSPARK)
#include "models/deepseek_v4/deepseek_v4_dspark.hpp"
#endif
namespace infinilm {
namespace engine::distributed {
struct RankInfo;
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
}
namespace engine {
class RankBarrier;
class DeepSeekV4HostBatch;
#endif
} // namespace engine::distributed
namespace global_state {
struct ForwardContext;
}

class InfinilmModel : public infinilm::weights::ModelWeights {
public:
    struct Config {
        std::string model_type;
        virtual ~Config() = default;
#if defined(INFINILM_V4_BLOCK_FP8)
    };

    struct SpeculativeRequest {
        int64_t remaining_tokens;
        std::vector<int64_t> eos_token_ids;
    };

    struct SpeculativeRound {
        size_t draft_tokens;
        std::vector<SpeculativeRequest> requests;
    };

    struct SpeculativeCounts {
        size_t accepted{0};
        size_t proposed{0};
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    };

    struct EagerPackedTargetModes {
        bool packed_collectives{false};
        bool shared_plan{false};
        bool packed_mhc_pre{false};
        bool short_c4_index{false};
        bool operator==(const EagerPackedTargetModes &other) const {
            return packed_collectives == other.packed_collectives && shared_plan == other.shared_plan
                && packed_mhc_pre == other.packed_mhc_pre && short_c4_index == other.short_c4_index;
        }
#endif
    };

    struct Input {
        /// Token IDs: static `[batch, seq_len]`; paged packed `[1, token_count]`.
        std::optional<infinilm::runtime::Tensor> input_ids;
        /// Position IDs tensor of shape `[batch, seq_len]` or `[seq_len]`.
        std::optional<infinilm::runtime::Tensor> position_ids;
        /// Past Lengths of cached sequence for each request, of shape `[num_requests]`.
        std::optional<infinilm::runtime::Tensor> past_sequence_lengths;
        /// ToTal Lengths for each request sequence, of shape `[num_requests]`.
        std::optional<infinilm::runtime::Tensor> total_sequence_lengths;
        /// Offsets of each request in a continous-batched sequence, of shape `[num_requests + 1]`.
        std::optional<infinilm::runtime::Tensor> input_offsets;
        /// Cumulative total sequence lengths for each request, of shape `[num_requests + 1]`.
        std::optional<infinilm::runtime::Tensor> cu_seqlens;
        /// Block ids for each request `[batch, max_block_table_length]`. Used for paged cache.
        std::optional<infinilm::runtime::Tensor> block_tables;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        std::optional<infinilm::runtime::Tensor> ratio4_block_tables;
        std::optional<infinilm::runtime::Tensor> ratio128_block_tables;
        std::optional<infinilm::runtime::Tensor> state4_block_tables;
        std::optional<infinilm::runtime::Tensor> state128_block_tables;
#endif
        /// Slot ids for each token `[seq]`. Used for paged cache.
        std::optional<infinilm::runtime::Tensor> slot_mapping;
        /// Mamba state cache indices read at the start of each request forward, of shape `[num_requests]`.
        std::optional<infinilm::runtime::Tensor> mamba_init_state_indices;
        /// Mamba state cache indices written with the final state of each request forward, of shape `[num_requests]`.
        std::optional<infinilm::runtime::Tensor> mamba_final_state_indices;
        /// Image pixel values for multi-modal models.
        /// Vector of tensors. Shape is model-specific (e.g. LLaVA: [batch, 3, H, W], MiniCPM-V: [n_patch, 3, filter_H, H * W / filter_H]).
        std::optional<std::vector<infinilm::runtime::Tensor>> pixel_values;
        /// Image placeholder bounds for MiniCPM-V style replacement.
        /// Vector of tensors shape: [n_patch, 2].
        std::optional<std::vector<infinilm::runtime::Tensor>> image_bound;
        /// Target patch sizes for each image (MiniCPM-V).
        /// Vector of tensors shape: [n_path, 2] if pre-flattened.
        std::optional<std::vector<infinilm::runtime::Tensor>> tgt_sizes;
        /// Qwen-style image grids. Vector of tensors shape: [3] with temporal, height, width.
        std::optional<std::vector<infinilm::runtime::Tensor>> image_grid_thw;
        /// req_id for each pixel_values among a batch.
        std::optional<std::vector<size_t>> image_req_ids;
        /// Flattened [start, end) visual token ranges in the packed language sequence.
        std::optional<std::vector<size_t>> visual_token_ranges;
        /// Target model hidden states consumed by draft/MTP models.
        std::optional<infinilm::runtime::Tensor> target_hidden_states;
        /// Preserve logits for every packed position for speculative/MTP callers.
        bool sample_all_positions{false};
        size_t logical_kv_upper_bound{0};
#if defined(INFINILM_V4_BLOCK_FP8)
        /// Optional round executed by a model that manages its own speculative state.
        std::optional<SpeculativeRound> speculative_round;
        bool greedy_tokens_only{false};
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        bool return_draft_hidden_states{false};
        bool rollback_v4_cache{false};
        bool mtp_draft_cache_only{false};
        bool mtp_eager_c3_draft_repair_cache_only{false};
        std::shared_ptr<const engine::DeepSeekV4HostBatch> deepseek_v4_host_batch;
        bool mtp_scratch_step{false};
        bool mtp_last_logits{false};
        // Token-only callers need logits only at the sampled positions.
        bool sampled_logits_only{false};
        bool mtp_graph_direct_commit{false};
        bool mtp_share_flashmla_schedule{false};
        bool mtp_graph_draft_seed{false};
        bool mtp_eager_packed_direct_commit{false};
        EagerPackedTargetModes mtp_eager_target_modes{};
#elif defined(INFINILM_V4_DYNAMIC_OFFSET)
        /// Optional device indices of draft tokens that need vocabulary logits.
        std::optional<infinilm::runtime::Tensor> draft_logits_indices;
        bool return_all_hidden_states{false};
#endif
#if defined(INFINILM_V4_DSPARK)
        DSparkRequest dspark;
#endif
        bool diffusion_preview{false};
        bool diffusion_expert_budget{false};
    };

    struct Output {
        /// Logits.
        infinilm::runtime::Tensor logits;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        /// Optional final hidden states, used for MTP/Eagle draft models.
#else
        /// Optional final hidden states, used by MTP/Eagle draft models.
#endif
        infinilm::runtime::Tensor hidden_states;
#if defined(INFINILM_V4_BLOCK_FP8)
        /// Completed tokens for models that execute their own speculative round.
        infinilm::runtime::Tensor output_ids;
        SpeculativeCounts speculative_counts;
        std::optional<execution::graph::Graph::ExecutionReport> graph_execution;
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        std::optional<execution::graph::Graph::ExecutionReport> model_graph_execution;
        // Rank 0 may produce greedy token IDs in its model-owned decode graph.
        infinilm::runtime::Tensor model_sampled_ids{};
        bool mtp_draft_cache_only_used{false};
        bool mtp_last_logits_used{false};
        infinilm::runtime::Tensor mtp_prefill_seeds{};
        std::optional<EagerPackedTargetModes> mtp_eager_target_receipt{};
#endif
#if defined(INFINILM_V4_DSPARK)
        DSparkRows dspark_rows;
#endif
    };

    virtual ~InfinilmModel() = default;
    virtual Output forward(const Input &input,
                           global_state::ForwardContext &forward_context) const
        = 0;
    virtual void reset_cache(const cache::CacheConfig *cache_config,
                             global_state::ForwardContext &forward_context,
                             backends::AttentionBackend attention_backend,
                             const engine::distributed::RankInfo &rank);
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    virtual void clone_v4_cache_pages(
        const std::vector<std::pair<size_t, size_t>> &copies,
        global_state::ForwardContext &forward_context,
        engine::RankBarrier &barrier) const;
#endif
    virtual const cache::CacheConfig *get_cache_config() const {
        return cache_config_.get();
    }
    const std::shared_ptr<infinilm::config::ModelConfig> &get_model_config() const {
        return model_config_;
    }

    // Opt in only when all request state touched by prepare lives in the
    // ordinary ForwardContext KV caches. Recurrent/vision/MLA models must
    // provide their own write-set contract before graph preparation is enabled.
    virtual bool supports_kv_only_prepare() const { return false; }
#if defined(INFINILM_V4_BLOCK_FP8)

    // Model-managed preparation runs on all rank owners after weights/cache
    // are ready. Return true when it owns graph preparation and dispatch.
    virtual bool prepare_graphs(global_state::ForwardContext &) { return false; }
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    // Stateful models can own their decode plans and retain their full write set.
    virtual bool owns_paged_decode_graph() const { return false; }
#endif

#if defined(INFINILM_V4_FULL_INT8)
    // Return the cache views overwritten by synthetic paged decode preparation.
    // The default layout stores separate key/value tensors in a 5D view.
    virtual std::vector<infinilm::runtime::Tensor> paged_prepare_write_views(
        const global_state::ForwardContext &forward_context,
        size_t prepare_blocks) const;

#endif
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;
    // Validation consumes worker-owned values; no implicit rank/config snapshot.
    std::unique_ptr<quantization::W4ModelPlan> validate_w4_weights(
        infinilm::runtime::Runtime &runtime, bool pre_transpose,
        const engine::distributed::RankInfo &rank,
        const std::string &ep_backend, size_t ep_size);
    // Narrow owner revocation hook; never release backing before worker drain.
    virtual void prepare_paged_owner(global_state::ForwardContext &) const {}
    virtual void finish_paged_owner(bool) const {}
    virtual void invalidate_paged_owner() const noexcept {}

protected:
    void reset_default_cache(const cache::CacheConfig *cache_config,
                             global_state::ForwardContext &forward_context,
                             backends::AttentionBackend attention_backend,
                             const engine::distributed::RankInfo &rank);
    std::vector<infinilm::runtime::Tensor> default_allocate_kv_cache_tensors(
        infinilm::runtime::Runtime &runtime,
        const engine::distributed::RankInfo &rank,
        const cache::CacheConfig *cache_config,
        const std::shared_ptr<infinilm::config::ModelConfig> &text_config,
        const backends::AttentionBackend &attention_backend);

    std::unique_ptr<cache::CacheConfig> cache_config_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;

private:
    static void process_weights_recursive_(infinilm::weights::ModelWeights *module, infinilm::runtime::Runtime &runtime, bool pre_transpose, std::unordered_set<const weights::ModelWeights *> &visited);
};
} // namespace infinilm
