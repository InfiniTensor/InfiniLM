#pragma once
#include "../../weights/weights.hpp"
#include "../sampling/types.hpp"
#include "expert_parallel.hpp"

#include "../../backends/attention_backends.hpp"
#include "../../cache/cache.hpp"
#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../models/model_factory.hpp"
#include "engine/compiler/graph_compiler.hpp"
#include "engine/compiler/paged_decode_bucket.hpp"
#include "engine/distributed/distributed.hpp"
#include "engine/nsa_owner_input.hpp"
#include "engine/rank_barrier.hpp"
#include "engine/static_decode_metadata.hpp"
#include "graph/capture_plan.hpp"

#include <cstdint>
#include <exception>
#include <functional>
#include <random>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace infinilm::v2 {
struct ExecutionTicket;
class RankGraphRunner;
} // namespace infinilm::v2
namespace infinilm::v2::engine {
namespace distributed = ::infinilm::engine::distributed;
namespace nsa = ::infinilm::engine::nsa;
using ::infinilm::engine::FinitePagedDecodeProfile;
using ::infinilm::engine::GraphCompiler;
using ::infinilm::engine::RankBarrier;
using ::infinilm::engine::StaticDecodeMetadata;

using ForwardContext = infinilm::global_state::ForwardContext;

// Rank-local state and synchronous execution. Only its owner calls GPU operations.
// This class has no command queue or dependency on the worker launch topology.
class RankExecutor {
public:
    struct Input {
        /// Token IDs tensor of shape `[batch, seq_len]`.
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
        /// Slot ids for each token `[seq]`. Used for paged cache.
        std::optional<infinilm::runtime::Tensor> slot_mapping;
        /// Mamba state cache indices read at the start of each request forward.
        std::optional<infinilm::runtime::Tensor> mamba_init_state_indices;
        /// Mamba state cache indices written with the final state of each request forward.
        std::optional<infinilm::runtime::Tensor> mamba_final_state_indices;
        /// Image pixel values for multi-modal models.
        std::optional<std::vector<infinilm::runtime::Tensor>> pixel_values;
        /// Image placeholder bounds for MiniCPM-V style replacement.
        std::optional<std::vector<infinilm::runtime::Tensor>> image_bound;
        /// Target patch sizes for each image (MiniCPM-V).
        std::optional<std::vector<infinilm::runtime::Tensor>> tgt_sizes;
        /// Qwen-style image grids. Vector of tensors shape: [3] with temporal, height, width.
        std::optional<std::vector<infinilm::runtime::Tensor>> image_grid_thw;
        /// req_id for each pixel_values among a batch
        std::optional<std::vector<size_t>> image_req_ids;
        /// Flattened [start, end) visual token ranges in the packed language sequence.
        std::optional<std::vector<size_t>> visual_token_ranges;
        /// Target model hidden states for draft/MTP models.
        std::optional<infinilm::runtime::Tensor> target_hidden_states;
        /// Sample logits at every packed input position instead of one token per request.
        bool sample_all_positions{false};

        float temperature{1};

        int top_k{50};

        float top_p{1};

        // Optional request-owned draws, one per sampled request. Direct engine
        // callers may omit this while the legacy API is being retired.
        std::optional<std::vector<float>> random_values;

        // Sampling parameters in request order. The scalar fields above remain
        // the direct-engine default when this optional batch input is absent.
        std::optional<std::vector<SamplingRow>> sampling_rows;

        std::optional<nsa::Snapshot> nsa_owner_snapshot;
        std::shared_ptr<v2::ExecutionTicket> v2_ticket;
        std::vector<size_t> replica_tokens;
        bool global_has_prefill = false;

        infinilm::InfinilmModel::Input to_model_input(
            infinilm::runtime::Device device,
            ForwardContext &forward_context,
            bool snapshot_static_sequence_lengths = false,
            bool preserve_target_hidden_device = false,
            size_t logical_kv_upper_bound = 0,
            std::shared_ptr<const nsa::Proof> nsa_owner = {}, const runtime::Tensor &previous_ids = {}, size_t tp_rank = 0) const;
    };

    struct Output {
        infinilm::runtime::Tensor output_ids;
        infinilm::runtime::Tensor logits;
        infinilm::runtime::Tensor hidden_states;
        // Present only after this forward actually submitted the selected plan.
        std::optional<infinilm::execution::graph::Graph::ExecutionReport> graph_execution;
        const char *eager_reason = "graphs_disabled";
        std::vector<TokenScore> scores{};
    };

    RankExecutor(std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config,
                 const distributed::RankInfo &rank_info,
                 const cache::CacheConfig *cache_config,
                 RankBarrier *barrier,
                 bool enable_graph_compiling,
                 backends::AttentionBackend attention_backend,
                 std::uint64_t nsa_pool_epoch = 0, GraphCaptureOptions graphs = {}, std::optional<ExpertParallel> experts = std::nullopt);

    ~RankExecutor();
    void initialize();
    void shutdown();
    void on_failure(std::exception_ptr error) noexcept;
    void load_param(const std::string &name, const runtime::Tensor &value);
    void load_params(const std::unordered_map<std::string, runtime::Tensor> &params, bool strict);
    void preprocess();
    enum class WeightPhase { Validate,
                             Prepare,
                             Commit };
    void finalize_w4(WeightPhase phase);
    void run(const Input &input);
    void compile(const std::function<bool(bool)> &process_vote = {});
    void reset_cache(const cache::CacheConfig *config, std::uint64_t epoch);

    const distributed::RankInfo &rank() const { return rank_info_; }
    std::uint64_t pool_epoch() const { return nsa_pool_epoch_; }
    bool undrained() const { return nsa_terminal_undrained_; }
    size_t kv_page_budget(double fraction) const;
    Output output() const { return output_; }
    auto state_dict() const { return model_->state_dict(); }
    auto state_dict_keys() const { return model_->state_dict_keys(); }
    auto state_required_keys() const { return model_->state_required_keys(); }
    auto kv_cache() const { return forward_context_.kv_cache_vec; }
    size_t decode_bucket(size_t rows) const;

private:
    void refresh_finite_paged_decode_profile();
    bool drain_nsa_owner_noexcept() noexcept;
    // Worker properties
    std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    engine::distributed::RankInfo rank_info_;
    std::optional<ExpertParallel> experts_;
    // Created on the worker thread and retained until its model and plans die.
    std::shared_ptr<infinilm::runtime::Runtime> runtime_;
    ForwardContext forward_context_;
    std::uint64_t nsa_run_serial_{0};
    std::uint64_t nsa_pool_epoch_{0};
    // CPU validity revocation never clears this backing retirement obligation.
    bool nsa_drain_required_{false}, nsa_terminal_undrained_{false};
    std::shared_ptr<InfinilmModel> model_;
    // Declared after model/runtime; retained owners retire before those members.
    std::unique_ptr<quantization::W4ModelPlan> w4_plan_;
    std::shared_ptr<cache::Cache> cache_;

    // Backends
    backends::AttentionBackend attention_backend_;

    // Graph Compiling
    bool enable_graph_compiling_;
    GraphCaptureOptions graphs_;
    size_t initial_free_bytes_{}, loaded_free_bytes_{}, kv_page_bytes_{};
    bool reserve_scratch_page() const { return graphs_.padded_full || (experts_ && enable_graph_compiling_); }
    std::unique_ptr<RankGraphRunner> graph_runner_;
    StaticDecodeMetadata static_decode_metadata_;
    // Worker-owned cache configuration; refreshed only after model/cache creation.
    std::optional<FinitePagedDecodeProfile> finite_paged_decode_profile_;

    std::unique_ptr<cache::CacheConfig> pending_cache_config_;
    Output output_;
    runtime::Tensor previous_v2_ids_;
    std::mt19937 rng_;
    RankBarrier *barrier_;
};
} // namespace infinilm::v2::engine
