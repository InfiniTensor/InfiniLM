#pragma once
#include "../weights/weights.hpp"

#include "../backends/attention_backends.hpp"
#include "../cache/cache.hpp"
#include "../config/model_config.hpp"
#include "../global_state/global_state.hpp"
#include "../models/model_factory.hpp"
#include "compiler/graph_compiler.hpp"
#include "compiler/paged_decode_bucket.hpp"
#include "distributed/distributed.hpp"
#include "nsa_owner_input.hpp"
#include "rank_barrier.hpp"
#include "static_decode_metadata.hpp"

#include <any>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#include <utility>
#endif
#include <vector>

#if defined(INFINILM_V4_DSPARK)
#include "models/deepseek_v4/deepseek_v4_dspark.hpp"
#endif
namespace infinilm::engine {

using ForwardContext = infinilm::global_state::ForwardContext;

class RankWorker {
    enum class Command {
        INIT,
        LOAD,
        LOAD_BATCH,
        PREPROCESS,
        VALIDATE_W4,
        PREPARE_W4,
        COMMIT_W4,
        RUN,
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        CLONE_V4_CACHE_PAGES,
#endif
        RESET_CACHE,
        COPY_MAMBA_STATE,
        COMPILE,
        STOP
    };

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
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        std::optional<infinilm::runtime::Tensor> ratio4_block_tables;
        // Table signatures are not needed by the stable replay path.
        std::optional<infinilm::runtime::Tensor> ratio128_block_tables;
        std::optional<infinilm::runtime::Tensor> state4_block_tables;
        std::optional<infinilm::runtime::Tensor> state128_block_tables;
#endif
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
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        /// Run the checkpoint MTP layer on this forward's hidden states with the
        /// just-sampled tokens and return the greedy draft in Output::draft_ids.
        bool fuse_mtp_draft{false};
        std::optional<std::vector<int64_t>> mtp_prefill_next_tokens;
        /// After sampling, write the MTP KV for this forward's positions by
        /// running the MTP layer on the shifted sampled tokens.
        bool fuse_mtp_refresh{false};
        /// Verify one pending token per request and run the next greedy draft
        /// in the same rank submission with device-resident sampled IDs.
        bool fuse_packed_mtp_proposal{false};
        /// Single-token draft rows bound to the same speculative reservation.
        std::shared_ptr<const Input> packed_proposal_input;
#endif

        float temperature{1};

        int top_k{50};

        float top_p{1};

        // Optional request-owned draws, one per sampled request. Direct engine
        // callers may omit this while the legacy API is being retired.
        std::optional<std::vector<float>> random_values;

        // Sampling parameters in request order. The scalar fields above remain
        // the direct-engine default when this optional batch input is absent.
        std::optional<std::vector<std::tuple<float, float, int>>> sampling_rows;

        std::optional<nsa::Snapshot> nsa_owner_snapshot;
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        bool return_draft_hidden_states{false};
        bool rollback_v4_cache{false};
        std::optional<std::vector<infinilm::runtime::Tensor>> target_hidden_states_by_rank;
        std::optional<std::vector<std::vector<infinilm::runtime::Tensor>>> target_hidden_segments_by_rank;
        // Populated by InferEngine for a single worker, in packed request order.
        std::vector<infinilm::runtime::Tensor> target_hidden_segments;
        bool mtp_draft_cache_only{false};
        bool mtp_eager_c3_draft_repair_cache_only{false};
        bool mtp_cpu_metadata_shadow{false};
        bool mtp_shared_compression_plan{false};
        bool mtp_scratch_step{false};
        bool mtp_last_logits{false};
        // Token-only callers need logits only at the sampled positions.
        bool sampled_logits_only{false};
        bool mtp_graph_direct_commit{false};
        bool mtp_share_flashmla_schedule{false};
        bool mtp_graph_fresh_prefill{false};
        bool mtp_graph_draft_seed{false};
        bool mtp_eager_packed_direct_commit{false};
        // Resolved once by InferEngine for the whole dispatch, not a public input.
        InfinilmModel::EagerPackedTargetModes mtp_eager_target_modes{};
#endif

#if defined(INFINILM_V4_BLOCK_FP8)
        std::optional<InfinilmModel::SpeculativeRound> speculative_round;

#endif
        bool diffusion_preview{false};
        bool diffusion_expert_budget{false};

        infinilm::InfinilmModel::Input to_model_input(
            infinilm::runtime::Device device,
            ForwardContext &forward_context,
            bool snapshot_static_sequence_lengths = false,
            bool preserve_target_hidden_device = false,
            size_t logical_kv_upper_bound = 0,
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
            std::shared_ptr<const nsa::Proof> nsa_owner = {},
            bool retain_host_graph_inputs = false) const;
#else
            std::shared_ptr<const nsa::Proof> nsa_owner = {}) const;
#endif
#if defined(INFINILM_V4_DSPARK)
        DSparkRequest dspark;
#endif
    };

    struct Output {
        infinilm::runtime::Tensor output_ids;
        infinilm::runtime::Tensor logits;
        infinilm::runtime::Tensor hidden_states;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        infinilm::runtime::Tensor draft_ids;
#endif
        // Present only after this forward actually submitted the selected plan.
        std::optional<infinilm::execution::graph::Graph::ExecutionReport> graph_execution;
        const char *eager_reason = "graphs_disabled";
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        // One target token plus the optional bonus, decided by the device.
        std::vector<int32_t> mtp_valid_counts{};
#endif
#if defined(INFINILM_V4_BLOCK_FP8)
        InfinilmModel::SpeculativeCounts speculative_counts;
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        std::vector<infinilm::runtime::Tensor> hidden_states_by_rank;
        bool mtp_draft_cache_only_used{false};
        bool mtp_cpu_metadata_shadow_used{false};
        bool mtp_shared_compression_plan_used{false};
        bool mtp_last_logits_used{false};
        std::vector<infinilm::execution::graph::Graph::ExecutionReport> mtp_graph_direct_rank_reports;
        std::optional<InfinilmModel::EagerPackedTargetModes> mtp_eager_target_receipt{};
        infinilm::runtime::Tensor mtp_prefill_seeds{};
        std::vector<infinilm::runtime::Tensor> mtp_prefill_seeds_by_rank{};
#endif
#if defined(INFINILM_V4_DSPARK)
        DSparkRows dspark_rows;
#endif
    };

    RankWorker(std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config,
               const distributed::RankInfo &rank_info,
               const cache::CacheConfig *cache_config,
               RankBarrier *barrier,
               bool enable_graph_compiling,
               backends::AttentionBackend attention_backend,
               std::uint64_t nsa_pool_epoch = 0);

    void wait_for_init();

    ~RankWorker();

    // Submit a parameter load job and wait until the load completes on the worker thread.
    void load_param(const std::string &name,
                    const infinilm::runtime::Tensor &param);

    void load_params(const std::unordered_map<std::string, infinilm::runtime::Tensor> &params, bool strict = true);

    void process_weights_after_loading();
    void validate_w4_weights();
    void prepare_w4_weights();
    void commit_w4_weights();

    // return the parameters (i.e. weights and biases).
    std::unordered_map<std::string, infinilm::weights::Weight> state_dict();

    std::vector<std::string> state_dict_keys();
    std::vector<std::string> state_required_keys();

    // Submit a run (forward + sampling) job.
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    void run(const Input &args, std::shared_ptr<const DeepSeekV4HostBatch> v4_host_batch = {});

    void clone_v4_cache_pages(std::shared_ptr<const std::vector<std::pair<size_t, size_t>>> copies);
#else
    void run(const Input &args);
#endif

    // Reset the internal cache with a new configuration
    void reset_cache(const cache::CacheConfig *new_config, std::uint64_t nsa_pool_epoch = 0);
    std::uint64_t get_nsa_pool_epoch();

    std::vector<infinilm::runtime::Tensor> get_kv_cache();

    /// Copy one state pool row on every layer between two rows of the pool.
    /// Used by the mamba snapshot pool to save/restore recurrent state
    /// snapshots at block boundaries; each rank copies its own shard on its
    /// own device.
    void copy_mamba_state(size_t src_row, size_t dst_row);

    // Compile the model graph if enabled.
    void compile();

    // Wait until run job completes. The result can be retrieved with get_output().
    void wait();

    // Request worker shutdown and join the thread.
    void close();
    void request_stop() noexcept;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    void hold_graphs_for_shutdown() noexcept;
    bool wait_for_shutdown_drain() noexcept;
    void release_shutdown_hold() noexcept;
#endif
    void join() noexcept;

    // Thread-safe accessor for last output produced by RUN.
    Output get_output();

    std::string info() const;

private:
    void thread_loop();
    void submit_w4_phase(Command command);
    void fail(const char *operation, std::exception_ptr error) noexcept;
    void refresh_finite_paged_decode_profile();
    bool drain_nsa_owner_noexcept() noexcept;

private:
    // Worker properties
    std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    engine::distributed::RankInfo rank_info_;
    // Created on the worker thread and retained until its model and plans die.
    std::shared_ptr<infinilm::runtime::Runtime> runtime_;
    ForwardContext forward_context_;
    std::uint64_t nsa_run_serial_{0};
    std::uint64_t nsa_pool_epoch_{0}, pending_nsa_pool_epoch_{0};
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
    std::unique_ptr<GraphCompiler> compiler_;
    StaticDecodeMetadata static_decode_metadata_;
    // Worker-owned cache configuration; refreshed only after model/cache creation.
    std::optional<FinitePagedDecodeProfile> finite_paged_decode_profile_;

    // Command for the pending job (protected by mutex_)
    Command job_cmd_;

    // State flags (protected by mutex_)
    bool has_job_ = false;  // a job is pending
    bool job_done_ = false; // last job completed
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    bool hold_shutdown_graphs_ = false;
    bool shutdown_drained_ = false;
#endif
    bool should_exit_ = false;   // request to stop
    bool init_done_ = false;     // initialization finished
    std::exception_ptr failure_; // first worker failure, protected by mutex_

    // Task payloads (protected by mutex)
    std::string pending_param_name_;
    infinilm::runtime::Tensor pending_param_;
    std::unordered_map<std::string, infinilm::runtime::Tensor> pending_params_;
    bool pending_params_strict_ = true;
    Input pending_args_;
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    std::shared_ptr<const DeepSeekV4HostBatch> pending_v4_host_batch_;
    std::shared_ptr<const std::vector<std::pair<size_t, size_t>>> pending_v4_page_copies_;
#endif
    std::unique_ptr<cache::CacheConfig> pending_cache_config_;
    std::pair<size_t, size_t> pending_mamba_copy_;

    // Output (protected by mutex)
    Output output_;

    // Thread sync
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable cv_;

    // Random
    std::mt19937 rng_;

    RankBarrier *barrier_;
};

} // namespace infinilm::engine
