#pragma once
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#include <functional>
#include <map>
#include <memory>
#endif
#include <stdexcept>
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#include <utility>
#endif

#include "../engine/nsa_owner_input.hpp"
#include "../models/infinilm_model.hpp"

namespace infinilm::runtime {
class Runtime;
#if defined(INFINILM_V4_BLOCK_FP8)
}

namespace infinilm::cache {
class Cache;
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
}

namespace infinilm::engine {
class RankBarrier;
#endif
}

namespace infinilm::global_state {

// Proven once from host decode metadata before a static forward. The generic
// static attention path may only use one shared length/cache position when
// both properties hold; fused cache attention consumes the device row table.
struct StaticDecodeHostDescription {
    bool identity_rows{true};
    bool uniform_lengths{true};
};

// Validated once from CPU metadata before an eager rectangular prefill.  A
// single request may address one row of a larger physical static cache.
struct StaticPrefillHostDescription {
    size_t batch_size{};
    size_t query_length{};
    size_t cache_capacity{};
    size_t page_size{};
    size_t physical_row{}; // Used only when batch_size == 1.
    size_t past{};
    size_t total{};
#if defined(INFINILM_V4_BLOCK_FP8)
};

// Original metadata retained before device transfer for static models that
// manage per-request state on the host.
struct StaticHostInputs {
    std::optional<runtime::Tensor> position_ids, past_sequence_lengths,
        total_sequence_lengths, block_tables;
#endif
};

struct AttentionMetadata {
    bool diffusion_preview{false};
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
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    /// Device indices of each request's final prefill token.
    std::optional<infinilm::runtime::Tensor> last_token_ids;
    // Original paging metadata for CPU-side prefill planning.
    infinilm::runtime::Tensor host_input_offsets;
    infinilm::runtime::Tensor host_total_sequence_lengths;
#endif
    /// Maximum query length in the current batch.
    size_t max_query_length{0};
    /// Maximum total sequence length in the current batch.
    size_t max_sequence_length{0};
    /// Zero preserves the physical-table scheduling bound; nonzero is the
    /// validated per-forward decode planning upper bound in tokens.
    size_t logical_kv_upper_bound{0};
    /// Element 0 of past_sequence_lengths, snapshotted for static eager attention.
    std::optional<size_t> first_past_sequence_length;
    /// Element 0 of total_sequence_lengths, snapshotted for static eager attention.
    std::optional<size_t> first_total_sequence_length;
    /// Present only after one worker-side validation of static decode inputs.
    std::optional<StaticDecodeHostDescription> static_decode_host;
    // Compiler-only warmup probe; cleared before recording and restored with metadata.
    bool *static_decode_recordable = nullptr;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    bool masked_kv_slots = false;
    bool packed_mtp_draft = false;
    // All causal compressed keys fit in the indexer's top-k for this step.
    infinilm::runtime::Tensor exhaustive_indices;
#endif
    std::optional<StaticPrefillHostDescription> static_prefill_host;
#if defined(INFINILM_V4_BLOCK_FP8)
    std::optional<StaticHostInputs> static_host_inputs;
#elif defined(INFINILM_V4_DYNAMIC_OFFSET)
    // Exact compressed-output rows per ratio, set by the rank worker from
    // CPU past lengths. The vendor metadata op emits [-1,31] sentinel slots
    // for incomplete groups; scattering those corrupts shared cache memory.
    std::optional<size_t> compressed_rows_ratio4;
    std::optional<size_t> compressed_rows_ratio128;
#endif

    AttentionMetadata() = default;

    AttentionMetadata(std::optional<infinilm::runtime::Tensor> past_sequence_lengths,
                      std::optional<infinilm::runtime::Tensor> total_sequence_lengths,
                      std::optional<infinilm::runtime::Tensor> input_offsets,
                      std::optional<infinilm::runtime::Tensor> cu_seqlens,
                      std::optional<infinilm::runtime::Tensor> block_tables,
                      std::optional<infinilm::runtime::Tensor> slot_mapping,
                      size_t max_query_length = 0,
                      size_t max_sequence_length = 0,
                      size_t logical_kv_upper_bound = 0) : past_sequence_lengths(past_sequence_lengths),
                                                           total_sequence_lengths(total_sequence_lengths),
                                                           input_offsets(input_offsets),
                                                           cu_seqlens(cu_seqlens),
                                                           block_tables(block_tables),
                                                           slot_mapping(slot_mapping),
                                                           max_query_length(max_query_length),
                                                           max_sequence_length(max_sequence_length),
                                                           logical_kv_upper_bound(logical_kv_upper_bound) {}

    AttentionMetadata(const infinilm::InfinilmModel::Input &input) : AttentionMetadata(input.past_sequence_lengths,
                                                                                       input.total_sequence_lengths,
                                                                                       input.input_offsets,
                                                                                       input.cu_seqlens,
                                                                                       input.block_tables,
                                                                                       input.slot_mapping,
                                                                                       0,
                                                                                       0,
                                                                                       input.logical_kv_upper_bound) {}
};

struct MultiModalMetadata {
    std::optional<std::vector<size_t>> image_req_ids;
    // Flattened [start, end) token ranges in the current packed language sequence.
    std::optional<std::vector<size_t>> visual_token_ranges;
};

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
// Two positions per request must not reuse the one-token decode entry
// whose total token count happens to match.
inline constexpr size_t kDeepseekV4PackedVerifyQliKey = static_cast<size_t>(-1);

struct DeepseekV4QliMetadataState {
    infinilm::runtime::Tensor tensor;
    size_t query_length{};
    size_t last_key_length{SIZE_MAX};
    std::function<void(size_t)> refresh;
    bool pre_uploaded{false};
};

struct DeepseekV4SasMetadataState {
    infinilm::runtime::Tensor tensor;
    bool ready{false};
};

struct DeepseekV4CompressorMetadataState {
    infinilm::runtime::Tensor cos;
    infinilm::runtime::Tensor sin;
    infinilm::runtime::Tensor slots;
    bool ready{false};
};

struct DeepseekV4RopeState {
    // Stable [rows, 1, 1, rotary_dim] buffers rebound by graph replay.
    infinilm::runtime::Tensor cos;
    infinilm::runtime::Tensor sin;
    infinilm::runtime::Tensor inverse_sin;
    std::function<void(size_t)> refresh;
    // True when graph replay gathers rows from position_ids on device.
    bool device_gathered{false};
    bool gathered_this_forward{false};
};

#endif
struct MambaMetadata {
    /// Offsets of each request in a continous-batched sequence, of shape `[num_requests + 1]`.
    std::optional<infinilm::runtime::Tensor> input_offsets;
    /// State cache indices read at the start of each request forward.
    std::optional<infinilm::runtime::Tensor> init_state_indices;
    /// State cache indices written with the final state of each request forward.
    std::optional<infinilm::runtime::Tensor> final_state_indices;
};

struct ForwardContext {
    infinilm::runtime::Runtime &require_runtime() const {
        if (!runtime) {
            throw std::logic_error("ForwardContext requires its worker Runtime");
        }
        return *runtime;
    }
    // Worker-owned; the context is used only while that worker is alive.
    infinilm::runtime::Runtime *runtime{nullptr};
#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
    engine::RankBarrier *model_decode_barrier{nullptr};
    engine::RankBarrier *mtp_snapshot_barrier{nullptr};
    engine::RankBarrier *mtp_graph_barrier{nullptr};
    bool model_decode_greedy{false};
#endif
    std::shared_ptr<const engine::nsa::Proof> nsa_owner;
    // Dense NZ/packed layouts require contiguous FlashAttention prefill inputs.
    // Keep the layout policy explicit instead of inferring it from the device.
    bool pre_transpose{false};
    AttentionMetadata attn_metadata;
    MambaMetadata mamba_metadata;
    MultiModalMetadata mm_metadata;
#if defined(INFINILM_V4_BLOCK_FP8)
    // Cache extension owned by this worker context and released after drain.
    std::shared_ptr<cache::Cache> model_cache;
#endif
    bool diffusion_preview{false};
    size_t diffusion_block_size{32};
    bool diffusion_expert_budget{false};
    infinilm::runtime::Tensor diffusion_valid;
    infinilm::runtime::Tensor diffusion_live;
    std::vector<infinilm::runtime::Tensor> kv_cache_vec;
    // Optional exponent bytes per cache layer for exclusive Mars decode pages.
    std::vector<infinilm::runtime::Tensor> mars_kv_tags;
    std::vector<infinilm::runtime::Tensor> conv_state_vec;
    std::vector<infinilm::runtime::Tensor> ssm_state_vec;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    std::map<size_t, std::shared_ptr<DeepseekV4QliMetadataState>> deepseek_v4_qli_metadata;
    std::map<size_t, std::shared_ptr<DeepseekV4SasMetadataState>> deepseek_v4_sas_metadata;
    std::map<size_t, std::shared_ptr<DeepseekV4CompressorMetadataState>>
        deepseek_v4_compressor_metadata;
    std::map<std::pair<size_t, size_t>,
             std::shared_ptr<DeepseekV4RopeState>>
        deepseek_v4_rope;
#endif
};

} // namespace infinilm::global_state
