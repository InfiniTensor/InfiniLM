#pragma once

#include "../../backends/attention_backends.hpp"
#include "graph_compiler.hpp"
#include "paged_decode_bucket.hpp"

#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace infinilm::engine {

// Preparation policy belongs to the worker, not to the calling thread's TLS.
// It is fixed for a compiler's lifetime; topology/cache changes rebuild it.
struct PagedGraphConfig {
    backends::AttentionBackend attention_backend;
    int tp_size;
    int tp_rank;
    int pp_size; // Explicit caller topology; no default or TLS inference.

    void validate() const {
        if (tp_size <= 0 || tp_rank < 0 || tp_rank >= tp_size || pp_size <= 0) {
            throw std::invalid_argument("invalid paged graph TP topology");
        }
    }
};

// Shared table-layout policy for eager and compiled decode.
FinitePagedDecodeProfile make_finite_paged_decode_profile(
    const cache::PagedKVCacheConfig &paged_config,
    const config::ModelConfig *model_config,
    bool ordinary_kv_prepare,
    infinilm::runtime::Device::Type device_type,
    const PagedGraphConfig &graph_config);

// Narrow decode tables are selected from actual sequence lengths.
bool uses_short_decode_graph(
    const cache::PagedKVCacheConfig &paged_config,
    const config::ModelConfig *model_config,
    infinilm::runtime::Device::Type device_type,
    const PagedGraphConfig &graph_config);

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
// The packed draft reuses the target's two-query sliding-window metadata.
bool supports_packed_v4_draft(const config::ModelConfig &config);

struct VerifyStaging;

#endif
class PagedCompiler : public GraphCompiler {
public:
    PagedCompiler(const std::shared_ptr<InfinilmModel> &model,
                  RankBarrier *barrier,
                  infinilm::runtime::Runtime &runtime,
                  infinilm::global_state::ForwardContext &forward_context,
                  PagedGraphConfig graph_config);

    void compile() override;

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    Compiled get_compiled(
        const InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &host_input_offsets = {},
        InfinilmModel::Input *captured_inputs = nullptr) override;
#else
    Compiled get_compiled(const InfinilmModel::Input &input) override;
#endif

private:
    const PagedGraphConfig graph_config_;
    std::vector<size_t> decode_batch_sizes_;

    infinilm::runtime::Tensor block_tables_holder_;
    infinilm::runtime::Tensor short_block_tables_holder_;
#if defined(WITH_MARS) && !defined(INFINILM_V4_DYNAMIC_OFFSET)
    std::shared_ptr<infinilm::runtime::Memory> mars_upload_;
#endif
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    infinilm::runtime::Tensor ratio4_block_tables_holder_;
    infinilm::runtime::Tensor ratio128_block_tables_holder_;
    infinilm::runtime::Tensor state4_block_tables_holder_;
    infinilm::runtime::Tensor state128_block_tables_holder_;
#endif

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    // Captured graph inputs are refreshed on every replay.
#endif
    struct CompiledResult {
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        // Captured graph inputs are refreshed on every replay.
#endif
        InfinilmModel::Input input;
        Compiled compiled;
        std::shared_ptr<std::vector<int32_t>> host_sequence_lengths;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        std::shared_ptr<global_state::DeepseekV4QliMetadataState> packed_qli;
        infinilm::runtime::Tensor exhaustive_indices;
#endif
    };

    std::optional<CompiledResult> compiled_short_decode_b1_;
    std::map<
        std::pair<size_t, size_t>, // (num_requests, logical KV bound; 0=legacy full width)
        CompiledResult>
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        compiled_map_decode_, compiled_map_draft_, compiled_map_selected_draft_, compiled_map_packed_draft_, compiled_map_verify_;
    // Drain the upload event and retire pinned inputs before destroying
    // graphs that own the destination tensors and communication resources.
    std::shared_ptr<VerifyStaging> verify_input_staging_;
#else
        compiled_map_decode_, compiled_map_verify_;
#endif
};
} // namespace infinilm::engine
