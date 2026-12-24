#pragma once

#include "../../backends/attention_backends.hpp"
#include "graph_compiler.hpp"
#include "paged_decode_bucket.hpp"

#include <cstdint>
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

class PagedCompiler : public GraphCompiler {
public:
    PagedCompiler(const std::shared_ptr<InfinilmModel> &model,
                  RankBarrier *barrier,
                  infinilm::runtime::Runtime &runtime,
                  infinilm::global_state::ForwardContext &forward_context,
                  PagedGraphConfig graph_config);

    void compile() override;

    Compiled get_compiled(const InfinilmModel::Input &input) override;

private:
    const PagedGraphConfig graph_config_;
    std::vector<size_t> decode_batch_sizes_;

    infinilm::runtime::Tensor block_tables_holder_;
    infinilm::runtime::Tensor short_block_tables_holder_;

    struct CompiledResult {
        InfinilmModel::Input input;
        Compiled compiled;
        std::shared_ptr<std::vector<int32_t>> host_sequence_lengths;
        // Optional 3-element int64 device buffer packing [input_ids, position_ids, slot_mapping]
        // for b=1 single-axis decode so all 3 upload in a single 24-byte async H2D DMA.
        infinilm::runtime::Tensor packed_i64_dev;
        std::shared_ptr<infinilm::runtime::Memory> pinned_packed_i64;
        // Reusable pinned-host staging buffers for async H2D uploads and
        // host-side caches to skip unchanged metadata transfers.
        std::shared_ptr<infinilm::runtime::Memory> pinned_input_ids;
        std::shared_ptr<infinilm::runtime::Memory> pinned_position_ids;
        std::shared_ptr<infinilm::runtime::Memory> pinned_total_seq_lens;
        std::shared_ptr<infinilm::runtime::Memory> pinned_slot_mapping;
        std::shared_ptr<infinilm::runtime::Memory> pinned_input_offsets;
        std::shared_ptr<infinilm::runtime::Memory> pinned_cu_seqlens;
        std::vector<uint8_t> cached_input_offsets;
        std::vector<uint8_t> cached_cu_seqlens;
    };

    std::shared_ptr<infinilm::runtime::Memory> pinned_block_tables_;
    const void *cached_bt_dev_ptr_{nullptr};
    size_t cached_bt_total_bytes_{0};
    size_t cached_bt_rows_{0};
    size_t cached_bt_active_cols_{0};
    std::vector<int32_t> cached_bt_values_;

    std::optional<CompiledResult> compiled_short_decode_b1_;
    std::map<
        std::pair<size_t, size_t>, // (num_requests, logical KV bound; 0=legacy full width)
        CompiledResult>
        compiled_map_decode_;
};
} // namespace infinilm::engine
