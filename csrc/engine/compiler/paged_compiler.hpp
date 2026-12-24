#pragma once

#include "graph_compiler.hpp"

#include <cstddef>
#include <memory>
#include <unordered_map>

namespace infinilm::engine {
class PagedCompiler : public GraphCompiler {
public:
    PagedCompiler(const std::shared_ptr<InfinilmModel> &model, RankBarrier *barrier);

    void compile() override;

    Compiled get_compiled(const InfinilmModel::Input &input) override;

private:
    struct CoalescedMetaLayout {
        infinicore::Tensor dev_blob;
        std::shared_ptr<infinicore::Memory> host_staging;
        size_t total_bytes = 0;
        size_t off_input_ids = 0;
        size_t bytes_input_ids = 0;
        size_t off_position_ids = 0;
        size_t bytes_position_ids = 0;
        size_t off_total_seq_lens = 0;
        size_t bytes_total_seq_lens = 0;
        size_t off_slot_mapping = 0;
        size_t bytes_slot_mapping = 0;
        size_t off_block_tables = 0;
        size_t bytes_block_tables = 0;
        size_t off_mamba_init = 0;
        size_t bytes_mamba_init = 0;
        size_t off_mamba_final = 0;
        size_t bytes_mamba_final = 0;
        bool has_mamba = false;
    };

    std::vector<size_t> decode_batch_sizes_;

    infinicore::Tensor block_tables_holder_;

    struct CompiledResult {
        InfinilmModel::Input input;
        Compiled compiled;
        CoalescedMetaLayout meta;
    };

    std::unordered_map<
        size_t, // num_requests
        CompiledResult>
        compiled_map_decode_;
};
} // namespace infinilm::engine
