#pragma once

#include "../../engine/infer_engine.hpp"
#include "../scheduler/schedule_batch.hpp"

#include <cstddef>
#include <tuple>

namespace infinilm::v2 {

class BatchInputBuilder {
public:
    struct PageSnapshot {
        using Row = std::tuple<std::uint64_t, std::uint64_t, std::size_t>;
        std::vector<Row> rows;
        runtime::Tensor table;
    };
    static engine::InferEngine::Input build(const ScheduleBatch &batch, std::size_t block_size, PageSnapshot *snapshot = nullptr);
};

} // namespace infinilm::v2
