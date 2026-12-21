#pragma once
#include "rank_executor.hpp"
#include "rank_group.hpp"

namespace infinilm::v2::engine {
// Each address space owns its own table snapshot. Repeated versions refer
// to the same Tensor so RankTicket can reuse the resident device table.
class RankInputs {
public:
    RankExecutor::Input materialize(StepPlan plan);

private:
    runtime::Tensor cached_table_;
    uint64_t table_version_{};
};
} // namespace infinilm::v2::engine
