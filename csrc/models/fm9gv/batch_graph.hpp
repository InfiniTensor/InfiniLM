#pragma once
#include "engine/compiler/paged_plan.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::fm9gv {
// This graph belongs to one InferEngine rank. Its buffers never cross ranks.
struct BatchGraph {
    virtual ~BatchGraph() = default;
    virtual void reset_cache() = 0;
    virtual InfinilmModel::Output forward(runtime::Runtime &rt, const InfinilmModel::Input &input, size_t blocks) = 0;
    virtual std::unique_ptr<engine::PagedPlan> prepare(runtime::Runtime &runtime, int batch, size_t blocks) = 0;
};
std::shared_ptr<BatchGraph> make_batch_graph(const std::string &weights,
                                             const std::vector<float> &factors);
} // namespace infinilm::models::fm9gv
