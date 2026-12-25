#pragma once

#include "graph_compiler.hpp"

namespace infinilm::engine {

// Some layouts (e.g. compressed MLA) require opaque storage. The compiler
// owns one plan per shape, including both stages and the cache they share.
struct PagedPlan {
    virtual ~PagedPlan() = default;
    // Check the host snapshot before reading offsets or acquiring a cache.
    static size_t validate_input(const InfinilmModel::Input &input, size_t num_blocks);
    virtual GraphCompiler::Compiled bind(const InfinilmModel::Input &input) = 0;
};

struct PagedPlanProvider {
    virtual ~PagedPlanProvider() = default;
    virtual std::unique_ptr<PagedPlan> prepare_paged_plan(runtime::Runtime &runtime, size_t batch) const = 0;
};

} // namespace infinilm::engine
