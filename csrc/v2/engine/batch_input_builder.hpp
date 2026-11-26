#pragma once

#include "../../engine/infer_engine.hpp"
#include "../scheduler/schedule_batch.hpp"

#include <cstddef>

namespace infinilm::v2 {

class BatchInputBuilder {
public:
    static engine::InferEngine::Input build(const ScheduleBatch &batch, std::size_t block_size);
};

} // namespace infinilm::v2
