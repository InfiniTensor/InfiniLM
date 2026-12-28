#pragma once

#include "schedule_batch.hpp"
#include <stdexcept>

namespace infinilm::v2 {

struct ReplicaBatch {
    ScheduleBatch batch;
    std::vector<size_t> original_rows;
};

// The scratch page is not exposed to the allocator. Distinct slots keep
// dummy KV writes disjoint. Only original_rows are returned to the scheduler.
inline void pad_replica_decode(ReplicaBatch &part, size_t rows, int32_t scratch_page) {
    auto &batch = part.batch;
    if (batch.has_prefill() || rows < batch.requests.size()) {
        throw std::logic_error("invalid EP decode padding");
    }
    if (rows == batch.requests.size()) {
        return;
    }
    auto dummy = std::make_shared<RequestState>();
    dummy->block_table = {scratch_page};
    dummy->generated_token_ids = {0};
    const size_t padding = rows - batch.requests.size();
    for (size_t n = 1; n <= padding; ++n) {
        batch.requests.push_back(dummy);
        batch.ends.push_back(n);
    }
    batch.num_decode_requests = batch.input_token_count = rows;
}

// Preserve decode-before-prefill order within each replica.
inline std::vector<ReplicaBatch> split_replicas(const ScheduleBatch &global, size_t replicas) {
    if (!replicas || global.empty() || global.provisional || global.ends.size() != global.requests.size()) {
        throw std::invalid_argument("invalid V2 replica batch");
    }
    std::vector<ReplicaBatch> parts(replicas);
    for (size_t row = 0; row < global.requests.size(); ++row) {
        const auto &request = global.requests[row];
        auto &part = parts.at(request->replica);
        auto &local = part.batch;
        const bool decode = row < global.num_decode_requests;
        local.requests.push_back(request);
        local.ends.push_back(global.ends[row]);
        local.num_decode_requests += decode;
        local.input_token_count += decode ? 1 : global.ends[row] - request->num_computed_tokens;
        part.original_rows.push_back(row);
    }
    return parts;
}

} // namespace infinilm::v2
