#pragma once

#include "request_state.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::v2 {

struct ScheduleBatch {
    std::vector<std::shared_ptr<RequestState>> requests;
    std::vector<std::size_t> ends;
    std::size_t cached_tokens{0};
    std::size_t num_decode_requests{0};
    std::size_t input_token_count{0};
    // The preceding result had not yet committed when this decode was submitted.
    bool provisional{false};

    bool empty() const { return requests.empty(); }
    bool has_prefill() const { return requests.size() != num_decode_requests; }
};

} // namespace infinilm::v2
