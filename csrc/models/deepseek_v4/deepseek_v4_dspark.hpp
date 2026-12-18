#pragma once

#include "runtime/tensor.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace infinilm {
using DSparkRows = std::vector<std::vector<int64_t>>;
using DSparkWeights = std::unordered_map<std::string, runtime::Tensor>;

struct DSparkRequest {
    bool active = false;
    bool graph = false;
    int budget = 0;
    DSparkRows prompts;
    std::shared_ptr<const std::vector<DSparkWeights>> shards;
    std::vector<size_t> keep;
    bool streaming = true;
};
} // namespace infinilm
