#pragma once

#include "../infinilm_model.hpp"

namespace infinilm::models::deepseek_v4 {

void validate_layout(const nlohmann::json &config);

// Keep original checkpoint keys and packed tensor shapes in local_weights_.
class Weights : public InfinilmModel {
public:
    Weights(runtime::Runtime &runtime, const nlohmann::json &config,
            const engine::distributed::RankInfo &rank);
};

} // namespace infinilm::models::deepseek_v4
