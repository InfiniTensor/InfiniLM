#pragma once

#include "deepseek_v4_decoderLayer.hpp"

#include "../infinilm_model.hpp"
#include "infinicore/nn/embedding.hpp"
#include "infinicore/nn/rmsnorm.hpp"

#include <cstdint>
#include <vector>

namespace infinilm::models::deepseek_v4 {

class DeepseekV4ForCausalLM : public infinilm::InfinilmModel {
public:
    DeepseekV4ForCausalLM(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                          const infinicore::Device &device);

    Output forward(const Input &input) const override;
    void reset_cache(const cache::CacheConfig *cache_config) override;
    bool try_load_parameter(const std::string &name, const infinicore::Tensor &param) override;

private:
    INFINICORE_NN_MODULE(infinicore::nn::Embedding, embed);
    INFINICORE_NN_MODULE(infinicore::nn::RMSNorm, norm);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, head);
    INFINICORE_NN_PARAMETER(hc_head_fn);
    INFINICORE_NN_PARAMETER(hc_head_base);
    INFINICORE_NN_PARAMETER(hc_head_scale);
    std::vector<int> dspark_target_layers_;
    int dspark_block_size_{0};
    int64_t dspark_noise_token_{0};
    size_t num_slots_{1};
    size_t slot_cap_{0};
    mutable std::vector<int32_t> slot_owner_block0_;
    mutable std::vector<uint64_t> slot_last_used_;
    mutable uint64_t slot_tick_{0};
    std::vector<std::shared_ptr<DeepseekV4DecoderLayer>> layers_;
    std::vector<std::shared_ptr<DeepseekV4DecoderLayer>> mtp_;

    std::vector<size_t> resolve_slots(const Input &input, size_t num_requests) const;
};

std::shared_ptr<infinilm::config::ModelConfig>
create_deepseek_v4_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::deepseek_v4
