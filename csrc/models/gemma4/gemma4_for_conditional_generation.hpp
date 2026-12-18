#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../models/infinilm_model.hpp"
#include "gemma4_text.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4ForCausalLM : public infinilm::InfinilmModel {
public:
    Gemma4ForCausalLM(infinilm::runtime::Runtime &runtime,
                      std::shared_ptr<infinilm::config::ModelConfig> model_config,
                      const engine::distributed::RankInfo &rank_info,
                      backends::AttentionBackend attention_backend,
                      const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     infinilm::global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) override;

    bool supports_kv_only_prepare() const override {
        return model_ && !model_->uses_moe();
    }

private:
    std::shared_ptr<Gemma4TextModel> model_;
    infinilm::runtime::Tensor last_token_shift_;
    double final_logit_softcapping_{0.0};
};

} // namespace infinilm::models::gemma4
