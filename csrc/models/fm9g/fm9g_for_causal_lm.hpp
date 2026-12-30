#pragma once

#include "../../layers/common_modules.hpp"
#include "../../layers/quantization/mars_blocked_linear.hpp"
#include <cmath>
#include <exception>
#include <memory>

namespace infinilm::models::fm9g {

// FM9GAttention: extends shared Attention, sets MuP alpha on o_proj
class FM9GAttention : public infinilm::layers::attention::Attention {
public:
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
    bool blocked() const { return attention_backend_ == backends::AttentionBackend::FLASH_ATTN && qkv_proj_->weight()->ndim() == 5; }
    runtime::Tensor normalized(const runtime::Tensor &positions, const runtime::Tensor &x, const runtime::Tensor &r, const layers::RMSNorm &norm, global_state::ForwardContext &context) const {
        auto qkv = quantization::MarsBlockedLinear::project(*context.runtime, x, qkv_proj_->weight(), r, norm.weight(), norm.eps());
        return forward_paged_(positions, x, context, qkv);
    }
#endif
    FM9GAttention(infinilm::runtime::Runtime &runtime,
                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                  size_t layer_idx,
                  const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend,
                  const layers::moe::EPConfig &ep_config)
        : Attention(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_output = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                o_proj_->set_alpha(scale_output);
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

// FM9GMLP: extends shared MLP, sets MuP alpha on down_proj
class FM9GMLP : public infinilm::layers::mlp::MLP {
public:
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
    bool blocked() const { return gate_up_proj_->weight()->ndim() == 5 && down_proj_->weight()->ndim() == 5; }
    runtime::Tensor normalized(runtime::Runtime &rt, const runtime::Tensor &x, const runtime::Tensor &r, const layers::RMSNorm &norm) const {
#ifdef INFINIOPS_MARS_TILED_SWIGLU
        if ((x->size(1) == 4 || x->size(1) == 16) && gate_up_proj_->weight()->size(4) == 7) {
            auto tiles = quantization::MarsBlockedLinear::gate_swiglu(rt, x, gate_up_proj_->weight(), r, norm.weight(), norm.eps());
            return down_proj_->forward(rt, tiles);
        }
#endif
        auto gate_up = quantization::MarsBlockedLinear::project(rt, x, gate_up_proj_->weight(), r, norm.weight(), norm.eps());
        // The down projection consumes the packed gate and up rows directly.
        return down_proj_->forward(rt, gate_up);
    }
#endif
    FM9GMLP(infinilm::runtime::Runtime &runtime,
            std::shared_ptr<infinilm::config::ModelConfig> model_config,
            size_t layer_idx,
            const engine::distributed::RankInfo &rank_info,
            backends::AttentionBackend attention_backend,
            const layers::moe::EPConfig &ep_config)
        : MLP(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config) {
        try {
            float scale_depth = model_config->get_or<float>("scale_depth", 1.0f);
            if (scale_depth != 1.0f) {
                size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
                float scale_down = scale_depth / std::sqrt(static_cast<float>(num_hidden_layers));
                down_proj_->set_alpha(scale_down);
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

using FM9GBaseDecoder = infinilm::layers::causal_lm_templates::TextDecoderLayer<FM9GAttention, FM9GMLP>;
#ifdef INFINILM_HAS_BLOCKED_BF16_LINEAR
class FM9GDecoderLayer final : public FM9GBaseDecoder {
public:
    using FM9GBaseDecoder::FM9GBaseDecoder;
    std::tuple<runtime::Tensor, runtime::Tensor> forward(const runtime::Tensor &positions, runtime::Tensor &x, runtime::Tensor &residual, global_state::ForwardContext &context) {
        if (!context.runtime || !residual || !x || x->ndim() != 3 || x->size(0) != 1 || x->size(1) > 16 || !x->is_contiguous() || !residual->is_contiguous() || !self_attn_->blocked() || !mlp_->blocked()) {
            return FM9GBaseDecoder::forward(positions, x, residual, context);
        }
        x = self_attn_->normalized(positions, x, residual, *input_layernorm_, context);
        x = mlp_->normalized(*context.runtime, x, residual, *post_attention_layernorm_);
        return {x, residual};
    }
};
#else
using FM9GDecoderLayer = FM9GBaseDecoder;
#endif

using FM9GModel = infinilm::layers::causal_lm_templates::TextModel<FM9GDecoderLayer, true>;

// FM9GForCausalLM: extends TextCausalLM, sets MuP alpha on lm_head
class FM9GForCausalLM : public infinilm::layers::causal_lm_templates::TextCausalLM<FM9GModel> {
public:
    FM9GForCausalLM(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config)
        : TextCausalLM<FM9GModel>(runtime, model_config, rank_info, attention_backend, ep_config) {
        try {
            if (model_config->get_config_json().contains("dim_model_base")) {
                float dim_model_base = model_config->get<float>("dim_model_base");
                size_t hidden_size = model_config->get<size_t>("hidden_size");
                float scale_lm_head = dim_model_base / static_cast<float>(hidden_size);
                if (this->lm_head_) {
                    this->lm_head_->set_alpha(scale_lm_head);
                }
            }
        } catch (...) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
    }
};

} // namespace infinilm::models::fm9g

namespace infinilm::models::fm9g {

std::shared_ptr<infinilm::config::ModelConfig> create_fm9g_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::fm9g
