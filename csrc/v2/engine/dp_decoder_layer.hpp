#pragma once

#include "expert_parallel.hpp"
#include "layers/causal_lm_templates/text_decoder_layer.hpp"

namespace infinilm::v2 {

// DP attention -> replicated expert input -> DP attention. Attention exposes
// both its normal TP result and its unreduced row-parallel projection. MoE
// accepts [1, tokens, hidden] and returns the same layout after EP combine.
template <class Attention, class MoE>
class DpDecoderLayer : public layers::causal_lm_templates::TextDecoderLayer<Attention, MoE> {
    using Base = layers::causal_lm_templates::TextDecoderLayer<Attention, MoE>;
    using Tensor = runtime::Tensor;

    Tensor exchange_and_run(runtime::Runtime &rt, Tensor x, Tensor &residual) const {
        // Resolve the current context on every call: capture owns a distinct
        // communicator and sparse-prefill can switch strategies between steps.
        const auto &ep = *active_experts;
        if (ep.use_sum_len()) {
            auto sum = ep.sum_len(rt, x, residual);
            x = this->post_attention_layernorm_->forward(rt, sum);
        } else {
            if (!ep.idle()) {
                this->post_attention_layernorm_->forward_inplace(rt, x, residual);
            }
            if (ep.use_sparse()) {
                return this->mlp_->forward(rt, x);
            }
            x = ep.gather(rt, x ? x->view({ep.tokens.at(ep.replica), ep.hidden_size}) : Tensor{});
        }
        const auto rows = x->size(0);
        auto result = this->mlp_->forward(rt, x->view({1, rows, ep.hidden_size}));
        auto local = ep.local_rows(result->view({rows, ep.hidden_size}));
        return local ? local->view({1, local->size(0), ep.hidden_size}) : Tensor{};
    }

public:
    DpDecoderLayer(runtime::Runtime &rt, std::shared_ptr<config::ModelConfig> cfg, size_t layer,
                   const ::infinilm::engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                   const layers::moe::EPConfig &placement)
        : Base(rt, cfg, layer, rank, backend, placement) {
        auto idle = [this](runtime::Runtime &owner) {
            Tensor residual;
            exchange_and_run(owner, {}, residual);
        };
        if (!active_experts || !active_experts->idle_layers.emplace(layer, idle).second) {
            throw std::logic_error("missing or duplicate DP layer context");
        }
    }

    void forward(const Tensor &positions, Tensor &hidden, Tensor &residual, global_state::ForwardContext &ctx) {
        auto &rt = ctx.require_runtime();
        this->input_layernorm_->forward_inplace(rt, hidden, residual);
        auto projected = active_experts->use_sum_len()
                           ? this->self_attn_->forward_partial(positions, hidden, ctx)
                           : this->self_attn_->forward(positions, hidden, ctx);
        hidden = exchange_and_run(rt, projected, residual);
    }
};

} // namespace infinilm::v2
