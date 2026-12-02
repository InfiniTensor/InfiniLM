#include "gemma4_attention.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../models/models_registry.hpp"
#include "../../utils.hpp"
#include <cmath>
#include <exception>
#include <tuple>

namespace infinilm::models::gemma4_unified {

Gemma4Attention::Gemma4Attention(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<config::ModelConfig> model_config,
                                 size_t layer_idx,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend,
                                 const layers::moe::EPConfig & /*ep_config*/) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        Gemma4TextConfig cfg(model_config);
        layer_idx_ = layer_idx;
        hidden_size_ = cfg.hidden_size();
        const auto geom = cfg.geometry(layer_idx);
        head_dim_ = geom.head_dim;
        sliding_ = geom.sliding;
        k_eq_v_ = geom.k_eq_v;
        num_attention_heads_ = cfg.num_heads() / static_cast<size_t>(rank_info.tp_size);
        num_key_value_heads_ = geom.num_kv_heads < static_cast<size_t>(rank_info.tp_size)
                                 ? 1
                                 : geom.num_kv_heads / static_cast<size_t>(rank_info.tp_size);
        const size_t q_dim = num_attention_heads_ * head_dim_;
        const size_t kv_dim = num_key_value_heads_ * head_dim_;
        const auto dtype = model_config->get_dtype();
        const double eps = cfg.rms_norm_eps();
        device_ = runtime.device();
        attention_backend_ = attention_backend;

        auto quantization = model_config->get_quantization_method();
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight w) {
            this->bind_weight(n, std::move(w));
        };
        // Full/k_eq_v layers have no v_proj: v_dim=0 and empty v name makes
        // QKVParallelLinear register only q_proj and k_proj.
        qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, q_dim, kv_dim, k_eq_v_ ? 0 : kv_dim,
            num_attention_heads_, num_key_value_heads_, k_eq_v_ ? 0 : num_key_value_heads_,
            false, false, false,
            "q_proj", "k_proj", k_eq_v_ ? std::string{} : std::string{"v_proj"},
            register_fn, quantization, dtype, rank_info);

        o_proj_ = this->bind_child(
            "o_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, q_dim, hidden_size_, quantization, false, dtype,
                rank_info.tp_rank, rank_info.tp_size, rank_info.comm));

        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, eps, dtype));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, eps, dtype));

        // RoPE: sliding = default theta 1e4 full rotation;
        //       full = proportional theta 1e6 with partial_rotary_factor 0.25.
        // The framework RoPE supports partial rotation via rotary_dim; the
        // "proportional" interpolation is applied by scaling position ids,
        // which the framework config's rope scaling hook handles when present.
        const size_t rotary_dim = static_cast<size_t>(
            std::ceil(static_cast<double>(head_dim_) * cfg.partial_rotary_factor(layer_idx)));
        rotary_emb_ = std::make_shared<infinilm::layers::RoPE>(
            runtime, head_dim_, rotary_dim,
            model_config->get<size_t>("max_position_embeddings"),
            cfg.rope_theta(layer_idx),
            infinilm::layers::RoPE::Algo::GPT_NEOX,
            dtype, device_);

        // HF attention scaling is 1.0 (NOT 1/sqrt(head_dim)).
        const float scaling = 1.0f;
        // sliding layers get a window_size of 1024; full layers use -1.
        std::vector<int64_t> window = sliding_
                                        ? std::vector<int64_t>{static_cast<int64_t>(cfg.sliding_window()),
                                                               static_cast<int64_t>(cfg.sliding_window())}
                                        : std::vector<int64_t>{-1, -1};
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, scaling, num_key_value_heads_,
            layer_idx_, infinilm::runtime::Tensor(), infinilm::runtime::Tensor(),
            attention_backend_, model_config->get_kv_quant_scheme(), window);

        if (device_.type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("Gemma4Attention forward requires an explicit Runtime");
    }
    auto &runtime = *forward_context.runtime;
    const auto shape = hidden_states->shape();
    const size_t batch = shape[0], seq = shape[1];
    const size_t tokens = batch * seq;

    auto hidden_mutable = hidden_states;
    auto [q, k, v] = qkv_proj_->forward_split(runtime, hidden_mutable);
    // k_eq_v: v from QKV is empty; reuse k as v (matches HF).
    if (k_eq_v_) {
        v = k;
    }

    q = q_norm_->forward(runtime, q->view({tokens, num_attention_heads_, head_dim_}));
    k = k_norm_->forward(runtime, k->view({tokens, num_key_value_heads_, head_dim_}));

    auto q_reshaped = q->view({batch, seq, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({batch, seq, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({batch, seq, num_key_value_heads_, head_dim_});

    infinilm::runtime::Tensor pos_ids = positions;
    const auto pos_shape = positions->shape();
    if (pos_shape.size() == 2) {
        pos_ids = positions->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        if (batch != 1) {
            throw std::runtime_error("Gemma4Attention: 1-D positions need batch=1");
        }
        pos_ids = positions->contiguous(runtime)->view({1, seq});
    } else {
        throw std::runtime_error("Gemma4Attention: unexpected position_ids shape");
    }
    rotary_emb_->forward(runtime, q_reshaped, pos_ids, true);
    rotary_emb_->forward(runtime, k_reshaped, pos_ids, true);

    auto attn_out = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
    return o_proj_->forward(runtime, attn_out);
}

} // namespace infinilm::models::gemma4_unified
