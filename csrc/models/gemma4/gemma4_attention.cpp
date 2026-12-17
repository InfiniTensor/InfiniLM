#include "gemma4_attention.hpp"
#include "../../models/models_registry.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "gemma4_ops.hpp"
#include <base/fill.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {
namespace {

class Gemma4ProportionalRopeScaling final : public infinilm::layers::RopeScalingConfig {
public:
    explicit Gemma4ProportionalRopeScaling(size_t rotated_pairs) : rotated_pairs_(rotated_pairs) {}

    float get_freq_scale(size_t, size_t dim_idx, float) const override {
        return dim_idx < rotated_pairs_ ? 1.0f : 0.0f;
    }

private:
    size_t rotated_pairs_;
};

std::shared_ptr<infinilm::layers::RoPE> make_gemma4_rope(
    infinilm::runtime::Runtime &runtime,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    const Gemma4Spec &spec,
    const Gemma4LayerSpec &layer,
    size_t layer_idx) {
    const auto &json = model_config->get_config_json();
    double theta = 10000.0;
    size_t rotary_dim = layer.head_dim;
    std::shared_ptr<infinilm::layers::RopeScalingConfig> scaling;
    if (json.contains("rope_parameters") && json.at("rope_parameters").is_object()
        && json.at("rope_parameters").contains(layer.layer_type)) {
        const auto &params = json.at("rope_parameters").at(layer.layer_type);
        if (!params.is_object()) {
            throw std::invalid_argument("Gemma4 rope_parameters entry for layer " + std::to_string(layer_idx) + " must be an object");
        }
        theta = params.value("rope_theta", theta);
        const std::string type = params.value("rope_type", std::string{"default"});
        if (type == "default") {
            scaling = nullptr;
        } else if (type == "proportional") {
            const double factor = params.value("partial_rotary_factor", 1.0);
            if (!std::isfinite(factor) || factor <= 0.0 || factor > 1.0) {
                throw std::invalid_argument("Gemma4 partial_rotary_factor must be in (0, 1]");
            }
            const double rotated = factor * static_cast<double>(layer.head_dim) / 2.0;
            const auto rotated_pairs = static_cast<size_t>(std::floor(rotated));
            if (rotated_pairs > layer.head_dim / 2) {
                throw std::invalid_argument("Gemma4 proportional RoPE exceeds head dimension");
            }
            // Only cache the rotated prefix; RoPE::forward leaves the remaining
            // head dimensions untouched when rotary_dim < head_dim.
            rotary_dim = std::max<size_t>(2, rotated_pairs * 2);
            scaling = std::make_shared<Gemma4ProportionalRopeScaling>(rotated_pairs);
        } else {
            throw std::invalid_argument("Gemma4 unsupported rope_type '" + type + "' for layer " + std::to_string(layer_idx));
        }
    }
    if (!std::isfinite(theta) || theta <= 0.0) {
        throw std::invalid_argument("Gemma4 rope_theta must be finite and positive");
    }
    return infinilm::layers::rotary_embedding::get_rope(
        runtime, model_config,
        layer.head_dim, rotary_dim,
        spec.max_position_embeddings, theta,
        infinilm::layers::RoPE::Algo::GPT_NEOX,
        model_config->get_dtype(), runtime.device(), scaling);
}


} // namespace

Gemma4Attention::Gemma4Attention(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const Gemma4LayerSpec &layer_spec,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config)
    : layer_idx_(layer_idx),
      attention_backend_(attention_backend) {
    (void)ep_config;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument("Gemma4 initial adaptation supports single-device tp=1, pp=1");
    }
    const Gemma4Spec spec = parse_gemma4_spec(*model_config);
    if (layer_idx >= spec.layers.size()) {
        throw std::out_of_range("Gemma4 attention layer index out of range");
    }
    device_ = runtime.device();
    hidden_size_ = spec.hidden_size;
    num_attention_heads_ = spec.num_attention_heads;
    num_key_value_heads_ = layer_spec.num_kv_heads;
    head_dim_ = layer_spec.head_dim;
    rms_norm_eps_ = spec.rms_norm_eps;
    is_sliding_ = layer_spec.layer_type == "sliding_attention";
    is_kv_shared_ = layer_spec.kv_shared;
    has_v_proj_ = layer_spec.has_v_proj;
    sliding_window_ = spec.sliding_window;
    const auto dtype = model_config->get_dtype();
    const bool bias = spec.attention_bias;

    try {
        q_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size_, num_attention_heads_ * head_dim_, bias, dtype);
        this->bind_child("q_proj", q_proj_);
        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype);
        this->bind_child("q_norm", q_norm_);
        o_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, num_attention_heads_ * head_dim_, hidden_size_, bias, dtype);
        this->bind_child("o_proj", o_proj_);

        if (!is_kv_shared_) {
            k_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size_, num_key_value_heads_ * head_dim_, bias, dtype);
            this->bind_child("k_proj", k_proj_);
            k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype);
            this->bind_child("k_norm", k_norm_);
            if (has_v_proj_) {
                v_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, hidden_size_, num_key_value_heads_ * head_dim_, bias, dtype);
                this->bind_child("v_proj", v_proj_);
            }
            v_norm_weight_ = infinilm::runtime::Tensor::empty(runtime, {head_dim_}, dtype);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
                v_norm_weight_, 1.0, v_norm_weight_);
        }

        rotary_emb_ = make_gemma4_rope(runtime, model_config, spec, layer_spec, layer_idx);

        if (model_config->get_kv_quant_scheme() != infinilm::quantization::KVQuantAlgo::NONE) {
            throw std::invalid_argument("Gemma4 initial attention does not support KV cache quantization");
        }
        std::vector<int64_t> window = is_sliding_
                                          ? std::vector<int64_t>{static_cast<int64_t>(sliding_window_) - 1, 0}
                                          : std::vector<int64_t>{-1, -1};
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, 1.0f, num_key_value_heads_, layer_idx_,
            infinilm::runtime::Tensor{}, infinilm::runtime::Tensor{},
            attention_backend_, model_config->get_kv_quant_scheme(), window);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.device() != device_ || hidden_states->device() != device_ || positions->device() != device_) {
        throw std::invalid_argument("Gemma4 attention tensors belong to another device");
    }
    const auto shape = hidden_states->shape();
    if (shape.size() != 3 || shape.back() != hidden_size_) {
        throw std::invalid_argument("Gemma4 attention expects [batch, seq, hidden] hidden states");
    }
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    const size_t tokens = batch * seq;
    const bool is_static = attention_backend_ == backends::AttentionBackend::STATIC_ATTN;
    if (!is_static && batch != 1) {
        throw std::invalid_argument("Gemma4 paged/flash attention expects batch=1 packed tokens");
    }

    auto pos = positions->contiguous(runtime);
    if (pos->ndim() == 2) {
        if (pos->size(0) != batch || pos->size(1) != seq) {
            throw std::invalid_argument("Gemma4 position_ids shape does not match hidden states");
        }
        pos = pos->view({tokens});
    } else if (pos->ndim() != 1 || pos->size(0) != tokens) {
        throw std::invalid_argument("Gemma4 position_ids must be [seq] or [batch, seq]");
    }
    if (pos->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument("Gemma4 requires int64 position_ids");
    }

    auto x = hidden_states->contiguous(runtime);
    auto q = q_proj_->forward(runtime, x);
    auto q_flat = q->view({tokens * num_attention_heads_, head_dim_});
    q = gemma4_rms_norm_raw(runtime, q_flat, q_norm_->weight(), static_cast<float>(rms_norm_eps_))
            ->view({tokens, num_attention_heads_, head_dim_});
    rotary_emb_->forward(runtime, q, pos, true);

    infinilm::runtime::Tensor k_heads;
    infinilm::runtime::Tensor v_heads;
    if (!is_kv_shared_) {
        auto k = k_proj_->forward(runtime, x);
        auto k_view = k->view({tokens * num_key_value_heads_, head_dim_});
        k_heads = gemma4_rms_norm_raw(runtime, k_view, k_norm_->weight(), static_cast<float>(rms_norm_eps_))
                      ->view({tokens, num_key_value_heads_, head_dim_});
        rotary_emb_->forward(runtime, k_heads, pos, true);

        infinilm::runtime::Tensor raw_v;
        if (has_v_proj_) {
            raw_v = v_proj_->forward(runtime, x);
        } else {
            raw_v = k;
        }
        auto v_flat = raw_v->view({tokens * num_key_value_heads_, head_dim_});
        v_heads = gemma4_rms_norm_raw(runtime, v_flat, v_norm_weight_, static_cast<float>(rms_norm_eps_))
                      ->view({tokens, num_key_value_heads_, head_dim_});
    }

    infinilm::runtime::Tensor q_attn = q;
    infinilm::runtime::Tensor k_attn = k_heads;
    infinilm::runtime::Tensor v_attn = v_heads;
    if (is_static) {
        q_attn = q->view({batch, seq, num_attention_heads_, head_dim_});
        if (!is_kv_shared_) {
            k_attn = k_heads->view({batch, seq, num_key_value_heads_, head_dim_});
            v_attn = v_heads->view({batch, seq, num_key_value_heads_, head_dim_});
        }
    }

    infinilm::runtime::Tensor attn_output;
    try {
        attn_output = attn_->forward(
            q_attn, k_attn, v_attn, forward_context, !is_kv_shared_);
    } catch (const std::exception &e) {
        throw std::runtime_error("Gemma4 layer " + std::to_string(layer_idx_) + " attention failed: " + e.what());
    }
    return o_proj_->forward(runtime, attn_output);
}

} // namespace infinilm::models::gemma4
