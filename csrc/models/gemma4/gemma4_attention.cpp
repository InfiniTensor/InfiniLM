#include "gemma4_attention.hpp"
#include "../../layers/linear/dense.hpp"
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
        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype);
        this->bind_child("q_norm", q_norm_);
        o_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, num_attention_heads_ * head_dim_, hidden_size_, bias, dtype);
        this->bind_child("o_proj", o_proj_);

        if (!is_kv_shared_ && has_v_proj_) {
            auto register_fn = [this](const std::string &name, infinilm::weights::Weight param) {
                this->bind_weight(name, std::move(param));
            };
            auto no_quant = std::make_shared<infinilm::quantization::NoneQuantization>(nullptr);
            qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size_, head_dim_, num_attention_heads_, num_key_value_heads_,
                "q_proj", "k_proj", "v_proj", register_fn, no_quant, bias, dtype, rank_info);
            k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype);
            this->bind_child("k_norm", k_norm_);
        } else {
            q_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size_, num_attention_heads_ * head_dim_, bias, dtype);
            this->bind_child("q_proj", q_proj_);
            if (!is_kv_shared_) {
                k_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                    runtime, hidden_size_, num_key_value_heads_ * head_dim_, bias, dtype);
                this->bind_child("k_proj", k_proj_);
                k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype);
                this->bind_child("k_norm", k_norm_);
            }
        }

        if (!is_kv_shared_) {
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

void Gemma4Attention::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    if (is_kv_shared_ || qkv_proj_ || qk_weight_ || pre_transpose || !q_proj_ || !k_proj_) {
        return;
    }
    if (q_proj_->has_bias() || k_proj_->has_bias()) {
        return;
    }
    auto qw = q_proj_->weight();
    auto kw = k_proj_->weight();
    if (!qw || !kw || qw->ndim() != 2 || kw->ndim() != 2 || qw->size(1) != kw->size(1)
        || qw->dtype() != kw->dtype() || qw->device() != kw->device()) {
        return;
    }
    const size_t q_out = qw->size(0);
    const size_t k_out = kw->size(0);
    const size_t in_dim = qw->size(1);
    auto merged = infinilm::runtime::Tensor::empty_parameter(
        runtime, {q_out + k_out, in_dim}, qw->dtype());
    merged->narrow({{0, 0, q_out}})->copy_from(runtime, qw);
    merged->narrow({{0, q_out, k_out}})->copy_from(runtime, kw);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    qk_weight_ = std::move(merged);
    child_weights_.erase("q_proj");
    child_weights_.erase("k_proj");
    q_proj_.reset();
    k_proj_.reset();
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
    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor k_heads;
    infinilm::runtime::Tensor v_heads;
    if (!is_kv_shared_) {
        infinilm::runtime::Tensor q_3d;
        infinilm::runtime::Tensor k_3d;
        infinilm::runtime::Tensor v_3d;
        if (qkv_proj_) {
            auto [q_slice, k_slice, v_slice] = qkv_proj_->forward_split(runtime, x);
            const auto tok_stride = q_slice->stride(1);
            const auto hd_stride = static_cast<ptrdiff_t>(head_dim_);
            q_3d = q_slice->as_strided({tokens, num_attention_heads_, head_dim_},
                                       {tok_stride, hd_stride, 1});
            k_3d = k_slice->as_strided({tokens, num_key_value_heads_, head_dim_},
                                       {tok_stride, hd_stride, 1});
            v_3d = v_slice->as_strided({tokens, num_key_value_heads_, head_dim_},
                                       {tok_stride, hd_stride, 1});
        } else if (qk_weight_) {
            auto qk = infinilm::layers::linear::dense_projection(
                runtime, x, qk_weight_,
                std::optional<infinilm::runtime::Tensor>{}, 1.0f,
                std::optional<infinilm::runtime::DataType>{}, false,
                infinilm::runtime::Tensor{});
            const size_t q_dim = num_attention_heads_ * head_dim_;
            const size_t k_dim = num_key_value_heads_ * head_dim_;
            const auto tok_stride = qk->stride(1);
            const auto hd_stride = static_cast<ptrdiff_t>(head_dim_);
            auto q_slice = qk->narrow({{2, 0, q_dim}});
            auto k_slice = qk->narrow({{2, q_dim, k_dim}});
            q_3d = q_slice->as_strided({tokens, num_attention_heads_, head_dim_},
                                       {tok_stride, hd_stride, 1});
            k_3d = k_slice->as_strided({tokens, num_key_value_heads_, head_dim_},
                                       {tok_stride, hd_stride, 1});
            v_3d = k_3d;
        } else {
            auto q_raw = q_proj_->forward(runtime, x);
            auto k = k_proj_->forward(runtime, x);
            q_3d = q_raw->view({tokens, num_attention_heads_, head_dim_});
            k_3d = k->view({tokens, num_key_value_heads_, head_dim_});
            v_3d = k_3d;
        }
        auto [q_normed, k_normed] = gemma4_fused_qk_rms_norm(
            runtime, q_3d, k_3d, q_norm_->weight(), k_norm_->weight(),
            static_cast<float>(rms_norm_eps_));
        q = q_normed;
        k_heads = k_normed;
        // Rotate Q and K in a single fused RoPE launch (both in place).
        rotary_emb_->forward(runtime, q, k_heads, q, k_heads, pos);

        v_heads = gemma4_rms_norm_3d(runtime, v_3d, v_norm_weight_, static_cast<float>(rms_norm_eps_));
        if (has_kv_consumers_ && forward_context.attn_metadata.prefill_all_past_zero) {
            last_key_ = k_heads;
            last_value_ = v_heads;
        } else {
            last_key_ = {};
            last_value_ = {};
        }
    } else {
        auto q_raw = q_proj_->forward(runtime, x);
        auto q_flat = q_raw->view({tokens * num_attention_heads_, head_dim_});
        q = gemma4_rms_norm_raw(runtime, q_flat, q_norm_->weight(), static_cast<float>(rms_norm_eps_))
                ->view({tokens, num_attention_heads_, head_dim_});
        rotary_emb_->forward(runtime, q, pos, true);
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

    const infinilm::runtime::Tensor *prefill_key = nullptr;
    const infinilm::runtime::Tensor *prefill_value = nullptr;
    if (is_kv_shared_ && attention_backend_ == backends::AttentionBackend::PAGED_ATTN && kv_producer_ != nullptr) {
        const auto &producer_key = kv_producer_->last_key();
        const auto &producer_value = kv_producer_->last_value();
        if (producer_key && producer_value) {
            prefill_key = &producer_key;
            prefill_value = &producer_value;
        }
    }

    infinilm::runtime::Tensor attn_output;
    try {
        attn_output = attn_->forward(
            q_attn, k_attn, v_attn, forward_context, !is_kv_shared_,
            prefill_key, prefill_value);
    } catch (const std::exception &e) {
        throw std::runtime_error("Gemma4 layer " + std::to_string(layer_idx_) + " attention failed: " + e.what());
    }
    return o_proj_->forward(runtime, attn_output);
}

} // namespace infinilm::models::gemma4
