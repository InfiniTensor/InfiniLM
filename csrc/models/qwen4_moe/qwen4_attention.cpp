#include "qwen4_attention.hpp"
#include "../../layers/attention/backends/flash_attn.hpp"
#include "execution/submit.hpp"
#include <base/qsa_select_paged_tokens.h>
#include <base/qsa_sparse_paged_attention.h>
namespace infinilm::models::qwen4_moe {
using infinilm::runtime::DataType;
using infinilm::runtime::Tensor;

Qwen4Attention::Qwen4Attention(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> config, size_t layer, const engine::distributed::RankInfo &rank, ::infinilm::backends::AttentionBackend backend) : Qwen35Attention(runtime, config, layer, rank, backend) {
    if (!config->get_or<int>("indexer_n_heads", 0)) {
        return;
    }
    auto dtype = config->get_dtype();
    const auto &rope = config->get_config_json()["rope_parameters"];
    if (config->get<int>("indexer_n_heads") != 4 || config->get<int>("indexer_kv_heads") != 1 || config->get<int>("indexer_head_dim") != 128 || config->get<int>("indexer_budget") != 2048 || config->get<int>("indexer_compress_ratio") != 4 || dtype != DataType::kBFloat16 || head_dim_ != 256 || num_attention_heads_ != 8 * num_key_value_heads_ || rotary_dim_ != 64 || !rope["mrope_interleaved"].get<bool>() || rope["mrope_section"].get<std::vector<int>>() != std::vector<int>{11, 11, 10}) {
        throw std::invalid_argument("Unsupported Qwen4 sparse attention configuration");
    }
    eps_ = config->get<double>("rms_norm_eps");
    theta_ = rope["rope_theta"].get<double>();
    projection_ = bind_child("indexer.index_qk_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden_size_, 640, false, dtype));
    query_norm_ = bind_child("indexer.q_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, 128, eps_, dtype));
    key_norm_ = bind_child("indexer.k_layernorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, 128, eps_, dtype));
}

Tensor Qwen4Attention::attend_paged(const infinilm::runtime::Tensor &positions, const infinilm::runtime::Tensor &hidden,
                                    infinilm::runtime::Tensor &q, infinilm::runtime::Tensor &k, infinilm::runtime::Tensor &v,
                                    infinilm::global_state::ForwardContext &context) const {
    if (!projection_) {
        return Qwen35Attention::attend_paged(positions, hidden, q, k, v, context);
    }
    auto &rt = context.require_runtime();
    auto &meta = context.attn_metadata;
    auto &kv = context.kv_cache_vec.at(layer_idx_);
    auto &aux = context.paged_aux_cache.at(layer_idx_);
    auto &table = meta.block_tables.value();
    size_t n = q->size(0);
    size_t capacity = table->size(1) * kv->size(2);
    // Graphs must plan for every length admitted by the bucket, even if
    // warmup itself uses a single token.
    size_t bound = meta.logical_kv_upper_bound ? meta.logical_kv_upper_bound : capacity;
    if (n != meta.total_sequence_lengths.value()->size(0) && meta.max_sequence_length) {
        bound = meta.max_sequence_length;
    }
    bool dense = bound < 2052;
    auto x = hidden;
    auto projection = projection_->forward(rt, x)->view({n, 640});
    auto scores = Tensor::empty(rt, {n, dense ? 1 : bound / 4}, DataType::kFloat32);
    auto indices = Tensor::empty(rt, {n, 514}, DataType::kInt32);
    using Indexer = infini::ops::QsaSelectPagedTokens;
    infinilm::execution::submit<Indexer>(rt, Indexer::DefaultConfig(rt.device().type()), projection, query_norm_->weight(), key_norm_->weight(), positions, meta.total_sequence_lengths.value(), meta.input_offsets.value(), table, meta.slot_mapping.value(), eps_, theta_, dense, aux, scores, indices);
    if (dense) {
        return Qwen35Attention::attend_paged(positions, hidden, q, k, v, context);
    }
    layers::attention::backends::FlashAttentionImpl::do_kv_cache_update(k, v, kv, meta.slot_mapping.value(), rt);
    size_t splits = n <= 8 ? 64 : 8;
    auto partial = Tensor::empty(rt, {n * num_attention_heads_, splits, 258}, DataType::kFloat32);
    auto out = Tensor::empty(rt, q->shape(), q->dtype());
    using Attention = infini::ops::QsaSparsePagedAttention;
    infinilm::execution::submit<Attention>(rt, Attention::DefaultConfig(rt.device().type()), q->contiguous(rt), kv, indices, partial, out);
    return out->view({1, n, num_attention_heads_ * head_dim_});
}
} // namespace infinilm::models::qwen4_moe
