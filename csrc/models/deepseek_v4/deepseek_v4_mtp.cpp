#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_mtp.hpp"
#include "deepseek_v4_ops.hpp"

#include <algorithm>

namespace infinilm::models::deepseek_v4 {
DeepseekV4MTP::DeepseekV4MTP(Runtime &runtime, const config::ModelConfig &config,
                             const Tensor &embed, const Tensor &head,
                             const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep)
    : DeepseekV4DecoderLayer(runtime, config, config.get<size_t>("num_hidden_layers"), rank, ep),
      norm_eps_(config.get<double>("rms_norm_eps")), hc_eps_(config.get<double>("hc_eps")) {
    const auto hidden = config.get<size_t>("hidden_size");
    const auto bf16 = DataType::kBFloat16;
    const auto quant = config.get_quantization_method();
    // Base stores identical payloads under these MTP and backbone names.
    embed_ = bind_weight("emb.tok_emb.weight", weights::Weight(embed));
    head_ = bind_weight("head.weight", weights::Weight(head, 0, rank.tp_rank, rank.tp_size));
    e_proj_ = bind_child("e_proj", std::make_shared<nn::BaseLinear>(runtime, hidden, hidden, quant, false, bf16));
    h_proj_ = bind_child("h_proj", std::make_shared<nn::BaseLinear>(runtime, hidden, hidden, quant, false, bf16));
    enorm_ = bind_weight("enorm.weight", weights::Weight(runtime, {hidden}, bf16));
    hnorm_ = bind_weight("hnorm.weight", weights::Weight(runtime, {hidden}, bf16));
    norm_ = bind_weight("norm.weight", weights::Weight(runtime, {hidden}, bf16));
    hc_fn_ = bind_weight("hc_head_fn", weights::Weight(runtime, {4, 4 * hidden}, DataType::kFloat32));
    hc_scale_ = bind_weight("hc_head_scale", weights::Weight(runtime, {1}, DataType::kFloat32));
    hc_base_ = bind_weight("hc_head_base", weights::Weight(runtime, {4}, DataType::kFloat32));
}

InfinilmModel::Output DeepseekV4MTP::forward(Runtime &runtime, const Tensor &ids, const Tensor &hidden,
                                             const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4Cache *> &states,
                                             const Tensor &query_positions, const Tensor &table,
                                             bool sample_all_positions, bool return_all_hidden_states, MlaSchedules &schedules,
                                             DecodeGraphPlan *plan) const {
    const auto batch = ids->size(0), tokens = ids->size(1), dim = embed_->size(1), rows = batch * tokens;
    if (hidden->shape() != runtime::Shape{batch, tokens, 4, dim} || hidden->dtype() != DataType::kBFloat16
        || hidden->device() != runtime.device()) {
        throw std::invalid_argument("DeepSeek V4 MTP requires BF16 target hidden states [batch, tokens, 4, hidden_size]");
    }
    const auto type = runtime.device().type();
    auto x = Tensor::empty(runtime, {rows, 4, dim}, DataType::kBFloat16);
    constexpr size_t chunk_size = 8192;
    for (size_t offset = 0; offset < rows; offset += chunk_size) {
        const auto count = std::min(chunk_size, rows - offset);
        auto embedded = Tensor::empty(runtime, {count, dim}, DataType::kBFloat16);
        execution::submit<infini::ops::Embedding>(runtime, infini::ops::Embedding::DefaultConfig(type),
                                                  ids->view({rows})->narrow({{0, offset, count}}), embed_, embedded);
        auto e = norm(runtime, embedded, enorm_, norm_eps_);
        auto h = norm(runtime, hidden->view({rows, 4, dim})->narrow({{0, offset, count}}), hnorm_, norm_eps_);
        auto projected_e = e_proj_->forward(runtime, e);
        auto projected_h = h_proj_->forward(runtime, h);
        execution::submit<infini::ops::Add>(runtime, infini::ops::Add::DefaultConfig(type),
                                            projected_e->view({count, 1, dim}), projected_h, x->narrow({{0, offset, count}}));
    }
    std::vector<cache::DeepseekV4LayerState *> layer_states;
    std::vector<Tensor> positions;
    for (auto state : states) {
        layer_states.push_back(&state->mtp);
        positions.push_back(state->positions);
    }
    x = DeepseekV4DecoderLayer::forward(runtime, x, ids->view({rows}), starts, layer_states, positions, query_positions, table, schedules, plan);
    auto hidden_states = x->view({batch, tokens, 4, dim});
    const auto count = sample_all_positions ? tokens : 1;
    if (!sample_all_positions) {
        x = hidden_states->narrow({{1, tokens - 1, 1}})->contiguous(runtime)->view({batch, 4, dim});
    }
    if (!sample_all_positions && !return_all_hidden_states) {
        hidden_states = x->view({batch, 1, 4, dim});
    }
    auto merged = Tensor::empty(runtime, {batch * count, dim}, DataType::kBFloat16);
    execution::submit<infini::ops::MhcHead>(runtime, infini::ops::MhcHead::DefaultConfig(type), x,
                                            hc_fn_, hc_scale_, hc_base_, norm_eps_, hc_eps_, merged);
    auto normalized = norm(runtime, merged, norm_, norm_eps_);
    auto logits = project(runtime, normalized, head_)->view({batch, count, head_->size(0)});
    return {logits, hidden_states};
}
} // namespace infinilm::models::deepseek_v4
#endif
