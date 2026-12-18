#include "deepseek_v4_decoder.hpp"
#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_decoder_layer.hpp"
#include "deepseek_v4_ops.hpp"
#include <base/all_reduce_mhc_post_infinilm.h>

namespace infinilm::models::deepseek_v4 {
DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(Runtime &runtime, const config::ModelConfig &config, size_t layer,
                                               const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep)
    : norm_eps_(config.get<double>("rms_norm_eps")), hc_eps_(config.get<double>("hc_eps")),
      iterations_(config.get<int64_t>("hc_sinkhorn_iters")) {
    const auto hidden = config.get<size_t>("hidden_size");
    using PeerPost = infini::ops::AllReduceMhcPostInfinilm;
    if (rank.atomic_peer_group && ep.backend == layers::moe::EPBackend::Disabled && !PeerPost::active_implementation_indices(runtime.device().type()).empty()) {
        peer_group_ = rank.atomic_peer_group;
        peer_rank_ = rank.tp_rank;
        peer_signals_ = Tensor::empty(runtime, {PeerPost::kSignalWords}, DataType::kInt32);
        const std::vector<int32_t> zero(PeerPost::kSignalWords);
        runtime.memcpyH2D(peer_signals_->data(), zero.data(), peer_signals_->nbytes(), false);
    }
    attn_ = bind_child("attn", std::make_shared<DeepseekV4Attention>(runtime, config, layer, rank));
    ffn_ = bind_child("ffn", std::make_shared<DeepseekV4MoE>(runtime, config, layer, rank, ep));
    attn_norm_ = bind_weight("attn_norm.weight", weights::Weight(runtime, {hidden}, DataType::kBFloat16));
    ffn_norm_ = bind_weight("ffn_norm.weight", weights::Weight(runtime, {hidden}, DataType::kBFloat16));
    attn_fn_ = bind_weight("hc_attn_fn", weights::Weight(runtime, {24, 4 * hidden}, DataType::kFloat32));
    ffn_fn_ = bind_weight("hc_ffn_fn", weights::Weight(runtime, {24, 4 * hidden}, DataType::kFloat32));
    attn_scale_ = bind_weight("hc_attn_scale", weights::Weight(runtime, {3}, DataType::kFloat32));
    ffn_scale_ = bind_weight("hc_ffn_scale", weights::Weight(runtime, {3}, DataType::kFloat32));
    attn_base_ = bind_weight("hc_attn_base", weights::Weight(runtime, {24}, DataType::kFloat32));
    ffn_base_ = bind_weight("hc_ffn_base", weights::Weight(runtime, {24}, DataType::kFloat32));
}

Tensor DeepseekV4DecoderLayer::forward(Runtime &runtime, Tensor x, const Tensor &ids, const std::vector<size_t> &starts,
                                       const std::vector<cache::DeepseekV4LayerState *> &states,
                                       const std::vector<Tensor> &positions, const Tensor &query_positions, const Tensor &table,
                                       MlaSchedules &schedules, DecodeGraphPlan *plan, size_t layer) const {
    const auto type = runtime.device().type();
    const auto tokens = x->size(0), hidden = x->size(2), sequence = tokens / states.size();
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    // Bound query, Indexer logits and packed-expert temporaries together.
    constexpr size_t chunk_size = 8192;
    for (size_t offset = 0; offset < tokens; offset += chunk_size) {
        const auto count = std::min(chunk_size, tokens - offset);
        const bool fuse = peer_group_ && plan && runtime.isGraphRecording() && hidden == 4096
                       && (count == 4 || count == 8 || count == 16 || count == 32);
        auto residual = x->narrow({{0, offset, count}});
        struct PreparedInput {
            Tensor normalized, post, comb;
            DeepseekV4QueryInput packed;
        };
        auto prepare = [&](Sublayer kind, const Tensor &residual) {
            const bool branch = kind == Sublayer::FeedForward;
            auto normalized = Tensor::empty(runtime, {count, hidden}, DataType::kBFloat16);
            auto post = Tensor::empty(runtime, {count, 4}, DataType::kFloat32);
            auto comb = Tensor::empty(runtime, {count, 4, 4}, DataType::kFloat32);
            DeepseekV4QueryInput packed;
#if defined(INFINI_OPS_MHC_PRE_PACKED_OUTPUT)
            if (!branch && plan && count <= 32 && hidden == 4096
                && iterations_ == 20 && attn_->accepts_packed_input()) {
                // Preserve the normalized BF16 compressor input alongside the original block-FP8 projection input.
                packed.values = Tensor::empty(runtime, {count, hidden}, DataType::kUInt8);
                packed.scales = Tensor::empty(runtime, {count, hidden / 128}, DataType::kFloat32);
                using Op = infini::ops::MhcPre;
                execution::submit<Op>(runtime, Op::DefaultConfig(type), residual, attn_fn_, attn_scale_, attn_base_, attn_norm_,
                                      norm_eps_, hc_eps_, iterations_, static_cast<float>(norm_eps_),
                                      normalized, post, comb, packed.values, packed.scales);
            } else
#endif
            {
                execution::submit<infini::ops::MhcPre>(runtime, infini::ops::MhcPre::DefaultConfig(type), residual,
                                                       branch ? ffn_fn_ : attn_fn_, branch ? ffn_scale_ : attn_scale_, branch ? ffn_base_ : attn_base_,
                                                       branch ? ffn_norm_ : attn_norm_,
                                                       norm_eps_, hc_eps_, iterations_,
                                                       static_cast<float>(norm_eps_), normalized, post, comb);
            }
            return PreparedInput{normalized, post, comb, packed};
        };
        auto attention = [&](PreparedInput &state) {
            return plan ? attn_->forward_prepared(runtime, state.normalized, *plan, layer, table, schedules, fuse, state.packed)
                        : attn_->forward(runtime, state.normalized, starts, states, positions,
                                         query_positions->narrow({{0, offset, count}}), table, sequence, offset, schedules);
        };
        auto feed_forward = [&](PreparedInput &state) {
            return ffn_->forward(runtime, state.normalized, ids->narrow({{0, offset, count}}), fuse);
        };
        auto post_process = [&](Sublayer kind, const Tensor &residual, PreparedInput &state, const Tensor &result) {
            const bool branch = kind == Sublayer::FeedForward;
            const auto &post = state.post;
            const auto &comb = state.comb;
            auto next = branch ? out->narrow({{0, offset, count}}) : Tensor::empty(runtime, residual->shape(), residual->dtype());
            if (fuse) {
                using PeerPost = infini::ops::AllReduceMhcPostInfinilm;
                execution::submit<PeerPost>(runtime, execution::RecordingPolicy::DeviceOnly, PeerPost::DefaultConfig(type),
                                            result, residual, post, comb, peer_signals_, peer_group_, peer_rank_, next);
            } else {
                execution::submit<infini::ops::MhcPost>(runtime, infini::ops::MhcPost::DefaultConfig(type), result, residual, post, comb, next);
            }
            return next;
        };
        // The feed-forward post writes directly into the output slice.
        forward_decoder_layer(residual, prepare, attention, feed_forward, post_process);
    }
    return out;
}
} // namespace infinilm::models::deepseek_v4
#endif
