#pragma once
#include "../../../engine/distributed/communication_group.hpp"
#include "engram.hpp"
#include "hcu_mhc.hpp"
#include "hyper_connections.hpp"
#include "rank_attention.hpp"
#include "text_router.hpp"
#include <base/mxfp4_moe.h>

namespace infinilm::v2::deepseek_v41 {

struct DecoderLayer {
    int index;
    AttentionLayer attention;
    HyperConnections attn_hc, ffn_hc;
    runtime::Tensor attn_norm, ffn_norm, gate, bias, packed, scales;
    std::optional<runtime::Tensor> shared;
    std::optional<EngramLayer> engram;
    std::optional<ChannelQuant::Experts> channel;
    std::shared_ptr<void> mhc_plan{};
};

// Residual streams and delayed coefficients outlive the per-layer scratch.
// The caller can pass the same state for input and output (FFN reads the
// intermediate streams, not the original input).
struct DecoderState {
    runtime::Tensor streams, mixes;
};

class DecoderBucket {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    using Rank = ::infinilm::engine::distributed::RankInfo;
    Rank rank_;
    TextRouter router_;
    size_t local_;
    float limit_;
    DecoderState intermediate_;
    T collapsed_, norm_, heads_, attention_, logits_, ids_, weights_, scratch_, sum_, ffn_, fp32_;

    template <class Op, class... Args>
    static void run(runtime::Runtime &rt, const Args &...args) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(rt.device().type()), args...);
    }

    void reduce(runtime::Runtime &rt, T &value) const {
        if (rank_.tp_size > 1) {
            ::infinilm::engine::distributed::allreduce_(rt, value, value, infinicclSum, rank_.comm);
        }
    }

    void prepare(runtime::Runtime &rt, const HyperConnections &hc, const DecoderState &in,
                 DecoderState &out, const T &scale) {
        hc.begin(rt, in.streams, in.mixes, collapsed_, out.mixes);
        run<infini::ops::RmsNorm>(rt, collapsed_, scale, hc.rms_eps, norm_);
    }

public:
    RankAttention attention;
    EngramWorkspace engram;
    const HcuMhc *mhc = nullptr;

    DecoderBucket(runtime::Runtime &rt, const nlohmann::json &c, const Rank &rank, WindowLayout layout,
                  size_t tile, size_t max_context, const T &scores = {})
        : rank_(rank), router_(c), limit_(c.at("swiglu_limit")),
          attention(rt, c, layout, rank.tp_size, tile, max_context, scores), engram(rt, c, layout) {
        const size_t rows = layout.rows, h = c.at("hidden_size"), i = c.at("moe_intermediate_size"),
                     k = c.at("num_experts_per_tok"), e = c.at("n_routed_experts"), s = c.at("hc_mult");
        if (rank.tp_size <= 0 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size || (rank.tp_size > 1 && !rank.comm)
            || e % rank.tp_size || c.at("n_shared_experts") != 1 || !i || i % 32 || !s) {
            throw std::invalid_argument("Invalid DeepSeek decoder expert partition or TP group");
        }
        local_ = e / rank.tp_size;
        auto alloc = [&](runtime::Shape shape, D type = D::kBFloat16) { return T::empty(rt, shape, type); };
        intermediate_ = {alloc({rows, s, h}), alloc({rows, s * (s + 2)}, D::kFloat32)};
        collapsed_ = alloc({rows, h});
        norm_ = alloc({rows, h});
        heads_ = alloc(attention.projections.query()->shape());
        attention_ = alloc({rows, h});
        fp32_ = alloc({rows, h}, D::kFloat32);
        logits_ = alloc({rows, e}, D::kFloat32);
        ids_ = alloc({rows, k}, D::kInt32);
        weights_ = alloc({rows, k}, D::kFloat32);
        scratch_ = alloc({rows, k + (rank.tp_rank == 0), i});
        sum_ = alloc({rows, h}, D::kFloat32);
        ffn_ = alloc({rows, h});
    }

    void begin_batch(runtime::Runtime &rt) {
        engram.reset();
        attention.begin_batch(rt);
    }

    void begin_batch(runtime::Runtime &rt, const T &tokens, EngramState &state) {
        begin_batch(rt);
        engram.prepare(rt, tokens, state, attention.window);
    }

    void forward(runtime::Runtime &rt, DecoderLayer &layer, GlobalCache &cache,
                 const AttentionBatch &batch, const DecoderState &in, DecoderState &out) {
        if (layer.packed->size(0) != local_ || layer.shared.has_value() != (rank_.tp_rank == 0)) {
            throw std::invalid_argument("Incorrect DeepSeek expert ownership");
        }
        DecoderState effective{engram.inject(rt, rank_, layer.index, layer.engram, in.streams), in.mixes};
        if (mhc) {
            HyperConnections::collapse(rt, effective.streams, effective.mixes, collapsed_);
            mhc->project(rt, layer.mhc_plan, layer.attn_hc, layer.ffn_hc, layer.ffn_norm, effective.streams, intermediate_.mixes);
            run<infini::ops::RmsNorm>(rt, collapsed_, layer.attn_norm, layer.attn_hc.rms_eps, norm_);
        } else {
            prepare(rt, layer.attn_hc, effective, intermediate_, layer.attn_norm);
        }
        attention.attend(rt, layer.index, layer.attention, cache, batch, norm_, heads_);
        attention.finish(rt, layer.attention, batch, heads_, attention_);
        if (rank_.tp_size > 1) {
            run<infini::ops::Cast>(rt, attention_, fp32_);
            reduce(rt, fp32_);
            run<infini::ops::Cast>(rt, fp32_, attention_);
        }
        if (mhc) {
            mhc->boundary(layer.mhc_plan, layer.ffn_hc, effective.streams, attention_, intermediate_.mixes,
                          layer.ffn_norm, intermediate_.streams, out.mixes, norm_);
        } else {
            HyperConnections::finish(rt, effective.streams, intermediate_.mixes, attention_, intermediate_.streams);
            prepare(rt, layer.ffn_hc, intermediate_, out, layer.ffn_norm);
        }
        run<infini::ops::Cast>(rt, norm_, fp32_);
        run<infini::ops::Gemm>(rt, fp32_, layer.gate, std::optional<T>{}, std::optional<float>{1.f},
                               std::optional<float>{0.f}, std::optional<int>{0}, std::optional<int>{1}, logits_);
        router_.select(rt, logits_, layer.bias, weights_, ids_);
        // Shared expert is contributed by rank zero only, so both paths
        // use a single FP32 reduction prior to the residual update.
        if (layer.channel) {
            ChannelQuant::experts(rt, norm_, ids_, weights_, layer.packed, layer.scales, *layer.channel,
                                  layer.shared, local_ * rank_.tp_rank, rank_.tp_size, limit_, scratch_->size(2), sum_);
        } else {
            run<infini::ops::BlockFakeQuant>(rt, norm_, int64_t{8}, collapsed_);
            run<infini::ops::Mxfp4Moe>(rt, collapsed_, ids_, weights_, layer.packed, layer.scales,
                                       layer.shared, int64_t(local_ * rank_.tp_rank), limit_, scratch_, sum_);
        }
        reduce(rt, sum_);
        run<infini::ops::Cast>(rt, sum_, ffn_);
        HyperConnections::finish(rt, intermediate_.streams, out.mixes, ffn_, out.streams);
    }

    const T &attention_output() const { return attention_; }
    const T &expert_ids() const { return ids_; }
    const T &expert_input() const { return norm_; }
    const T &expert_output() const { return ffn_; }
};
} // namespace infinilm::v2::deepseek_v41
