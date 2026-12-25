#pragma once

#include "attention_ops.hpp"
#include "channel_quant.hpp"
#include <base/block_fake_quant.h>
#include <base/gemm.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>
#include <nlohmann/json.hpp>

namespace infinilm::v2::deepseek_v41 {

// Q and output groups are sharded. KV and the indexer are replicated;
// otherwise selecting global rows would require reducing all index scores.
struct AttentionWeights {
    runtime::Tensor q_a, q_norm, q_b, kv, kv_norm, o_a, o_b, sink;
    runtime::Tensor index_q, index_weights;
    runtime::Tensor q_a_scale, q_b_scale, kv_scale, o_b_scale, index_q_scale, o_a_scale;
};

// Scratch for one rank and one packed token bucket, reused across layers.
// BF16 GEMMs consume rounded activations and expanded checkpoint weights.
class AttentionProjection {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    size_t rows_, hidden_, dim_, heads_, groups_, q_rank_, o_rank_, index_heads_, index_dim_, rotary_;
    float eps_;
    T rounded_, lr_, norm_, q_, kv_, iq_, weights_, grouped_;

    template <class Op, class... Args>
    static void run(runtime::Runtime &rt, const Args &...args) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(rt.device().type()), args...);
    }

    static void check(const T &t, runtime::Shape shape, D dtype = D::kBFloat16) {
        if (!t || t->shape() != shape || t->dtype() != dtype || !t->is_contiguous()) {
            throw std::invalid_argument("Invalid DeepSeek attention tensor shape, dtype or stride.");
        }
    }

    static void mm(runtime::Runtime &rt, const T &x, const T &w, T &out, float alpha = 1.f) {
        run<infini::ops::Gemm>(rt, x, w, std::optional<T>{}, std::optional<float>{alpha},
                               std::optional<float>{0.f}, std::optional<int>{0}, std::optional<int>{1}, out);
    }

    void rotate(runtime::Runtime &rt, const T &positions, const T &rope, T &x, size_t d, bool inverse = false) const {
        run<infini::ops::RotaryEmbedding>(rt, positions, x, std::optional<T>{}, rope, int64_t(d),
                                          false, int64_t(d - rotary_), inverse);
    }

    static void project(runtime::Runtime &rt, const T &x, const T &w, const T &scale, T &out) {
        if (scale) {
            ChannelQuant::linear(rt, x, w, scale, out);
        } else {
            mm(rt, x, w, out);
        }
    }

public:
    AttentionProjection(runtime::Runtime &rt, const nlohmann::json &config, size_t rows, size_t tp)
        : rows_(rows), hidden_(config.at("hidden_size")), dim_(config.at("head_dim")),
          heads_(config.at("num_attention_heads")), groups_(config.at("o_groups")),
          q_rank_(config.at("q_lora_rank")), o_rank_(config.at("o_lora_rank")),
          index_heads_(config.at("index_n_heads")), index_dim_(config.at("index_head_dim")),
          rotary_(config.at("qk_rope_head_dim")), eps_(config.at("rms_norm_eps")) {
        if (!rows || !tp || !heads_ || !groups_ || groups_ % tp || heads_ % groups_ || !rotary_ || rotary_ % 2 || rotary_ > std::min(dim_, index_dim_) || !index_heads_ || !hidden_ || !q_rank_ || !o_rank_ || hidden_ % 32 || dim_ % 32 || q_rank_ % 32 || index_dim_ % 32 || o_rank_ % 32) {
            throw std::invalid_argument("Invalid DeepSeek attention dimensions or TP partition.");
        }
        heads_ /= tp;
        groups_ /= tp;
        auto alloc = [&](size_t width) { return T::empty(rt, {rows_, width}, D::kBFloat16); };
        rounded_ = alloc(hidden_);
        lr_ = alloc(q_rank_);
        norm_ = alloc(q_rank_);
        q_ = alloc(heads_ * dim_);
        kv_ = alloc(dim_);
        iq_ = alloc(index_heads_ * index_dim_);
        weights_ = alloc(index_heads_);
        grouped_ = alloc(groups_ * o_rank_);
    }

    T query() const { return q_->view({rows_, heads_, dim_}); }
    T index_query() const { return iq_->view({rows_, index_heads_, index_dim_}); }
    const T &head_weights() const { return weights_; }

    // Write local K/V straight into the window bank. Do not quantize the
    // unrotated prefix separately: the last FP8 blocks include the RoPE tail.
    void prepare(runtime::Runtime &rt, const AttentionWeights &w, const T &x,
                 const T &positions, const T &rope, bool select, T &current) {
        check(x, {rows_, hidden_});
        check(positions, {rows_}, D::kInt64);
        if (!rope || rope->ndim() != 2 || !rope->size(0)) {
            throw std::invalid_argument("Missing DeepSeek rotary cache.");
        }
        check(rope, {rope->size(0), rotary_}, D::kFloat32);
        check(current, {rows_, 1, dim_});
        auto type = w.q_a_scale ? D::kInt8 : D::kBFloat16;
        check(w.q_a, {q_rank_, hidden_}, type);
        check(w.q_b, {heads_ * dim_, q_rank_}, type);
        check(w.q_norm, {q_rank_});
        check(w.kv, {dim_, hidden_}, type);
        check(w.kv_norm, {dim_});
        check(w.sink, {heads_}, D::kFloat32);
        if (!w.q_a_scale) {
            run<infini::ops::BlockFakeQuant>(rt, x, int64_t{8}, rounded_);
        }
        const auto &input = w.q_a_scale ? x : rounded_;
        project(rt, input, w.q_a, w.q_a_scale, lr_);
        run<infini::ops::RmsNorm>(rt, lr_, w.q_norm, eps_, norm_);
        if (!w.q_b_scale) {
            run<infini::ops::BlockFakeQuant>(rt, norm_, int64_t{8}, norm_);
        }
        project(rt, norm_, w.q_b, w.q_b_scale, q_);
        rotate(rt, positions, rope, q_, dim_);
        project(rt, input, w.kv, w.kv_scale, kv_);
        auto local = current->view({rows_, dim_});
        run<infini::ops::RmsNorm>(rt, kv_, w.kv_norm, eps_, local);
        rotate(rt, positions, rope, local, dim_);
        run<infini::ops::BlockFakeQuant>(rt, local, int64_t{8}, local);
        if (select) {
            check(w.index_q, {index_heads_ * index_dim_, q_rank_}, type);
            check(w.index_weights, {index_heads_, hidden_});
            project(rt, norm_, w.index_q, w.index_q_scale, iq_);
            rotate(rt, positions, rope, iq_, index_dim_);
            run<infini::ops::BlockFakeQuant>(rt, iq_, int64_t{4}, iq_);
            mm(rt, x, w.index_weights, weights_, 1.f / std::sqrt(float(index_heads_ * index_dim_)));
        }
    }

    // Consume the head output in place. Each group projects only its own
    // heads. Strided batch views keep both GEMMs in token-major storage.
    // Return this rank's contribution before the row-parallel all-reduce.
    void finish(runtime::Runtime &rt, const AttentionWeights &w, const T &positions,
                const T &rope, T &attention, T &contribution) {
        const size_t width = heads_ * dim_ / groups_;
        check(attention, {rows_, heads_, dim_});
        check(contribution, {rows_, hidden_});
        check(w.o_a, {groups_ * o_rank_, width}, w.o_a_scale ? D::kInt8 : D::kBFloat16);
        check(w.o_b, {hidden_, groups_ * o_rank_}, w.o_b_scale ? D::kInt8 : D::kBFloat16);
        auto flat = attention->view({rows_, heads_ * dim_});
        rotate(rt, positions, rope, flat, dim_, true);
        if (!w.o_b_scale) {
            run<infini::ops::BlockFakeQuant>(rt, flat, int64_t{8}, flat);
        }
        auto input = flat->view({rows_, groups_, width})->permute({1, 0, 2});
        auto output = grouped_->view({rows_, groups_, o_rank_})->permute({1, 0, 2});
        if (!w.o_a_scale) {
            mm(rt, input, w.o_a->view({groups_, o_rank_, width}), output);
        } else if (groups_ == 1) {
            ChannelQuant::linear(rt, flat, w.o_a, w.o_a_scale, grouped_);
        } else {
            // A per-token activation scale belongs to one group, not the
            // concatenated heads. The channel provider requires dense rows.
            auto x = T::empty(rt, {rows_, width}, D::kBFloat16);
            auto y = T::empty(rt, {rows_, o_rank_}, D::kBFloat16);
            for (size_t g = 0; g < groups_; ++g) {
                x->copy_from(rt, input->narrow({{0, g, 1}})->squeeze(0));
                auto weight = w.o_a->narrow({{0, g * o_rank_, o_rank_}});
                auto scale = w.o_a_scale->narrow({{0, g * o_rank_, o_rank_}});
                ChannelQuant::linear(rt, x, weight, scale, y);
                output->narrow({{0, g, 1}})->squeeze(0)->copy_from(rt, y);
            }
        }
        if (!w.o_b_scale) {
            run<infini::ops::BlockFakeQuant>(rt, grouped_, int64_t{8}, grouped_);
        }
        project(rt, grouped_, w.o_b, w.o_b_scale, contribution);
    }
};
} // namespace infinilm::v2::deepseek_v41
