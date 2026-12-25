#pragma once
#include "decoder_step.hpp"
#include <base/argmax.h>
#include <base/embedding.h>
#include <base/fill.h>

namespace infinilm::v2::deepseek_v41 {

// The input embedding is replicated. The projection contains a contiguous
// range of vocabulary rows in rank order, either FP32 or channel INT8.
struct TextWeights {
    runtime::Tensor embedding, norm, head, head_scale;
};

class TextModelBucket {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    using Rank = ::infinilm::engine::distributed::RankInfo;
    Rank rank_;
    TextWeights weights_;
    size_t rows_, copies_, hidden_, vocab_, outputs_;
    float eps_;
    DecoderState state_;
    T embeddings_, initial_, collapsed_, tails_, norm_, head_scratch_, local_, contribution_, logits_, sampled_;

    template <class Op, class... Args>
    static void run(runtime::Runtime &rt, const Args &...args) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(rt.device().type()), args...);
    }

public:
    DecoderStep step;

    TextModelBucket(runtime::Runtime &rt, const nlohmann::json &c, const Rank &rank,
                    DecoderCache &cache, WindowLayout layout, size_t tile, size_t max_context,
                    T local_rope, T compressed_rope, TextWeights weights, size_t outputs)
        : rank_(rank), weights_(std::move(weights)), rows_(layout.rows), copies_(c.at("hc_mult")),
          hidden_(c.at("hidden_size")), vocab_(c.at("vocab_size")), outputs_(outputs), eps_(c.at("rms_norm_eps")),
          step(rt, c, rank, cache, layout, tile, max_context, local_rope, compressed_rope) {
        const auto head_type = weights_.head_scale ? D::kInt8 : D::kFloat32;
        if (!outputs || outputs > rows_ || !vocab_ || vocab_ % rank.tp_size || !weights_.embedding || !weights_.norm || !weights_.head || weights_.embedding->shape() != runtime::Shape{vocab_, hidden_} || weights_.head->shape() != runtime::Shape{vocab_ / rank.tp_size, hidden_} || weights_.norm->shape() != runtime::Shape{hidden_} || weights_.embedding->dtype() != D::kBFloat16 || weights_.norm->dtype() != D::kBFloat16 || weights_.head->dtype() != head_type) {
            throw std::invalid_argument("invalid DeepSeek text head or vocabulary partition");
        }
        auto alloc = [&](runtime::Shape shape, D dtype = D::kBFloat16) { return T::empty(rt, shape, dtype); };
        const size_t coeffs = copies_ * (copies_ + 2);
        embeddings_ = alloc({rows_, hidden_});
        state_ = {alloc({rows_, copies_, hidden_}), alloc({rows_, coeffs}, D::kFloat32)};
        initial_ = alloc({rows_, coeffs}, D::kFloat32);
        std::vector<float> identity(rows_ * coeffs, 0.f);
        for (size_t i = 0; i < rows_; ++i) {
            identity[i * coeffs] = 1.f;
        }
        rt.memcpyH2D(initial_->data(), identity.data(), initial_->nbytes(), false);
        collapsed_ = alloc({rows_, hidden_});
        tails_ = alloc({outputs_, hidden_});
        norm_ = alloc({outputs_, hidden_});
        head_scratch_ = weights_.head_scale ? alloc({outputs_, vocab_ / rank.tp_size}) : alloc({outputs_, hidden_}, D::kFloat32);
        logits_ = alloc({outputs_, vocab_}, D::kFloat32);
        local_ = rank.tp_size == 1 ? logits_ : alloc({outputs_, vocab_ / rank.tp_size}, D::kFloat32);
        if (rank.tp_size > 1) {
            // Only our vocabulary slice ever changes. Keep the rest zero
            // across replays by reducing into a separate output buffer.
            contribution_ = alloc({outputs_, vocab_}, D::kFloat32);
            run<infini::ops::Fill>(rt, contribution_, 0., contribution_);
        }
        sampled_ = alloc({outputs_}, D::kInt64);
    }

    // output_rows indexes packed tokens, not request slots. Only score the
    // requested rows; never allocate [prefill_tokens, vocab] by default.
    void forward(runtime::Runtime &rt, const T &tokens, const T &output_rows) {
        if (!tokens || !output_rows || tokens->shape() != runtime::Shape{rows_} || output_rows->shape() != runtime::Shape{outputs_} || tokens->dtype() != D::kInt64 || output_rows->dtype() != D::kInt64) {
            throw std::invalid_argument("invalid DeepSeek packed token or output row IDs");
        }
        run<infini::ops::Embedding>(rt, tokens, weights_.embedding, embeddings_);
        state_.streams->copy_from(rt, embeddings_->as_strided(state_.streams->shape(), {embeddings_->stride(0), 0, 1}));
        // The FFN overwrites the mix coefficients, so reset on every replay.
        state_.mixes->copy_from(rt, initial_);
        step.forward(rt, tokens, state_);
        HyperConnections::collapse(rt, state_.streams, state_.mixes, collapsed_);
        run<infini::ops::Embedding>(rt, output_rows, collapsed_, tails_);
        run<infini::ops::RmsNorm>(rt, tails_, weights_.norm, eps_, norm_);
        if (weights_.head_scale) {
            ChannelQuant::linear(rt, norm_, weights_.head, weights_.head_scale, head_scratch_);
            run<infini::ops::Cast>(rt, head_scratch_, local_);
        } else {
            run<infini::ops::Cast>(rt, norm_, head_scratch_);
            run<infini::ops::Gemm>(rt, head_scratch_, weights_.head, std::optional<T>{}, std::optional<float>{1.f},
                                   std::optional<float>{0.f}, std::optional<int>{0}, std::optional<int>{1}, local_);
        }
        if (rank_.tp_size > 1) {
            // The ordinary AllGather is host-only under graph capture. Each
            // vocabulary column has just one writer, so summation is exact.
            const size_t width = local_->size(1);
            contribution_->narrow({{1, size_t(rank_.tp_rank) * width, width}})->copy_from(rt, local_);
            ::infinilm::engine::distributed::allreduce_(rt, logits_, contribution_, infinicclSum, rank_.comm);
        }
    }

    // Argmax is a flat reduction on Hygon. Keep the selected IDs resident
    // so the next decode can consume them without a host round trip.
    const T &greedy(runtime::Runtime &rt) {
        for (size_t i = 0; i < outputs_; ++i) {
            auto dst = sampled_->narrow({{0, i, 1}});
            run<infini::ops::Argmax>(rt, logits_->narrow({{0, i, 1}}), std::optional<int64_t>{}, false, dst);
        }
        return sampled_;
    }

    const T &logits() const { return logits_; }
    const T &sampled() const { return sampled_; }
    const T &normalized() const { return norm_; }
    const DecoderState &state() const { return state_; }
};

} // namespace infinilm::v2::deepseek_v41
