#pragma once
#include "../../../engine/distributed/communication_group.hpp"
#include "../../engine/window_workspace.hpp"
#include "channel_quant.hpp"
#include "execution/submit.hpp"
#include <base/block_fake_quant.h>
#include <base/engram_gate.h>
#include <base/gemm.h>
#include <base/mxfp8_embedding.h>
#include <base/ngram_hash.h>
#include <nlohmann/json.hpp>

namespace infinilm::v2::deepseek_v41 {
struct EngramLayer {
    runtime::Tensor table, scales, wkv, gate, wkv_scale;
};

// One set per rank, shared by every bucket. History belongs to the
// request's window slot, not the packed batch row or a decoder layer.
// A new sequence starts at position zero; restoring a prefix must also
// restore its last N-1 compressed tokens before continuing the sequence.
struct EngramState {
    runtime::Tensor vocab, multipliers, primes, offsets, history;
};

class EngramWorkspace {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    using Rank = ::infinilm::engine::distributed::RankInfo;
    std::vector<int> layers_;
    std::vector<size_t> sizes_;
    size_t rows_, slots_, width_, cols_;
    int64_t pad_;
    float eps_;
    bool ready_ = false;
    T ids_, context_, vectors_, kv_, injected_;

    template <class Op, class... Args>
    static void run(runtime::Runtime &rt, const Args &...args) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(rt.device().type()), args...);
    }

public:
    EngramWorkspace(runtime::Runtime &rt, const nlohmann::json &c, WindowLayout layout)
        : layers_(c.value("engram_layer_ids", std::vector<int>{})), rows_(layout.rows), slots_(layout.slots) {
        if (layers_.empty()) {
            return;
        }
        sizes_ = c.at("engram_num_embeddings").get<std::vector<size_t>>();
        const size_t n = c.at("engram_max_ngram_size"), heads = c.at("engram_n_heads"),
                     copies = c.at("hc_mult"), hidden = c.at("hidden_size");
        width_ = c.at("engram_head_dim");
        pad_ = c.at("engram_pad_token_id");
        eps_ = c.at("rms_norm_eps");
        if (n < 2 || !heads || !width_ || width_ % 32 || sizes_.size() != layers_.size()) {
            throw std::invalid_argument("Invalid DeepSeek Engram layout");
        }
        cols_ = (n - 1) * heads;
        ids_ = T::empty(rt, {layers_.size(), rows_, cols_}, D::kInt64);
        context_ = T::empty(rt, {rows_, n}, D::kInt32);
        vectors_ = T::empty(rt, {rows_ * cols_, width_}, D::kBFloat16);
        kv_ = T::empty(rt, {rows_, (copies + 1) * hidden}, D::kBFloat16);
        injected_ = T::empty(rt, {rows_, copies, hidden}, D::kBFloat16);
    }

    void reset() { ready_ = false; }
    void prepare(runtime::Runtime &rt, const T &tokens, EngramState &state, const WindowWorkspace &window) {
        if (layers_.empty() || state.history->size(0) != slots_) {
            throw std::invalid_argument("Engram state must match the window slot pool");
        }
        run<infini::ops::NgramHash>(rt, tokens, window.slots(), window.positions(), state.vocab, state.multipliers,
                                    state.primes, state.offsets, pad_, state.history, context_, ids_);
        ready_ = true;
    }

    const T &inject(runtime::Runtime &rt, const Rank &rank, int index, const std::optional<EngramLayer> &weights, const T &streams) {
        auto it = std::find(layers_.begin(), layers_.end(), index);
        if (it == layers_.end()) {
            if (weights) {
                throw std::invalid_argument("Unexpected Engram weights");
            }
            return streams;
        }
        if (!ready_ || !weights) {
            throw std::invalid_argument("Missing Engram batch or weights");
        }
        const size_t layer = it - layers_.begin(), total = sizes_[layer], chunk = (total + rank.tp_size - 1) / rank.tp_size,
                     first = chunk * rank.tp_rank;
        const auto &w = *weights;
        if (first >= total || w.table->size(0) != std::min(chunk, total - first)) {
            throw std::invalid_argument("Engram table does not match TP ownership");
        }
        auto ids = ids_->narrow({{0, layer, 1}})->view({rows_ * cols_});
        run<infini::ops::Mxfp8Embedding>(rt, ids, w.table, w.scales, int64_t(first), vectors_);
        // Each row has a single owner. Combine only selected vectors,
        // never all-gather the embedding table.
        if (rank.tp_size > 1) {
            ::infinilm::engine::distributed::allreduce_(rt, vectors_, vectors_, infinicclSum, rank.comm);
        }
        auto x = vectors_->view({rows_, cols_ * width_});
        if (w.wkv_scale) {
            ChannelQuant::linear(rt, x, w.wkv, w.wkv_scale, kv_);
        } else {
            run<infini::ops::BlockFakeQuant>(rt, x, int64_t{8}, x);
            run<infini::ops::Gemm>(rt, x, w.wkv, std::optional<T>{}, std::optional<float>{1.f},
                                   std::optional<float>{0.f}, std::optional<int>{0}, std::optional<int>{1}, kv_);
        }
        run<infini::ops::EngramGate>(rt, streams, kv_, w.gate, eps_, injected_);
        return injected_;
    }
    const T &ids() const { return ids_; }
    const T &injected() const { return injected_; }
};
} // namespace infinilm::v2::deepseek_v41
