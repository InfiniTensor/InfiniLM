#pragma once

#include "attention_projection.hpp"
#include "latent_projection.hpp"
#include "paged_attention.hpp"

namespace infinilm::v2::deepseek_v41 {

struct GlobalRows {
    PageView view;
    runtime::Tensor writes, rope_positions;
};

struct AttentionBatch {
    runtime::Tensor positions, rope;
    GlobalRows full, pairs;
};

struct AttentionLayer {
    AttentionWeights weights;
    CompressionWeights compression;
    runtime::Tensor ring, carry;
};

// One bucket per rank. Layers own their rings and carry, but share the
// workspace and published index selections until the next begin_batch.
class RankAttention {
    using T = runtime::Tensor;
    StatePlan plan_;

public:
    AttentionProjection projections;
    LatentProjection compression;
    PagedAttention sparse;
    WindowWorkspace window;

    RankAttention(runtime::Runtime &rt, const nlohmann::json &text, WindowLayout layout,
                  size_t tp, size_t tile, size_t max_context, const T &scores = {})
        : plan_(text), projections(rt, text, layout.rows, tp),
          compression(rt, layout.rows, text.at("head_dim").get<size_t>(),
                      text.at("index_head_dim").get<size_t>(), text.at("rms_norm_eps").get<float>()),
          sparse(rt, plan_, text, layout.rows, tile, max_context, scores),
          window(rt, layout, text.at("head_dim").get<size_t>(), sparse.extra_rows()) {
        if (layout.window != plan_.window) {
            throw std::invalid_argument("DeepSeek window bucket does not match model");
        }
    }

    void begin_batch(runtime::Runtime &rt) {
        window.prepare(rt);
        sparse.begin_batch();
    }

    void attend(runtime::Runtime &rt, int layer, AttentionLayer &state, GlobalCache &cache,
                const AttentionBatch &batch, const T &x, T &out) {
        const auto &spec = plan_.layers.at(layer);
        const auto &rows = spec.ratio == 2 ? batch.pairs : batch.full;
        const auto &w = state.weights;
        projections.prepare(rt, w, x, batch.positions, batch.rope, spec.index_source == layer, window.current());
        if (spec.kv_source == layer) {
            compression.publish(rt, cache, layer, state.compression, x, window.slots(), window.positions(),
                                state.carry, rows.rope_positions, batch.rope, rows.writes);
        }
        window.stage(rt, state.ring);
        if (spec.ratio) {
            sparse.forward(rt, layer, cache, rows.view, window, projections.index_query(),
                           projections.head_weights(), projections.query(), w.sink, out);
        } else if (auto provider = sparse.provider()) {
            provider->attend(rt, projections.query(), window.bank(), window.indices(), w.sink, out, window.local_rows());
        } else {
            sparse_attention(rt, projections.query(), window.bank(), window.indices(), w.sink, out);
        }
    }

    // Inverse RoPE consumes the attention result in place. The caller
    // reduces the row-parallel contribution before updating the mHC streams.
    void finish(runtime::Runtime &rt, const AttentionLayer &state, const AttentionBatch &batch,
                T &attention, T &contribution) {
        projections.finish(rt, state.weights, batch.positions, batch.rope, attention, contribution);
    }
};
} // namespace infinilm::v2::deepseek_v41
