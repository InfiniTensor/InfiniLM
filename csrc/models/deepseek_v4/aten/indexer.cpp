#include "cache.hpp"
#include "decoder.hpp"

#include <cmath>
#include <limits>
#include <tuple>

namespace infinilm::models::deepseek_v4 {

at::Tensor index_mask(const Context &ctx, const at::Tensor &x, const at::Tensor &qa,
                      int layer, IndexerCache &cache, int64_t past) {
    return index_mask(ctx, x, qa, layer, cache, ChunkRotary{past});
}

at::Tensor index_mask(const Context &ctx, const at::Tensor &x, const at::Tensor &qa,
                      int layer, IndexerCache &cache, const ChunkRotary &chunk) {
    const auto past = chunk.past;
    constexpr int64_t ratio = 4;
    const auto tokens = x.size(0);
    const auto heads = ctx.config.at("index_n_heads").get<int64_t>();
    const auto dim = ctx.config.at("index_head_dim").get<int64_t>();
    const auto topk = ctx.config.at("index_topk").get<int64_t>();
    TORCH_CHECK(tokens > 0 && tokens <= 256 && past >= 0 && topk > 0 && heads > 0 && dim > 0 && past <= std::numeric_limits<int64_t>::max() - tokens,
                "Invalid DeepSeek V4 indexer geometry");
    const auto prefix = "layers." + std::to_string(layer) + ".attn.indexer.";
    const auto blocks = (past + tokens) / ratio;
    if (!cache.freq.defined()) {
        cache.freq = frequencies(ctx.config, true).to(x.device());
    }
    // Populate the index cache even before any query needs pruning.
    compress(ctx, x, prefix + "compressor.", ratio, cache.freq, past, cache.compressed, true);
    // A single query sees every completed block. Only prefills can
    // contain blocks that are still in the future for an earlier row.
    const auto pos = chunk.positions.defined() ? chunk.positions
                                               : at::arange(past, past + tokens, x.options().dtype(at::kLong));
    at::Tensor visible;
    if (tokens > 1) {
        const auto ends = at::arange(1, blocks + 1, pos.options()) * ratio;
        visible = pos.unsqueeze(1) + 1 >= ends;
    }
    if (blocks <= topk) {
        return visible.defined() ? visible : at::ones({1, blocks}, x.options().dtype(at::kBool));
    }

    // Iluvatar's BF16 index cache uses RoPE directly. The orthogonal
    // Hadamard rotation for low-bit caches is absent on this path.
    const auto q = linear(ctx, qa, prefix + "wq_b").view({tokens, heads, dim});
    const auto &phase = chunk.compressed.forward;
    const auto query = phase.defined() ? apply_rotation(q, phase) : rotate(q, pos, cache.freq);
    const auto projection = at::linear(x, ctx.weight(prefix + "weights_proj.weight"));
    const auto weights = (projection.to(at::kFloat) * (1.0 / std::sqrt(dim)) * (1.0 / std::sqrt(heads))).to(query.scalar_type());

    // Accumulate across heads in FP32, then rank the BF16 logits. Resolve
    // cutoff ties by block order so future masked columns cannot affect them.
    auto scores = at::mm(query.flatten(0, 1).to(at::kFloat), cache.compressed.keys.to(at::kFloat).t());
    scores = scores.view({tokens, heads, blocks});
    scores.relu_().mul_(weights.unsqueeze(-1));
    auto logits = scores.sum(1).to(query.scalar_type());
    if (visible.defined()) {
        logits.masked_fill_(visible.logical_not(), -std::numeric_limits<float>::infinity());
    }
    const auto cutoff = std::get<0>(logits.topk(topk)).narrow(1, topk - 1, 1);
    const auto above = logits > cutoff;
    const auto ties = logits == cutoff;
    const auto remaining = topk - above.sum(1, true);
    const auto selected = above | (ties & (ties.cumsum(1) <= remaining));
    return visible.defined() ? visible & selected : selected;
}

} // namespace infinilm::models::deepseek_v4
