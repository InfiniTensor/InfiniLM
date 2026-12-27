#include "cache.hpp"
#include "decoder.hpp"

#include <ATen/ATen.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <utility>

namespace infinilm::models::deepseek_v4 {

constexpr float masked = -std::numeric_limits<float>::infinity();

// Plain sliding-window layers use RoPE. Compressed layers use the checkpoint
// YaRN ramp for both uncompressed and compressed keys, without mscale.
at::Tensor frequencies(const nlohmann::json &cfg, bool compressed) {
    const auto dim = cfg.at("qk_rope_head_dim").get<int64_t>();
    const auto theta = cfg.at(compressed ? "compress_rope_theta" : "rope_theta").get<double>();
    TORCH_CHECK(dim > 0 && dim % 2 == 0 && theta > 1, "Invalid V4 RoPE parameters");
    const auto i = at::arange(dim / 2, at::kFloat);
    auto inv = at::pow(theta, -2.0 * i / dim);
    if (!compressed) {
        return inv;
    }
    const auto &yarn = cfg.at("rope_scaling");
    const auto original = yarn.at("original_max_position_embeddings").get<double>();
    const auto factor = yarn.at("factor").get<double>();
    auto correction = [&](double turns) {
        TORCH_CHECK(turns > 0 && original > 0 && factor > 0, "Invalid V4 YaRN parameters");
        return dim * std::log(original / (2 * std::acos(-1.0) * turns)) / (2 * std::log(theta));
    };
    const auto lo = std::max(std::floor(correction(yarn.at("beta_fast").get<double>())), 0.0);
    const auto hi = std::min(std::ceil(correction(yarn.at("beta_slow").get<double>())), double(dim - 1));
    const auto ramp = ((i - lo) / std::max(hi - lo, 0.001)).clamp(0, 1);
    return inv * (1 - ramp + ramp / factor);
}

static at::Tensor phases(const at::Tensor &positions, const at::Tensor &freq) {
    const auto angle = positions.to(at::kFloat).unsqueeze(1) * freq;
    return at::polar(at::ones_like(angle), angle);
}

at::Tensor apply_rotation(const at::Tensor &x, at::Tensor rot) {
    const auto start = x.size(-1) - 2 * rot.size(-1);
    TORCH_CHECK(start >= 0, "V4 rotary dimension exceeds head dimension");
    if (x.dim() == 3) {
        rot = rot.unsqueeze(1);
    }
    const auto pairs = x.slice(-1, start).to(at::kFloat).unflatten(-1, {-1, 2});
    const auto rotated = at::view_as_real(at::view_as_complex(pairs) * rot).flatten(-2);
    return at::cat({x.slice(-1, 0, start), rotated.to(x.scalar_type())}, -1);
}

at::Tensor rotate(const at::Tensor &x, const at::Tensor &positions, const at::Tensor &freq) {
    return apply_rotation(x, phases(positions, freq));
}

// Keep only the rows needed to finish the next block. Nothing retained by
// the cache may alias a whole prefill chunk or the caller's input storage.
static at::Tensor tail_copy(const at::Tensor &x, int64_t rows) {
    return rows ? x.narrow(0, x.size(0) - rows, rows).clone() : at::Tensor{};
}

void compress(const Context &ctx, const at::Tensor &x, const std::string &prefix,
              int64_t ratio, const at::Tensor &freq, int64_t past, CompressionCache &cache, bool fp32_projection) {
    TORCH_CHECK(ratio == 4 || ratio == 128, "Unsupported V4 compression ratio");
    const auto total = past + x.size(0);
    const auto first = past / ratio;
    const auto blocks = total / ratio - first;
    const auto rows = cache.tail.defined() ? at::cat({cache.tail, x}) : x;
    const auto keep = total % ratio + (ratio == 4 && total >= ratio ? ratio : 0);
    if (!blocks) {
        cache.tail = tail_copy(rows, keep);
        return;
    }

    // Ratio 4 reuses the left half of the preceding complete block. Include
    // it in the projections only, never emit it twice.
    const int64_t previous = ratio == 4 && first > 0 ? 1 : 0;
    auto input = rows.narrow(0, 0, (blocks + previous) * ratio);
    if (fp32_projection) {
        input = input.to(at::kFloat);
    }
    auto project = [&](const char *name) {
        return at::linear(input, ctx.weight(prefix + name).to(input.scalar_type())).to(at::kFloat).view({blocks + previous, ratio, -1});
    };
    auto kv = project("wkv.weight");
    auto scores = project("wgate.weight") + ctx.weight(prefix + "ape");
    if (ratio == 4) {
        auto overlap = [&](const at::Tensor &t, float fill) {
            const auto halves = t.chunk(2, -1);
            auto left = halves[0].narrow(0, 0, blocks + previous - 1);
            if (!previous) {
                left = at::constant_pad_nd(left, {0, 0, 0, 0, 1, 0}, fill);
            }
            return at::cat({left, halves[1].narrow(0, previous, blocks)}, 1);
        };
        kv = overlap(kv, 0);
        scores = overlap(scores, masked);
    }
    const auto pooled = (scores.softmax(1) * kv).sum(1);
    const auto keys = rms(pooled, ctx.config.at("rms_norm_eps"), ctx.weight(prefix + "norm.weight"));
    const auto starts = at::arange(first, first + blocks, x.options().dtype(at::kLong)) * ratio;
    const auto added = rotate(keys, starts, freq).to(x.scalar_type());
    cache.keys = first ? at::cat({cache.keys, added}) : added;
    cache.tail = tail_copy(rows, keep);
}

at::Tensor attention(const Context &ctx, const at::Tensor &x, int layer, LayerCache &cache, int64_t past) {
    ChunkRotary chunk{past};
    return attention(ctx, x, layer, cache, chunk);
}

at::Tensor attention(const Context &ctx, const at::Tensor &x, int layer, LayerCache &cache, ChunkRotary &chunk) {
    const auto past = chunk.past;
    const auto &cfg = ctx.config;
    const auto prefix = "layers." + std::to_string(layer) + ".attn.";
    const auto ratio = cfg.at("compress_ratios").at(layer).get<int64_t>();
    const auto dim = cfg.at("head_dim").get<int64_t>();
    const auto groups = cfg.at("o_groups").get<int64_t>();
    const auto rank = cfg.at("o_lora_rank").get<int64_t>();
    const auto eps = cfg.at("rms_norm_eps").get<double>();
    const auto window = cfg.at("sliding_window").get<int64_t>();
    const auto tokens = x.size(0);
    TORCH_CHECK(ratio == 0 || ratio == 4 || ratio == 128, "Unsupported V4 compression ratio");
    TORCH_CHECK(tokens > 0 && tokens <= 256 && dim > 0 && groups > 0 && rank > 0 && window > 0, "Invalid V4 attention geometry");
    TORCH_CHECK(past == cache.length && past >= 0 && past <= std::numeric_limits<int64_t>::max() - tokens,
                "V4 attention requires a contiguous prefix");
    const auto total = past + tokens;
    // A shallow snapshot is safe because updates replace tensors, including
    // the indexer's state. Only publish after the output projection succeeds.
    auto next = cache;
    if (!chunk.positions.defined()) {
        chunk.positions = at::arange(past, total, x.options().dtype(at::kLong));
    }
    const auto &pos = chunk.positions;
    TORCH_CHECK(pos.size(0) == tokens && pos.device() == x.device(), "Mismatched V4 rotary chunk");
    auto &rot = ratio ? chunk.compressed : chunk.plain;
    if (!rot.freq.defined()) {
        auto freq = next.freq.defined() ? next.freq : frequencies(cfg, ratio != 0).to(x.device());
        rot = {freq, phases(pos, freq), phases(-pos, freq)};
    }
    next.freq = rot.freq;
    const auto qa = rms(linear(ctx, x, prefix + "wq_a"), eps, ctx.weight(prefix + "q_norm.weight"));
    auto q = linear(ctx, qa, prefix + "wq_b").view({tokens, -1, dim});
    q = apply_rotation(rms(q, eps), rot.forward);
    auto kv = rms(linear(ctx, x, prefix + "wkv"), eps, ctx.weight(prefix + "kv_norm.weight"));
    kv = apply_rotation(kv, rot.forward);
    if (past) {
        kv = at::cat({cache.window, kv});
    }
    next.window = tail_copy(kv, std::min(total, window));
    const auto topk = ratio == 4 ? cfg.at("index_topk").get<int64_t>() : 0;
    const bool sparse = tokens == 1 && ratio == 4 && total / ratio > topk;
    if (sparse) {
        kv = next.window;
    }
    const auto age = pos.unsqueeze(1) - at::arange(total - kv.size(0), total, pos.options());
    auto visible = (age >= 0) & (age < window);
    if (ratio) {
        compress(ctx, x, prefix + "compressor.", ratio, rot.freq, past, next.compressor);
        at::Tensor mask;
        if (ratio == 4) {
            next.indexer.freq = rot.freq;
            mask = index_mask(ctx, x, qa, layer, next.indexer, chunk);
        } else if (tokens == 1) {
            mask = at::ones({1, total / ratio}, pos.options().dtype(at::kBool));
        } else {
            const auto ends = at::arange(1, total / ratio + 1, pos.options()) * ratio;
            mask = pos.unsqueeze(1) + 1 >= ends;
        }
        auto compressed = next.compressor.keys;
        if (sparse) {
            // The indexer already resolved score ties. Compact its mask in
            // chronological order without a data-dependent host read.
            auto order = at::arange(compressed.size(0), pos.options());
            order.masked_fill_(mask[0].logical_not(), compressed.size(0));
            const auto rows = std::get<1>(order.topk(topk, -1, false, true));
            compressed = compressed.index_select(0, rows);
            mask = mask.index_select(1, rows);
        }
        if (compressed.defined()) {
            visible = at::cat({visible, mask}, 1);
            kv = at::cat({kv, compressed});
        }
    }
    const auto keys = kv.to(at::kFloat);
    auto scores = at::matmul(q.to(at::kFloat), keys.t()) * (1.0 / std::sqrt(double(dim)));
    scores.masked_fill_(visible.logical_not().unsqueeze(1), masked);
    const auto sink = ctx.weight(prefix + "attn_sink").view({1, -1, 1}).expand({tokens, -1, -1});
    const auto probs = at::cat({scores, sink}, -1).softmax(-1).narrow(-1, 0, keys.size(0));
    const auto mixed = apply_rotation(at::matmul(probs, keys).to(x.scalar_type()), rot.inverse);

    // wo_a uses per-output weight scales and unquantized BF16 activations.
    // The FP32 scale promotes INT8 before multiplication. Only round on store.
    const auto weight = ctx.weight(prefix + "wo_a.weight");
    auto wo = at::empty_like(weight, x.options());
    at::mul_out(wo, weight, ctx.weight(prefix + "wo_a.weight_scale"));
    const auto projected = at::einsum("tgk,gnk->tgn", {mixed.view({tokens, groups, -1}), wo.view({groups, rank, -1})});
    auto output = linear(ctx, projected.flatten(1), prefix + "wo_b");
    next.length = total;
    cache = std::move(next);
    return output;
}

} // namespace infinilm::models::deepseek_v4
