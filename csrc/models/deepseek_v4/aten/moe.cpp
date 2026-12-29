#include "../request.hpp"
#include "decoder.hpp"

#include <climits>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace infinilm::models::deepseek_v4 {
namespace {

// TN v2 stores 16 low nibbles followed logically by 16 high nibbles.
at::Tensor unpack_tn_v2(const at::Tensor &weight) {
    const auto blocks = weight.view({weight.size(0), -1, 16});
    const auto lo = at::bitwise_right_shift(at::bitwise_left_shift(blocks, 4), 4);
    const auto hi = at::bitwise_right_shift(blocks, 4);
    return at::cat({lo, hi}, -1).flatten(1);
}

at::Tensor clipped_swiglu(const Context &ctx, const at::Tensor &gate, const at::Tensor &up) {
    const auto limit = ctx.config.at("swiglu_limit").get<double>();
    const auto activate = ctx.request ? ctx.request->clipped_swiglu : nullptr;
    if (activate && gate.dim() == 2 && gate.numel() <= INT_MAX && gate.sizes() == up.sizes() && gate.device() == up.device() && gate.get_device() == ctx.request->device && gate.scalar_type() == at::kBFloat16 && up.scalar_type() == at::kBFloat16 && gate.is_contiguous() && up.is_contiguous() && limit >= std::numeric_limits<float>::min() && limit <= std::numeric_limits<float>::max()) {
        auto out = at::empty_like(gate);
        TORCH_CHECK(activate(ctx.request->owner, out.data_ptr(), gate.data_ptr(), up.data_ptr(),
                             gate.size(0), gate.size(1), static_cast<float>(limit)),
                    "InfiniOps ClippedSwiglu failed");
        return out;
    }
    return (at::silu(gate.to(at::kFloat).clamp_max(limit)) * up.to(at::kFloat).clamp(-limit, limit)).to(gate.scalar_type());
}

at::Tensor expert(const Context &ctx, const at::Tensor &x, const std::string &prefix, bool packed) {
    const auto gate = linear(ctx, x, prefix + "w1", packed);
    const auto up = linear(ctx, x, prefix + "w3", packed);
    return linear(ctx, clipped_swiglu(ctx, gate, up), prefix + "w2", packed);
}

} // namespace

at::Tensor linear(const Context &ctx, const at::Tensor &x, const std::string &name, bool packed) {
    auto weight = ctx.weight(name + ".weight");
    auto scales = ctx.weight(name + ".weight_scale").view({1, -1});
    // Small routed batches can share the packed TN v2 projection. This
    // avoids unpacking each expert and padding the input to 17 rows.
    // Only fall back before submission, never retry a failed device call.
    const auto project = ctx.request ? (packed ? ctx.request->i4_projection : ctx.request->i8_projection) : nullptr;
    if (project && x.dim() == 2 && x.is_contiguous() && (x.size(0) == 1 || (packed && x.size(0) > 1 && x.size(0) < 17))) {
        const auto k = x.size(1), n = weight.size(0);
        TORCH_CHECK(x.scalar_type() == at::kBFloat16 && weight.dim() == 2 && weight.scalar_type() == at::kChar && weight.is_contiguous() && weight.size(1) * (packed ? 2 : 1) == k && scales.scalar_type() == at::kFloat && scales.numel() == n && scales.is_contiguous(),
                    "Invalid quantized projection: ", name);
        auto out = at::empty({x.size(0), n}, x.options());
        TORCH_CHECK(project(ctx.request->owner, out.data_ptr(), x.data_ptr(), weight.data_ptr(),
                            scales.data_ptr(), x.size(0), n, k),
                    "InfiniOps GEMV failed: ", name);
        return out;
    }
    if (packed) {
        weight = unpack_tn_v2(weight);
        scales = scales * 18; // TN v2 per-channel packing quantizes INT8 / 18.
    }
    const auto input = x.to(at::kFloat);
    const auto xs = (input.abs().amax(-1, true) / 127).clamp_min(1e-8);
    auto q = (input / xs).round().clamp(-127, 127).to(at::kChar);
    // CoreX INT8 matrix multiplication requires at least 17 input rows.
    if (q.is_cuda() && q.size(0) < 17) {
        q = at::constant_pad_nd(q, {0, 0, 0, 17 - q.size(0)});
    }
    auto acc = at::_int_mm(q.contiguous(), weight.t()).narrow(0, 0, x.size(0));
    return (acc.to(at::kFloat) * xs * scales).to(x.scalar_type());
}

at::Tensor moe(const Context &ctx, const at::Tensor &x, const at::Tensor &ids, int layer) {
    const auto prefix = "layers." + std::to_string(layer) + ".ffn.";
    const auto topk = ctx.config.at("num_experts_per_tok").get<int64_t>();
    const auto gate = ctx.weight(prefix + "gate.weight").to(at::kFloat);
    const auto scores = at::softplus(at::linear(x.to(at::kFloat), gate)).sqrt();
    at::Tensor indices;
    if (layer < ctx.config.at("num_hash_layers").get<int>()) {
        indices = ctx.weight(prefix + "gate.tid2eid").index_select(0, ids);
    } else {
        const auto ranked = scores + ctx.weight(prefix + "gate.bias");
        indices = std::get<1>(ranked.topk(topk));
    }

    // One host read for all expert boundaries. Keep the permutation, scores
    // and activations on the device and visit only locally owned experts.
    auto [sorted, order] = indices.flatten().sort();
    const auto host = sorted.cpu();
    const auto *experts = host.const_data_ptr<int64_t>();
    const auto count = host.numel();
    if (count && (experts[0] < 0 || experts[count - 1] >= gate.size(0))) {
        throw std::invalid_argument("DeepSeek V4 expert ID outside the routing table");
    }
    const auto weights = scores.gather(1, indices);
    const auto normalized = weights / weights.sum(1, true) * ctx.config.at("routed_scaling_factor").get<double>();
    const auto coeff = normalized.flatten().index_select(0, order).unsqueeze(1);
    const auto rows = at::floor_divide(order, topk);

    // The caller all-reduces FP32 partials. Include the shared expert once.
    auto out = ctx.rank == 0 ? expert(ctx, x, prefix + "shared_experts.", false).to(at::kFloat)
                             : at::zeros_like(x, x.options().dtype(at::kFloat));
    for (int64_t first = 0; first < count;) {
        const auto id = experts[first];
        auto end = first + 1;
        while (end < count && experts[end] == id) {
            ++end;
        }
        if (id % ctx.size == ctx.rank) {
            const auto tokens = rows.narrow(0, first, end - first);
            const auto name = prefix + "experts." + std::to_string(id) + ".";
            const auto y = expert(ctx, x.index_select(0, tokens), name, true);
            out.index_add_(0, tokens, y.to(at::kFloat) * coeff.narrow(0, first, end - first));
        }
        first = end;
    }
    return out;
}

} // namespace infinilm::models::deepseek_v4
