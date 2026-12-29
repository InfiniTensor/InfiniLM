#include "decoder.hpp"
#include "../request.hpp"
#include "cache.hpp"

#include <c10/core/StreamGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdio>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::deepseek_v4 {

struct CacheState {
    int64_t length = 0;
    int device = -1;
    std::vector<LayerCache> layers;
};

extern "C" void infinilm_dsv4_release(CacheState *state) noexcept {
    delete state;
}

at::Tensor rms(const at::Tensor &x, double eps, const at::Tensor &weight) {
    auto y = at::rms_norm(x.to(at::kFloat), {x.size(-1)}, std::nullopt, eps);
    if (weight.defined()) {
        y = y * weight;
    }
    return y.to(x.scalar_type());
}

namespace {

at::ScalarType scalar_type(Storage value) {
    switch (value) {
    case Storage::BF16:
        return at::kBFloat16;
    case Storage::F32:
        return at::kFloat;
    case Storage::I8:
        return at::kChar;
    case Storage::I64:
        return at::kLong;
    }
    throw std::invalid_argument("invalid DeepSeek V4 parameter type");
}

// Hyper-connections combine four residual streams. The final head uses
// only the input gates, without a post gate or a Sinkhorn matrix.
struct Mix {
    at::Tensor input, post, residual;
};

Mix mix(const Context &ctx, const at::Tensor &residual, const std::string &name, bool head = false) {
    const auto n = residual.size(1);
    const double eps = ctx.config.at("hc_eps");
    const auto x = residual.to(at::kFloat);
    const auto logits = at::linear(rms(x.flatten(1), ctx.config.at("rms_norm_eps")), ctx.weight(name + "_fn"));
    const auto base = ctx.weight(name + "_base");
    const auto scale = ctx.weight(name + "_scale");
    auto pre = (logits.slice(1, 0, n) * scale[0] + base.slice(0, 0, n)).sigmoid() + eps;
    auto input = (pre.unsqueeze(2) * x).sum(1).to(residual.scalar_type());
    if (head) {
        return {input, {}, {}};
    }
    auto post = 2 * (logits.slice(1, n, 2 * n) * scale[1] + base.slice(0, n, 2 * n)).sigmoid();
    auto matrix = (logits.slice(1, 2 * n) * scale[2] + base.slice(0, 2 * n)).view({-1, n, n});
    matrix = matrix.softmax(-1) + eps;
    const int iterations = ctx.config.at("hc_sinkhorn_iters");
    const auto normalize = ctx.request ? ctx.request->sinkhorn_iterations : nullptr;
    if (normalize && n == 4 && iterations > 0 && eps >= std::numeric_limits<float>::min() && eps <= 1.0 && matrix.scalar_type() == at::kFloat && matrix.is_contiguous() && matrix.get_device() == ctx.request->device) {
        auto out = at::empty_like(matrix);
        TORCH_CHECK(normalize(ctx.request->owner, out.data_ptr(), matrix.data_ptr(), matrix.size(0), eps, iterations),
                    "InfiniOps SinkhornIterations failed");
        matrix = std::move(out);
    } else {
        matrix /= matrix.sum(1, true) + eps;
        for (int i = 1; i < iterations; ++i) {
            matrix /= matrix.sum(2, true) + eps;
            matrix /= matrix.sum(1, true) + eps;
        }
    }
    return {input, post.unsqueeze(2), at::bmm(matrix.transpose(1, 2), x)};
}

void decode(const Request &r, CacheState &state_cache) {
    c10::InferenceMode mode;
    at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
    const auto stream = c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(r.stream), r.device);
    c10::StreamGuard guard(stream.unwrap());
    const auto cfg = nlohmann::json::parse(r.config);
    const auto opts = at::TensorOptions().device(at::kCUDA, r.device);
    Context ctx{cfg, r.rank, r.size, [&](const std::string &key) {
                    WeightView w{};
                    if (!r.lookup(r.owner, key.c_str(), &w)) {
                        throw std::invalid_argument("missing or invalid weight: " + key);
                    }
                    return at::from_blob(w.data, at::IntArrayRef(w.shape, w.ndim), opts.dtype(scalar_type(w.dtype)));
                },
                &r};
    auto ids = at::from_blob(const_cast<int64_t *>(r.tokens), {r.length}, at::kLong).to(opts.dtype(at::kLong));
    const int64_t streams = cfg.at("hc_mult");
    const int64_t width = cfg.at("hidden_size");
    const int64_t vocab = cfg.at("vocab_size");
    const int layers = cfg.at("num_hidden_layers");
    if (r.past) {
        if (!r.previous || r.previous->length != r.past || r.previous->device != r.device || r.previous->layers.size() != static_cast<size_t>(layers)) {
            throw std::invalid_argument("V4 cache does not match the current prefix");
        }
        // Only copy handles. Attention replaces tensors instead of mutating
        // the storage still referenced by the committed cache.
        state_cache.layers = r.previous->layers;
    } else {
        state_cache.layers.resize(layers);
    }
    state_cache.device = r.device;
    state_cache.length = r.past + r.length;
    const double eps = cfg.at("rms_norm_eps");
    auto state = ctx.weight("embed.weight").index_select(0, ids).unsqueeze(1).expand({-1, streams, -1});
    auto partial = at::from_blob(r.partial, {r.length, width}, opts.dtype(at::kFloat));
    ChunkRotary rotary{r.past};
    for (int layer = 0; layer < layers; ++layer) {
        const auto prefix = "layers." + std::to_string(layer) + ".";
        for (bool ffn : {false, true}) {
            const std::string block = ffn ? "ffn" : "attn";
            auto hc = mix(ctx, state, prefix + "hc_" + block);
            auto x = rms(hc.input, eps, ctx.weight(prefix + block + "_norm.weight"));
            at::Tensor output;
            if (ffn) {
                partial.copy_(moe(ctx, x, ids, layer));
                if (!r.reduce(r.owner)) {
                    throw std::runtime_error("expert reduction failed");
                }
                output = partial.to(at::kBFloat16);
            } else {
                output = attention(ctx, x, layer, state_cache.layers[layer], rotary);
            }
            state = (hc.residual + hc.post * output.to(at::kFloat).unsqueeze(1)).to(at::kBFloat16);
        }
    }
    if (!r.logits) {
        return;
    }
    auto head = mix(ctx, state.narrow(0, r.length - 1, 1), "hc_head", true);
    auto x = rms(head.input, eps, ctx.weight("norm.weight"));
    auto logits = at::from_blob(r.logits, {1, vocab}, opts.dtype(at::kBFloat16));
    at::mm_out(logits, x, ctx.weight("head.weight").t());
}
} // namespace

extern "C" bool infinilm_dsv4_forward_v8(const Request *request, CacheState **next, char *error, size_t capacity) noexcept {
    try {
        auto state = std::make_unique<CacheState>();
        decode(*request, *state);
        *next = state.release();
        return true;
    } catch (const std::exception &e) {
        std::snprintf(error, capacity, "%s", e.what());
    } catch (...) {
        std::snprintf(error, capacity, "DeepSeek V4 backend failure");
    }
    return false;
}

} // namespace infinilm::models::deepseek_v4
