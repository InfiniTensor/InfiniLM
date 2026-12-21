#pragma once
#include "attention_ops.hpp"
#include "global_cache.hpp"
#include <base/cast.h>
#include <base/gemm.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>

namespace infinilm::v2::deepseek_v41 {

// Projection weights use the checkpoint's [out,in] layout. Keep the
// compressor accumulation and the cross-chunk carry in FP32, then round
// before normalization. The index key is derived BEFORE latent rotation.
struct CompressionWeights {
    runtime::Tensor kv, gate, norm, index, index_norm;
};

class LatentProjection {
    using Tensor = runtime::Tensor;
    using D = runtime::DataType;
    Tensor raw_, gate_, pooled_, rounded_, latent_, key_, normalized_key_;
    float eps_;

    template <class Op, class... Args>
    static void run(runtime::Runtime &rt, const Args &...args) {
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(rt.device().type()), args...);
    }

    static void project(runtime::Runtime &rt, const Tensor &x, const Tensor &w, Tensor &out) {
        if (x->ndim() != 2 || w->ndim() != 2 || w->size(1) != x->size(1) || x->size(0) != out->size(0) || w->size(0) != out->size(1) || x->dtype() != D::kBFloat16 || w->dtype() != x->dtype() || !x->is_contiguous() || !w->is_contiguous()) {
            throw std::invalid_argument("invalid latent projection shape or dtype");
        }
        run<infini::ops::Gemm>(rt, x, w, std::optional<Tensor>{}, std::optional<float>{1.f},
                               std::optional<float>{0.f}, std::optional<int>{0}, std::optional<int>{1}, out);
    }

public:
    LatentProjection(runtime::Runtime &rt, size_t rows, size_t width, size_t index_dim, float eps)
        : eps_(eps) {
        auto alloc = [&](size_t d, D type) { return Tensor::empty(rt, {rows, d}, type); };
        raw_ = alloc(width, D::kFloat32);
        gate_ = alloc(width, D::kFloat32);
        pooled_ = alloc(width, D::kFloat32);
        rounded_ = alloc(width, D::kBFloat16);
        latent_ = alloc(width, D::kBFloat16);
        key_ = alloc(index_dim, D::kBFloat16);
        normalized_key_ = alloc(index_dim, D::kBFloat16);
    }

    void publish(runtime::Runtime &rt, GlobalCache &cache, size_t layer, const CompressionWeights &w,
                 const Tensor &x, const Tensor &slots, const Tensor &positions, Tensor &carry,
                 const Tensor &rope_positions, const Tensor &cos_sin, const Tensor &writes) {
        if ((cache.ratio(layer) == 2) != bool(w.gate) || cos_sin->ndim() != 2 || !cos_sin->size(1) || cos_sin->size(1) % 2 || cos_sin->size(1) > std::min(latent_->size(1), key_->size(1)) || rope_positions->ndim() != 1 || rope_positions->size(0) != raw_->size(0) || rope_positions->dtype() != D::kInt64 || !rope_positions->is_contiguous()) {
            throw std::invalid_argument("invalid compression gate or rotary inputs");
        }
        project(rt, x, w.kv, raw_);
        if (w.gate) {
            project(rt, x, w.gate, gate_);
            pool_pairs(rt, raw_, gate_, slots, positions, carry, pooled_);
        }
        run<infini::ops::Cast>(rt, w.gate ? pooled_ : raw_, rounded_);
        run<infini::ops::RmsNorm>(rt, rounded_, w.norm, eps_, latent_);
        project(rt, latent_, w.index, key_);
        run<infini::ops::RmsNorm>(rt, key_, w.index_norm, eps_, normalized_key_);
        for (auto t : {latent_, normalized_key_}) {
            const int64_t d = t->size(1);
            run<infini::ops::RotaryEmbedding>(rt, rope_positions, t, std::optional<Tensor>{},
                                              cos_sin, d, false, d - int64_t(cos_sin->size(1)), false);
        }
        cache.publish(rt, layer, writes, latent_, normalized_key_);
    }
};
} // namespace infinilm::v2::deepseek_v41
