#include "gemma4_multimodal_embedder.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../models/models_registry.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <infini/ops.h>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4_unified {

Gemma4VisionEmbedder::Gemma4VisionEmbedder(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    const auto &json = model_config->get_config_json();
    const size_t patch_hidden = 6912; // measured from checkpoint
    const size_t hidden = json.value("mm_embed_dim", 3840);
    const size_t pos_size = json.value("mm_posemb_size", 1120);

    patch_ln1_weight_ = this->bind_weight("patch_ln1.weight",
                                          infinilm::weights::Weight(runtime, {patch_hidden}, dtype));
    patch_ln1_bias_ = this->bind_weight("patch_ln1.bias",
                                        infinilm::weights::Weight(runtime, {patch_hidden}, dtype));
    patch_dense_weight_ = this->bind_weight("patch_dense.weight",
                                            infinilm::weights::Weight(runtime, {hidden, patch_hidden}, dtype));
    patch_dense_bias_ = this->bind_weight("patch_dense.bias",
                                          infinilm::weights::Weight(runtime, {hidden}, dtype));
    patch_ln2_weight_ = this->bind_weight("patch_ln2.weight",
                                          infinilm::weights::Weight(runtime, {hidden}, dtype));
    patch_ln2_bias_ = this->bind_weight("patch_ln2.bias",
                                        infinilm::weights::Weight(runtime, {hidden}, dtype));
    pos_embedding_ = this->bind_weight("pos_embedding",
                                       infinilm::weights::Weight(runtime, {pos_size, 2, hidden}, dtype));
    pos_norm_weight_ = this->bind_weight("pos_norm.weight",
                                         infinilm::weights::Weight(runtime, {hidden}, dtype));
    pos_norm_bias_ = this->bind_weight("pos_norm.bias",
                                       infinilm::weights::Weight(runtime, {hidden}, dtype));
}

// ---- P1 vision embedder forward (HF-exact) -------------------------------
// Reference: modeling_gemma4_unified.py Gemma4UnifiedVisionEmbedder.forward
//            (t_model.py:845-870)
//
// HF op sequence (all LayerNorms are torch.nn.LayerNorm, eps=1e-5, WITH bias;
// NOT RMSNorm and NOT config.rms_norm_eps=1e-6):
//   pixel_values -> patch_ln1(6912) -> patch_dense(6912->3840) -> patch_ln2
//   -> + factorized posemb: clamped=posids.clamp(min=0), valid=(posids!=-1),
//        pos_embs = (pos_embedding[clamped, axes] * valid).sum(-2)
//   -> pos_norm(3840) -> [multimodal_embedder: RMSNorm -> Linear (projector)]
//
// This returns LAST_HIDDEN_STATE (after pos_norm), consumed by the already
// implemented Gemma4MultimodalProjector::forward (RMSNorm -> Linear).
//
// Framework ops: pinned libinfiniops.so has LayerNorm/Embedding/Mul/Add/Gemm
// but NOT IndexSelect/Take/Sum.  We gather pos_embedding viewed as
// [pos_size*2, hidden] via Embedding (index = clamped*2+axis), mask with Mul,
// and combine the two axes with Add -- equivalent to HF's sum(-2).

namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Shape;
using infinilm::runtime::Tensor;

// Standard LayerNorm(x*w + b) over the last dim, HF eps=1e-5.
// The pinned libinfiniops.so only ships a CUDA LayerNorm provider; on CPU we
// compute the identical standard-LayerNorm math on the host in float32 and
// round back to the tensor dtype.  GPU keeps the native op.
static Tensor vision_ln(Runtime &runtime, const Tensor &x,
                        const Tensor &w, const Tensor &b) {
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
#if defined(INFINI_OPS_HAS_LAYER_NORM)
    if (runtime.device().type() != Device::Type::kCpu) {
        infinilm::execution::submit<infini::ops::LayerNorm>(
            runtime, infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
            x, w, std::optional<Tensor>{b}, 1e-5f, y);
        return y;
    }
#else
    if (runtime.device().type() != Device::Type::kCpu) {
        throw std::runtime_error("LayerNorm is not available for this device in this InfiniOps build");
    }
#endif
    // CPU fallback: standard LayerNorm, float accumulation, eps=1e-5.
    const size_t n = x->size(x->ndim() - 1);
    const size_t rows = x->numel() / n;
    const auto dtype = x->dtype();
    auto read = [&](const std::byte *ptr, size_t i) -> float {
        if (dtype == DataType::kBFloat16) {
            return infini::rt::BFloat16{*reinterpret_cast<const uint16_t *>(ptr + i * 2)}.ToFloat();
        }
        if (dtype == DataType::kFloat16) {
            return infini::rt::Float16{*reinterpret_cast<const uint16_t *>(ptr + i * 2)}.ToFloat();
        }
        return *reinterpret_cast<const float *>(ptr + i * 4);
    };
    auto write = [&](std::byte *ptr, size_t i, float v) {
        if (dtype == DataType::kBFloat16) {
            *reinterpret_cast<uint16_t *>(ptr + i * 2) = infini::rt::BFloat16::FromFloat(v).bits;
        } else if (dtype == DataType::kFloat16) {
            *reinterpret_cast<uint16_t *>(ptr + i * 2) = infini::rt::Float16::FromFloat(v).bits;
        } else {
            *reinterpret_cast<float *>(ptr + i * 4) = v;
        }
    };
    const std::byte *xp = x->data(), *wp = w->data(), *bp = b->data();
    std::byte *yp = y->data();
    for (size_t r = 0; r < rows; ++r) {
        double mean = 0.0;
        for (size_t c = 0; c < n; ++c) {
            mean += read(xp + r * n * (dtype == DataType::kBFloat16 ? 2 : 4), c);
        }
        mean /= static_cast<double>(n);
        double var = 0.0;
        for (size_t c = 0; c < n; ++c) {
            const float v = read(xp + r * n * (dtype == DataType::kBFloat16 ? 2 : 4), c);
            var += (v - mean) * (v - mean);
        }
        var /= static_cast<double>(n);
        const float inv = static_cast<float>(1.0 / std::sqrt(var + 1e-5));
        for (size_t c = 0; c < n; ++c) {
            const size_t off = (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) ? 2 : 4;
            const float v = read(xp + r * n * off, c);
            const float norm = (v - static_cast<float>(mean)) * inv;
            write(yp + r * n * off, c, norm * read(wp, c) + read(bp, c));
        }
    }
    return y;
}

static Tensor vision_add(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto y = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, y);
    return y;
}

static Tensor vision_mul(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto y = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, y);
    return y;
}

static Tensor vision_embedding(Runtime &runtime, const Tensor &weight2d,
                               const Tensor &idx) {
    Shape out_shape = idx->shape();
    out_shape.push_back(weight2d->size(1));
    auto out = Tensor::empty(runtime, out_shape, weight2d->dtype());
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        idx->contiguous(runtime), weight2d, out);
    return out;
}

static Tensor bf16_from_host(Runtime &runtime, const Shape &shape,
                             const std::vector<float> &values) {
    const DataType dt = std::getenv("VISION_XCHECK_F32") ? DataType::kFloat32 : DataType::kBFloat16;
    auto t = Tensor::empty(runtime, shape, dt);
    if (dt == DataType::kFloat32) {
        runtime.memcpyH2D(t->data(), values.data(), values.size() * sizeof(float), false);
    } else {
        std::vector<infini::rt::BFloat16> bf16(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            bf16[i] = infini::rt::BFloat16::FromFloat(values[i]);
        }
        runtime.memcpyH2D(t->data(), bf16.data(), bf16.size() * sizeof(infini::rt::BFloat16), false);
    }
    return t;
}

static Tensor i64_from_host(Runtime &runtime, const Shape &shape,
                            const std::vector<int64_t> &values) {
    auto t = Tensor::empty(runtime, shape, DataType::kInt64);
    runtime.memcpyH2D(t->data(), values.data(), values.size() * sizeof(int64_t), false);
    return t;
}

// Debug-only: dump intermediates when VISION_XCHECK_DUMP is set.
static void dump_tensor(const Tensor &t, const char *name) {
    if (!std::getenv("VISION_XCHECK_DUMP")) {
        return;
    }
    std::string path = std::string("/data/ref/vision_xcheck/cpp_") + name + ".f32";
    // CPU path: tensors are CPU-resident; read data directly.
    const size_t n = t->numel();
    std::vector<float> dst(n);
    if (t->dtype() == DataType::kFloat32) {
        std::memcpy(dst.data(), t->data(), n * sizeof(float));
    } else {
        const auto *src = reinterpret_cast<const uint16_t *>(t->data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = infini::rt::BFloat16{src[i]}.ToFloat();
        }
    }
    std::ofstream of(path, std::ios::binary);
    of.write(reinterpret_cast<const char *>(dst.data()), n * sizeof(float));
}

} // namespace

infinilm::runtime::Tensor Gemma4VisionEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &patches) const {
    // Backward-compatible 2-arg entry: assume ONE image whose P patches form
    // a row-major grid of width ceil(sqrt(P)).  Padding (-1,-1) is not
    // expressible here; use the 3-arg overload for HF-exact behaviour.
    Shape ids_shape = patches->shape();
    ids_shape.back() = 2; // (..., P, 2)
    size_t total = 1;
    for (size_t d = 0; d < ids_shape.size(); ++d) {
        total *= ids_shape[d];
    }
    const size_t P = ids_shape[ids_shape.size() - 2];
    const size_t W = static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(P))));
    std::vector<int64_t> ids(total);
    const size_t per_patch = 2;
    for (size_t i = 0; i < total / per_patch; ++i) {
        const size_t idx = i % P;
        ids[i * 2 + 0] = static_cast<int64_t>(idx % W);
        ids[i * 2 + 1] = static_cast<int64_t>(idx / W);
    }
    auto pos_ids = i64_from_host(runtime, ids_shape, ids);
    return forward(runtime, patches, pos_ids);
}

infinilm::runtime::Tensor Gemma4VisionEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &patches,
    const infinilm::runtime::Tensor &image_position_ids) const {
    runtime.assertOwnerThread();

    // ---- Step 1: patch MLP -------------------------------------------------
    // Optional F32 cross-check mode (VISION_XCHECK_F32): mirror HF float32
    // math to separate algorithmic differences from bf16 rounding.
    Tensor w1 = patch_ln1_weight_, b1 = patch_ln1_bias_;
    Tensor dw = patch_dense_weight_.tensor(), db = patch_dense_bias_.tensor();
    Tensor w2 = patch_ln2_weight_, b2 = patch_ln2_bias_;
    Tensor pew = pos_embedding_.tensor(), pnw = pos_norm_weight_, pnb = pos_norm_bias_;
    Tensor work = patches;
    if (std::getenv("VISION_XCHECK_F32")) {
        auto to_f32 = [&](const Tensor &src) {
            auto dst = Tensor::empty(runtime, src->shape(), DataType::kFloat32);
            const size_t n = src->numel();
            float *dp = reinterpret_cast<float *>(dst->data());
            if (src->dtype() == DataType::kFloat32) {
                std::memcpy(dp, src->data(), n * sizeof(float));
            } else {
                const auto *sp = reinterpret_cast<const uint16_t *>(src->data());
                for (size_t i = 0; i < n; ++i) {
                    dp[i] = infini::rt::BFloat16{sp[i]}.ToFloat();
                }
            }
            return dst;
        };
        work = to_f32(patches);
        w1 = to_f32(patch_ln1_weight_);
        b1 = to_f32(patch_ln1_bias_);
        dw = to_f32(patch_dense_weight_);
        db = to_f32(patch_dense_bias_);
        w2 = to_f32(patch_ln2_weight_);
        b2 = to_f32(patch_ln2_bias_);
        pew = to_f32(pos_embedding_);
        pnw = to_f32(pos_norm_weight_);
        pnb = to_f32(pos_norm_bias_);
    }
    auto h = vision_ln(runtime, work, w1, b1);
    dump_tensor(h, "h_ln1");
    // patch_dense: Linear(6912 -> 3840, bias=true), using the framework's
    // dense_projection so weight layout/Gemm/Bias are identical to Linear.
    h = infinilm::layers::linear::dense_projection(
        runtime, h, dw, std::optional<Tensor>{db});
    dump_tensor(h, "h_dense");
    h = vision_ln(runtime, h, w2, b2);
    dump_tensor(h, "h_ln2");

    // ---- Step 2: factorized 2-D positional embedding -----------------------
    // image_position_ids: (..., 2).  For each patch gather two rows from
    // pos_embedding viewed as [pos_size*2, hidden]:
    //     flat = clamp(pos, min=0) * 2 + axis   (axis = 0, 1)
    // apply valid = (pos != -1), then add the two axes (HF sum(-2)).
    const size_t hidden_dim = pos_norm_weight_->size(0);
    const size_t pos_size = pos_embedding_->size(0);

    // Position ids are tiny (B*P*2 int64); read them back for index/mask
    // construction on the host (CPU inference path).
    auto pos_host = image_position_ids->to(runtime, Device::Type::kCpu);
    const int64_t *p = reinterpret_cast<const int64_t *>(pos_host->data());
    const size_t num_pos = image_position_ids->numel();

    Shape idx_shape = image_position_ids->shape();
    idx_shape.pop_back();
    std::vector<int64_t> idx0(num_pos / 2), idx1(num_pos / 2);
    std::vector<float> valid0(num_pos / 2), valid1(num_pos / 2);
    for (size_t i = 0; i < num_pos / 2; ++i) {
        const int64_t x = p[i * 2 + 0];
        const int64_t y = p[i * 2 + 1];
        const bool vx = (x != -1), vy = (y != -1);
        const int64_t cx = vx ? x : 0;
        const int64_t cy = vy ? y : 0;
        if (cx < 0 || cy < 0 || static_cast<size_t>(cx) >= pos_size || static_cast<size_t>(cy) >= pos_size) {
            throw std::out_of_range("Gemma4VisionEmbedder: image_position_ids out of range");
        }
        idx0[i] = cx * 2 + 0;
        idx1[i] = cy * 2 + 1;
        valid0[i] = vx ? 1.0f : 0.0f;
        valid1[i] = vy ? 1.0f : 0.0f;
    }

    auto pos2d = pew->view({pos_size * 2, hidden_dim});
    Shape emb_shape = idx_shape;
    emb_shape.push_back(hidden_dim);
    Shape valid_shape = idx_shape;
    valid_shape.push_back(1);

    auto e0 = vision_embedding(runtime, pos2d, i64_from_host(runtime, idx_shape, idx0))->view(emb_shape);
    auto e1 = vision_embedding(runtime, pos2d, i64_from_host(runtime, idx_shape, idx1))->view(emb_shape);
    auto v0 = bf16_from_host(runtime, valid_shape, valid0);
    auto v1 = bf16_from_host(runtime, valid_shape, valid1);
    auto posemb = vision_add(runtime, vision_mul(runtime, e0, v0),
                             vision_mul(runtime, e1, v1));
    dump_tensor(posemb, "pe");

    auto with_pos = vision_add(runtime, h, posemb);
    dump_tensor(with_pos, "h_plus_pe");
    auto result = vision_ln(runtime, with_pos, pnw, pnb);
    dump_tensor(result, "final");
    return result;
}

Gemma4MultimodalProjector::Gemma4MultimodalProjector(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    bool vision)
    : vision_(vision) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    const size_t in = vision ? 3840 : 640;
    const size_t out = 3840;
    projection_ = this->bind_child(
        "embedding_projection",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, in, out, false, dtype));
}

// HF Gemma4UnifiedMultimodalEmbedder.forward (t_model.py:899-910):
//   embs_normed = RMSNorm(scale-free, eps=1e-6)  # Gemma4UnifiedRMSNorm(with_scale=False)
//   return embedding_projection(embs_normed)
// The RMSNorm computes in float32, has NO weight/bias (scale-free), then casts
// back to the input dtype.  The framework RMSNorm layer always multiplies by a
// weight, so on CPU we compute the identical math on the host (mirrors the
// vision_ln fallback above); on GPU we feed an all-ones weight to the native
// RmsNorm op with the same eps.  Omitting this step was a real correctness bug:
// it changed the projected audio/image soft tokens by ~98% / ~1283% relative.
static Tensor multimodal_rmsnorm_sf(Runtime &runtime, const Tensor &x,
                                    double eps = 1e-6) {
    const auto dtype = x->dtype();
    const size_t n = x->size(x->ndim() - 1);
    const size_t rows = x->numel() / n;
    auto y = Tensor::empty(runtime, x->shape(), dtype);
    if (runtime.device().type() != Device::Type::kCpu) {
        // scale-free == multiply by all-ones weight.  Tensor::ones has no
        // Runtime parameter, so build the weight explicitly on this runtime.
        auto ones = Tensor::empty(runtime, {n}, dtype);
        std::vector<float> ones_host(n, 1.0f);
        std::vector<infini::rt::BFloat16> ones_bf16;
        if (dtype == DataType::kBFloat16) {
            ones_bf16.resize(n);
            for (size_t i = 0; i < n; ++i) {
                ones_bf16[i] = infini::rt::BFloat16::FromFloat(1.0f);
            }
            runtime.memcpyH2D(ones->data(), ones_bf16.data(), ones_bf16.size() * sizeof(infini::rt::BFloat16), false);
        } else if (dtype == DataType::kFloat16) {
            std::vector<infini::rt::Float16> ones_f16(n, infini::rt::Float16::FromFloat(1.0f));
            runtime.memcpyH2D(ones->data(), ones_f16.data(), ones_f16.size() * sizeof(infini::rt::Float16), false);
        } else {
            runtime.memcpyH2D(ones->data(), ones_host.data(), ones_host.size() * sizeof(float), false);
        }
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            x, ones, static_cast<float>(eps), y);
        return y;
    }
    // CPU host fallback: HF float32 math, x / sqrt(mean(x^2) + eps), no scale.
    constexpr size_t kBf16 = 2, kF32 = 4;
    const size_t off = (dtype == DataType::kBFloat16 || dtype == DataType::kFloat16) ? kBf16 : kF32;
    auto read = [&](const std::byte *ptr, size_t i) -> float {
        if (dtype == DataType::kBFloat16) {
            return infini::rt::BFloat16{*reinterpret_cast<const uint16_t *>(ptr + i * kBf16)}.ToFloat();
        }
        if (dtype == DataType::kFloat16) {
            return infini::rt::Float16{*reinterpret_cast<const uint16_t *>(ptr + i * kBf16)}.ToFloat();
        }
        return *reinterpret_cast<const float *>(ptr + i * kF32);
    };
    auto write = [&](std::byte *ptr, size_t i, float v) {
        if (dtype == DataType::kBFloat16) {
            *reinterpret_cast<uint16_t *>(ptr + i * kBf16) = infini::rt::BFloat16::FromFloat(v).bits;
        } else if (dtype == DataType::kFloat16) {
            *reinterpret_cast<uint16_t *>(ptr + i * kBf16) = infini::rt::Float16::FromFloat(v).bits;
        } else {
            *reinterpret_cast<float *>(ptr + i * kF32) = v;
        }
    };
    const std::byte *xp = x->data();
    std::byte *yp = y->data();
    for (size_t r = 0; r < rows; ++r) {
        const std::byte *row = xp + r * n * off;
        double ms = 0.0;
        for (size_t c = 0; c < n; ++c) {
            const float v = read(row, c);
            ms += static_cast<double>(v) * static_cast<double>(v);
        }
        ms /= static_cast<double>(n);
        const float inv = static_cast<float>(1.0 / std::sqrt(ms + eps));
        for (size_t c = 0; c < n; ++c) {
            write(yp + r * n * off, c, read(row, c) * inv);
        }
    }
    return y;
}

infinilm::runtime::Tensor Gemma4MultimodalProjector::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &embeddings) const {
    // HF: RMSNorm(scale-free, eps=1e-6) -> Linear.  Vision and audio both use
    // this projector, so the fix covers both modalities in one place.
    auto e = multimodal_rmsnorm_sf(runtime, embeddings, 1e-6);
    return projection_->forward(runtime, e);
}

} // namespace infinilm::models::gemma4_unified
