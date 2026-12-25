#include "gemma4_vision.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../runtime/custom_types.h"

#include <base/cast.h>
#include <base/clamp.h>
#include <base/gemm.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

namespace infinilm::models::gemma4 {
namespace {

using layers::RMSNorm;
using layers::linear::ReplicatedLinear;
using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;

template <class Op, class... Args>
void run(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, device_only, Op::DefaultConfig(runtime.device().type()), args...);
}

Tensor fill(Runtime &runtime, const Shape &shape, DataType dtype, double value) {
    auto output = Tensor::empty(runtime, shape, dtype);
    run<infini::ops::Fill>(runtime, output, value, output);
    return output;
}

Tensor cast(Runtime &runtime, const Tensor &input, DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = Tensor::empty(runtime, input->shape(), dtype);
    run<infini::ops::Cast>(runtime, input->contiguous(runtime), output);
    return output;
}

Tensor add(Runtime &runtime, const Tensor &input, const Tensor &other, double alpha = 1.0) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    run<infini::ops::Add>(runtime, input, other, alpha, output);
    return output;
}

Tensor multiply(Runtime &runtime, const Tensor &input, const Tensor &other) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    run<infini::ops::Mul>(runtime, input, other, output);
    return output;
}

Tensor rms_norm(Runtime &runtime, const Tensor &input, const Tensor &weight, float eps) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    run<infini::ops::RmsNorm>(runtime, input, weight, eps, output);
    return output;
}

template <class Op, class = void>
struct HasOperatorFactory : std::false_type {};

template <class Op>
struct HasOperatorFactory<Op, std::void_t<decltype(sizeof(infini::ops::detail::OperatorFactory<Op>))>>
    : std::true_type {};

template <class Op>
Tensor clamp(Runtime &runtime, const Tensor &input, const Tensor &min, const Tensor &max) {
    if constexpr (HasOperatorFactory<Op>::value) {
        auto output = Tensor::empty(runtime, input->shape(), input->dtype());
        run<Op>(runtime, input, std::optional<Tensor>{min}, std::optional<Tensor>{max}, output);
        return output;
    } else {
        throw std::runtime_error("Gemma 4 clipped linears require the InfiniOps Clamp provider");
    }
}

Tensor gather(Runtime &runtime, const Tensor &indices, const Tensor &weight) {
    auto shape = indices->shape();
    shape.push_back(weight->size(1));
    auto output = Tensor::empty(runtime, shape, weight->dtype());
    run<infini::ops::Embedding>(runtime, indices, weight, output);
    return output;
}

Tensor upload_floats(Runtime &runtime, const Shape &shape, DataType dtype,
                     const std::vector<float> &values, bool parameter = false) {
    auto output = parameter ? Tensor::empty_parameter(runtime, shape, dtype)
                            : Tensor::empty(runtime, shape, dtype);
    if (dtype == DataType::kFloat32) {
        runtime.memcpyH2D(output->data(), values.data(), output->nbytes(), false);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> buffer(values.size());
        std::transform(values.begin(), values.end(), buffer.begin(), ::utils::cast<bf16_t, float>);
        runtime.memcpyH2D(output->data(), buffer.data(), output->nbytes(), false);
    } else {
        std::vector<fp16_t> buffer(values.size());
        std::transform(values.begin(), values.end(), buffer.begin(), ::utils::cast<fp16_t, float>);
        runtime.memcpyH2D(output->data(), buffer.data(), output->nbytes(), false);
    }
    return output;
}

Tensor axis_rope_table(Runtime &runtime, const VisionConfig &config, DataType dtype) {
    const auto spatial_dim = config.head_dim / 2;
    const auto pairs = spatial_dim / 2;
    std::vector<float> frequencies(pairs);
    for (size_t i = 0; i < pairs; ++i) {
        frequencies[i] = 1.0F / std::pow(static_cast<float>(config.rope_theta), static_cast<float>(2 * i) / spatial_dim);
    }
    std::vector<float> table(checked_product(config.position_embedding_size, config.head_dim));
    for (size_t pos = 0; pos < config.position_embedding_size; ++pos) {
        auto *row = table.data() + pos * config.head_dim;
        for (size_t i = 0; i < pairs; ++i) {
            const float angle = static_cast<float>(pos) * frequencies[i];
            row[i] = row[i + pairs] = std::cos(angle);
            row[i + spatial_dim] = row[i + spatial_dim + pairs] = std::sin(angle);
        }
    }
    return upload_floats(runtime, {config.position_embedding_size, config.head_dim}, dtype, table, true);
}

Tensor apply_axial_rope(Runtime &runtime, const Tensor &input,
                        const std::array<Tensor, 2> &coefficients, const Tensor &minus_one) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    const auto spatial_dim = input->size(2) / 2;
    const auto pairs = spatial_dim / 2;
    for (size_t axis = 0; axis < coefficients.size(); ++axis) {
        const auto channels = input->narrow({{2, axis * spatial_dim, spatial_dim}});
        const auto cos = coefficients[axis]->narrow({{1, 0, spatial_dim}})->unsqueeze(1);
        const auto sin = coefficients[axis]->narrow({{1, spatial_dim, spatial_dim}})->unsqueeze(1);
        auto rotated = Tensor::empty(runtime, channels->shape(), input->dtype());
        auto left = channels->narrow({{2, 0, pairs}});
        auto right = channels->narrow({{2, pairs, pairs}});
        rotated->narrow({{2, 0, pairs}})->copy_from(runtime, multiply(runtime, right, minus_one));
        rotated->narrow({{2, pairs, pairs}})->copy_from(runtime, left);
        auto y = add(runtime, multiply(runtime, channels, cos), multiply(runtime, rotated, sin));
        output->narrow({{2, axis * spatial_dim, spatial_dim}})->copy_from(runtime, y);
    }
    return output;
}

Tensor pool_indices(Runtime &runtime, const Tensor &positions, const VisionConfig &config, size_t soft_tokens) {
    const auto patches = positions->size(0);
    const auto k = config.pooling_kernel_size;
    const auto tile_size = checked_product(k, k);
    if (!soft_tokens || checked_product(soft_tokens, tile_size) != patches) {
        throw std::invalid_argument("Gemma 4 image span length does not match its patch count");
    }

    // Coordinates are input metadata. Model activations stay on the device.
    std::vector<int64_t> coords(checked_product(patches, 2));
    auto contiguous = positions->contiguous(runtime);
    runtime.memcpyD2H(coords.data(), contiguous->data(), contiguous->nbytes());
    size_t width = 0;
    for (size_t i = 0; i < patches; ++i) {
        const auto x = coords[2 * i];
        const auto y = coords[2 * i + 1];
        if (x < 0 || y < 0 || static_cast<uint64_t>(std::max(x, y)) >= config.position_embedding_size) {
            throw std::invalid_argument("Gemma 4 image needs valid, unpadded patch coordinates");
        }
        width = std::max(width, static_cast<size_t>(x) + 1);
    }
    if (width % k || patches % width || (patches / width) % k) {
        throw std::invalid_argument("Gemma 4 requires a rectangular patch grid tiled by the pooling kernel");
    }
    const auto height = patches / width;
    std::vector<int64_t> indices(patches, -1);
    for (size_t i = 0; i < patches; ++i) {
        const auto x = static_cast<size_t>(coords[2 * i]);
        const auto y = static_cast<size_t>(coords[2 * i + 1]);
        if (y >= height) {
            throw std::invalid_argument("Gemma 4 patch coordinates exceed the image grid");
        }
        const auto tile = (y / k) * (width / k) + x / k;
        const auto slot = tile * tile_size + (y % k) * k + x % k;
        if (indices[slot] >= 0) {
            throw std::invalid_argument("Gemma 4 received duplicate patch coordinates");
        }
        indices[slot] = static_cast<int64_t>(i);
    }
    auto output = Tensor::empty(runtime, {soft_tokens, tile_size}, DataType::kInt64);
    runtime.memcpyH2D(output->data(), indices.data(), output->nbytes(), false);
    return output;
}

} // namespace

ClippableLinear::ClippableLinear(Runtime &runtime, size_t input, size_t output, DataType dtype, bool clipped)
    : linear_(bind_child("linear", std::make_shared<ReplicatedLinear>(runtime, input, output, false, dtype))) {
    if (clipped) {
        input_min_ = bind_weight("input_min", weights::Weight(runtime, {1}, dtype));
        input_max_ = bind_weight("input_max", weights::Weight(runtime, {1}, dtype));
        output_min_ = bind_weight("output_min", weights::Weight(runtime, {1}, dtype));
        output_max_ = bind_weight("output_max", weights::Weight(runtime, {1}, dtype));
    }
}

Tensor ClippableLinear::forward(Runtime &runtime, const Tensor &input) const {
    auto x = input_min_ ? clamp<infini::ops::Clamp>(runtime, input, input_min_, input_max_) : input;
    auto output = linear_->forward(runtime, x);
    return output_min_ ? clamp<infini::ops::Clamp>(runtime, output, output_min_, output_max_) : output;
}

namespace {

class VisionAttention : public weights::ModelWeights {
public:
    VisionAttention(Runtime &runtime, const VisionConfig &config, DataType dtype)
        : config_(config) {
        const auto projection = [&](const char *name, size_t input, size_t output) {
            return bind_child(name, std::make_shared<ClippableLinear>(
                                        runtime, input, output, dtype, config.use_clipped_linears));
        };
        const auto q_width = config.num_attention_heads * config.head_dim;
        const auto kv_width = config.num_key_value_heads * config.head_dim;
        q_proj_ = projection("q_proj", config.hidden_size, q_width);
        k_proj_ = projection("k_proj", config.hidden_size, kv_width);
        v_proj_ = projection("v_proj", config.hidden_size, kv_width);
        o_proj_ = projection("o_proj", q_width, config.hidden_size);
        q_norm_ = bind_child("q_norm", std::make_shared<RMSNorm>(runtime, config.head_dim, config.rms_norm_eps, dtype));
        k_norm_ = bind_child("k_norm", std::make_shared<RMSNorm>(runtime, config.head_dim, config.rms_norm_eps, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &input, const std::array<Tensor, 2> &rope,
                   const Tensor &minus_one, const Tensor &unit_v) const {
        const auto tokens = input->size(0);
        const Shape q_shape{tokens, config_.num_attention_heads, config_.head_dim};
        const Shape kv_shape{tokens, config_.num_key_value_heads, config_.head_dim};
        auto q = q_norm_->forward(runtime, q_proj_->forward(runtime, input)->view(q_shape));
        auto k = k_norm_->forward(runtime, k_proj_->forward(runtime, input)->view(kv_shape));
        auto v = rms_norm(runtime, v_proj_->forward(runtime, input)->view(kv_shape),
                          unit_v, static_cast<float>(config_.rms_norm_eps));
        q = apply_axial_rope(runtime, q, rope, minus_one);
        k = apply_axial_rope(runtime, k, rope, minus_one);
        auto attention = gemma4_dense_attention(runtime, q, k, v);
        return o_proj_->forward(runtime, attention->view({tokens, q_shape[1] * q_shape[2]}));
    }

private:
    VisionConfig config_;
    std::shared_ptr<ClippableLinear> q_proj_, k_proj_, v_proj_, o_proj_;
    std::shared_ptr<RMSNorm> q_norm_, k_norm_;
};

class VisionMLP : public weights::ModelWeights {
public:
    VisionMLP(Runtime &runtime, const VisionConfig &config, DataType dtype) {
        const auto projection = [&](const char *name, size_t input, size_t output) {
            return bind_child(name, std::make_shared<ClippableLinear>(
                                        runtime, input, output, dtype, config.use_clipped_linears));
        };
        gate_ = projection("gate_proj", config.hidden_size, config.intermediate_size);
        up_ = projection("up_proj", config.hidden_size, config.intermediate_size);
        down_ = projection("down_proj", config.intermediate_size, config.hidden_size);
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        auto gate = gate_->forward(runtime, input);
        auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
        run<infini::ops::Gelu>(runtime, gate, std::string{"tanh"}, activated);
        return down_->forward(runtime, multiply(runtime, activated, up_->forward(runtime, input)));
    }

private:
    std::shared_ptr<ClippableLinear> gate_, up_, down_;
};

class VisionLayer : public weights::ModelWeights {
public:
    VisionLayer(Runtime &runtime, const VisionConfig &config, DataType dtype) {
        const auto norm = [&](const char *name) {
            return bind_child(name, std::make_shared<RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));
        };
        input_norm_ = norm("input_layernorm");
        post_attn_norm_ = norm("post_attention_layernorm");
        pre_ffn_norm_ = norm("pre_feedforward_layernorm");
        post_ffn_norm_ = norm("post_feedforward_layernorm");
        attention_ = bind_child("self_attn", std::make_shared<VisionAttention>(runtime, config, dtype));
        mlp_ = bind_child("mlp", std::make_shared<VisionMLP>(runtime, config, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &input, const std::array<Tensor, 2> &rope,
                   const Tensor &minus_one, const Tensor &unit_v) const {
        auto attention = attention_->forward(runtime, input_norm_->forward(runtime, input), rope, minus_one, unit_v);
        auto hidden = add(runtime, input, post_attn_norm_->forward(runtime, attention));
        auto ffn = mlp_->forward(runtime, pre_ffn_norm_->forward(runtime, hidden));
        return add(runtime, hidden, post_ffn_norm_->forward(runtime, ffn));
    }

private:
    std::shared_ptr<RMSNorm> input_norm_, post_attn_norm_, pre_ffn_norm_, post_ffn_norm_;
    std::shared_ptr<VisionAttention> attention_;
    std::shared_ptr<VisionMLP> mlp_;
};

} // namespace

constexpr size_t query_tile = 256;

std::vector<Tensor> gemma4_vision_attention_bias(Runtime &runtime, const std::vector<size_t> &vision_blocks,
                                                 size_t keys, size_t window, DataType dtype) {
    const auto tokens = vision_blocks.size();
    const auto past = keys - tokens;
    std::vector<Tensor> bias_tiles;
    for (size_t start = 0; start < tokens; start += query_tile) {
        const auto count = std::min(query_tile, tokens - start);
        std::vector<float> mask(checked_product(count, keys), -std::numeric_limits<float>::infinity());
        for (size_t i = 0; i < count; ++i) {
            const auto qi = past + start + i;
            const auto block = vision_blocks[start + i];
            const size_t first = qi + 1 > window ? qi + 1 - window : 0;
            const size_t last = window < keys - qi ? qi + window : keys;
            for (size_t ki = first; ki < last; ++ki) {
                if (ki <= qi || (block && ki >= past && vision_blocks[ki - past] == block)) {
                    mask[i * keys + ki] = 0.0F;
                }
            }
        }
        bias_tiles.push_back(upload_floats(runtime, {count, keys}, dtype, mask));
    }
    return bias_tiles;
}

Tensor gemma4_dense_attention(Runtime &runtime, const Tensor &query, const Tensor &key, const Tensor &value,
                              const std::vector<Tensor> &bias_tiles) {
    const auto tokens = query->size(0);
    const auto keys = key->size(0);
    const auto kv_heads = key->size(1);
    const auto groups = query->size(1) / kv_heads;
    const auto dim = query->size(2);
    const auto dtype = query->dtype();
    auto k = key->permute({1, 0, 2})->contiguous(runtime)->permute({0, 2, 1});
    auto v = value->permute({1, 0, 2})->contiguous(runtime);
    auto output = Tensor::empty(runtime, query->shape(), dtype);
    for (size_t start = 0; start < tokens; start += query_tile) {
        const auto count = std::min(query_tile, tokens - start);
        auto q = query->narrow({{0, start, count}})->permute({1, 0, 2})->contiguous(runtime)->view({kv_heads, groups * count, dim});
        auto scores = Tensor::empty(runtime, {kv_heads, groups * count, keys}, dtype);
        run<infini::ops::Gemm>(runtime, q, k, scores);
        if (!bias_tiles.empty()) {
            auto grouped = scores->view({kv_heads, groups, count, keys});
            scores = add(runtime, grouped, bias_tiles[start / query_tile])->view(scores->shape());
        }
        auto weights = Tensor::empty(runtime, scores->shape(), dtype);
        run<infini::ops::Softmax>(runtime, scores, int64_t{-1}, std::optional<DataType>{}, weights);
        auto attended = Tensor::empty(runtime, q->shape(), dtype);
        run<infini::ops::Gemm>(runtime, weights, v, attended);
        auto part = attended->view({kv_heads * groups, count, dim})->permute({1, 0, 2});
        output->narrow({{0, start, count}})->copy_from(runtime, part);
    }
    return output;
}

class Gemma4VisionModel::PatchEmbedder : public weights::ModelWeights {
public:
    PatchEmbedder(Runtime &runtime, const VisionConfig &config, DataType dtype) : dtype_(dtype) {
        const auto area = checked_product(config.patch_size, config.patch_size);
        projection_ = bind_child("input_proj", std::make_shared<ReplicatedLinear>(
                                                   runtime, checked_product(3, area), config.hidden_size, false, dtype));
        table_ = bind_weight("position_embedding_table", weights::Weight(
                                                             runtime, {2, config.position_embedding_size, config.hidden_size}, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &pixels, const std::array<Tensor, 2> &axes) const {
        auto shifted = add(runtime, pixels, fill(runtime, {1}, pixels->dtype(), -0.5));
        auto scaled = multiply(runtime, shifted, fill(runtime, {1}, pixels->dtype(), 2.0));
        auto input = cast(runtime, scaled, dtype_);
        auto projected = projection_->forward(runtime, input);
        auto x = gather(runtime, axes[0], table_->narrow({{0, 0, 1}})->squeeze(0));
        auto y = gather(runtime, axes[1], table_->narrow({{0, 1, 1}})->squeeze(0));
        return add(runtime, projected, add(runtime, x, y));
    }

private:
    DataType dtype_;
    Tensor table_;
    std::shared_ptr<ReplicatedLinear> projection_;
};

class Gemma4VisionModel::Encoder : public weights::ModelWeights {
public:
    Encoder(Runtime &runtime, const VisionConfig &config, DataType dtype)
        : rope_table_(axis_rope_table(runtime, config, dtype)), head_dim_(config.head_dim) {
        for (size_t i = 0; i < config.num_hidden_layers; ++i) {
            layers_.push_back(bind_child("layers." + std::to_string(i),
                                         std::make_shared<VisionLayer>(runtime, config, dtype)));
        }
    }

    Tensor forward(Runtime &runtime, Tensor hidden, const std::array<Tensor, 2> &axes) const {
        const std::array<Tensor, 2> rope{gather(runtime, axes[0], rope_table_), gather(runtime, axes[1], rope_table_)};
        const auto minus_one = fill(runtime, {1}, hidden->dtype(), -1.0);
        const auto unit_v = fill(runtime, {head_dim_}, hidden->dtype(), 1.0);
        for (const auto &layer : layers_) {
            hidden = layer->forward(runtime, hidden, rope, minus_one, unit_v);
        }
        return hidden;
    }

private:
    Tensor rope_table_;
    size_t head_dim_;
    std::vector<std::shared_ptr<VisionLayer>> layers_;
};

Gemma4VisionModel::Gemma4VisionModel(Runtime &runtime, const VisionConfig &config, DataType dtype)
    : config_(config), dtype_(dtype) {
    patch_embedder_ = bind_child("patch_embedder", std::make_shared<PatchEmbedder>(runtime, config, dtype));
    encoder_ = bind_child("encoder", std::make_shared<Encoder>(runtime, config, dtype));
    if (config.standardize) {
        std_bias_ = bind_weight("std_bias", weights::Weight(runtime, {config.hidden_size}, dtype));
        std_scale_ = bind_weight("std_scale", weights::Weight(runtime, {config.hidden_size}, dtype));
    }
}

Tensor Gemma4VisionModel::forward(Runtime &runtime, const Tensor &pixels, const Tensor &positions, size_t soft_tokens) const {
    const auto patch_width = 3 * config_.patch_size * config_.patch_size;
    if (runtime.device().type() == Device::Type::kCpu || !pixels || !positions
        || pixels->device() != runtime.device() || positions->device() != runtime.device()
        || pixels->ndim() != 2 || pixels->size(1) != patch_width || !pixels->size(0)
        || (pixels->dtype() != DataType::kFloat32 && pixels->dtype() != dtype_)
        || positions->shape() != Shape{pixels->size(0), 2} || positions->dtype() != DataType::kInt64) {
        throw std::invalid_argument("Gemma 4 vision requires unpadded patch pixels and int64 (x, y) coordinates on its device");
    }

    auto indices = pool_indices(runtime, positions, config_, soft_tokens);
    const std::array<Tensor, 2> axes{
        positions->narrow({{1, 0, 1}})->squeeze(1)->contiguous(runtime),
        positions->narrow({{1, 1, 1}})->squeeze(1)->contiguous(runtime),
    };
    auto hidden = encoder_->forward(runtime, patch_embedder_->forward(runtime, pixels, axes), axes);

    const auto tile_size = indices->size(1);
    auto fp32 = cast(runtime, hidden, DataType::kFloat32);
    if (tile_size > 1) {
        auto tiles = gather(runtime, indices, fp32);
        auto average = fill(runtime, {soft_tokens, 1, tile_size}, DataType::kFloat32, 1.0 / tile_size);
        auto pooled = Tensor::empty(runtime, {soft_tokens, 1, config_.hidden_size}, DataType::kFloat32);
        auto config = infini::ops::GemmConfig{infini::ops::GemmConfig::Fp32Precision::FullFp32};
        execution::submit<infini::ops::Gemm>(runtime, device_only, config, average, tiles, pooled);
        // HF rounds the average to the working dtype before the FP32 scaling.
        fp32 = cast(runtime, cast(runtime, pooled->squeeze(1), dtype_), DataType::kFloat32);
    }
    auto scaled = multiply(runtime, fp32, fill(runtime, {1}, DataType::kFloat32, std::sqrt(config_.hidden_size)));
    if (std_bias_) {
        auto bias = cast(runtime, std_bias_, DataType::kFloat32);
        auto scale = cast(runtime, std_scale_, DataType::kFloat32);
        scaled = multiply(runtime, add(runtime, scaled, bias, -1.0), scale);
    }
    return cast(runtime, scaled, dtype_);
}

Gemma4MultimodalEmbedder::Gemma4MultimodalEmbedder(Runtime &runtime, const VisionConfig &vision,
                                                   size_t text_hidden_size, DataType dtype)
    : Gemma4MultimodalEmbedder(runtime, vision.hidden_size, vision.rms_norm_eps, text_hidden_size, dtype) {}

Gemma4MultimodalEmbedder::Gemma4MultimodalEmbedder(Runtime &runtime, size_t input_size, double eps,
                                                   size_t text_hidden_size, DataType dtype)
    : epsilon_(static_cast<float>(eps)),
      unit_scale_(upload_floats(runtime, {input_size}, dtype,
                                std::vector<float>(input_size, 1.0F), true)),
      projection_(bind_child("embedding_projection", std::make_shared<ReplicatedLinear>(
                                                         runtime, input_size, text_hidden_size, false, dtype))) {}

Tensor Gemma4MultimodalEmbedder::forward(Runtime &runtime, const Tensor &features) const {
    auto normalized = rms_norm(runtime, features, unit_scale_, epsilon_);
    return projection_->forward(runtime, normalized);
}

} // namespace infinilm::models::gemma4
