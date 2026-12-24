#include "gemma4_attention.hpp"
#include "gemma4_vision.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "runtime/custom_types.h"
#include "runtime/runtime.hpp"

#include <base/flash_attn_varlen_func.h>
#include <base/flash_attn_with_kvcache.h>
#include <base/reshape_and_cache_flash.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>

#include <algorithm>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::gemma4 {
namespace {

using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;
constexpr int64_t metax_flash_implementation = 16;
const std::optional<Tensor> no_tensor;

void require_device(Runtime &runtime, DataType dtype, bool allow_recording = false) {
    runtime.assertOwnerThread();
    if (runtime.device().type() == Device::Type::kCpu
        || (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16)) {
        throw std::invalid_argument("Gemma 4 attention requires accelerator BF16 or FP16 execution");
    }
    if (!allow_recording && runtime.isGraphRecording()) {
        throw std::invalid_argument("Gemma 4 attention records only single-token decode");
    }
}

[[noreturn]] void invalid_layer(size_t layer, const char *detail) {
    throw std::invalid_argument("Gemma 4 attention layer " + std::to_string(layer) + " " + detail);
}

size_t tensor_parallel_size(Runtime &runtime, const engine::distributed::RankInfo &rank) {
    if (rank.device != runtime.device() || rank.tp_size <= 0 || rank.tp_rank < 0
        || rank.tp_rank >= rank.tp_size || (rank.tp_size > 1 && rank.comm == nullptr)
        || rank.pp_size != 1) {
        throw std::invalid_argument("Gemma 4 attention requires a valid tensor-parallel rank and PP=1");
    }
    return static_cast<size_t>(rank.tp_size);
}

void validate_spec(const Gemma4AttentionSpec &spec, size_t tp_size) {
    if (spec.kv_owner > spec.layer_idx || spec.hidden_size == 0 || spec.num_heads == 0
        || spec.num_kv_heads == 0 || spec.num_heads % spec.num_kv_heads != 0
        || spec.head_dim == 0 || spec.head_dim % 8 != 0 || spec.head_dim > 512
        || spec.num_heads > std::numeric_limits<size_t>::max() / spec.head_dim
        || spec.sliding_window > static_cast<size_t>(std::numeric_limits<int>::max())
        || (spec.use_k_eq_v && spec.sliding_window != 0)) {
        invalid_layer(spec.layer_idx, "has invalid geometry, window or KV owner");
    }
    if (spec.num_heads % tp_size != 0 || spec.num_kv_heads % tp_size != 0) {
        invalid_layer(spec.layer_idx, "requires both Q and KV head counts divisible by TP size");
    }
}

void select_flash_implementation(Runtime &runtime, infini::ops::Config &config) {
    if (runtime.device().type() == Device::Type::kMetax) {
        config.set_implementation_index(metax_flash_implementation);
    }
}

template <typename Scalar>
void upload_rope_table(Runtime &runtime, Tensor &table, size_t rotated_pairs,
                       float theta, float factor) {
    const auto positions = table->size(0);
    const auto head_dim = table->size(1);
    const auto half = head_dim / 2;
    std::vector<float> inverse_frequencies(rotated_pairs);
    for (size_t j = 0; j < rotated_pairs; ++j) {
        inverse_frequencies[j] = (1.0F / std::pow(theta, static_cast<float>(2 * j) / head_dim)) / factor;
    }

    std::vector<Scalar> values(positions * head_dim);
    const auto one = ::utils::cast<Scalar>(1.0F);
    for (size_t p = 0; p < positions; ++p) {
        auto *row = values.data() + p * head_dim;
        std::fill(row + rotated_pairs, row + half, one);
        for (size_t j = 0; j < rotated_pairs; ++j) {
            const auto angle = static_cast<float>(p) * inverse_frequencies[j];
            row[j] = ::utils::cast<Scalar>(std::cos(angle));
            row[half + j] = ::utils::cast<Scalar>(std::sin(angle));
        }
    }
    runtime.memcpyH2D(table->data(), values.data(), table->nbytes(), false);
}

Tensor uniform_offsets(Runtime &runtime, size_t batch, size_t length) {
    if (batch == 0 || length == 0
        || length > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / batch) {
        throw std::invalid_argument("Gemma 4 prefill offsets exceed int32 range");
    }
    std::vector<int32_t> host(batch + 1);
    for (size_t i = 0; i <= batch; ++i) {
        host[i] = static_cast<int32_t>(i * length);
    }
    auto result = Tensor::empty(runtime, {batch + 1}, DataType::kInt32);
    runtime.memcpyH2D(result->data(), host.data(), result->nbytes(), false);
    return result;
}

void append_static_kv(Runtime &runtime, const Tensor &source, Tensor target) {
    execution::submit<infini::ops::Copy>(
        runtime, device_only, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        source, false, target);
}

} // namespace

Gemma4AttentionRope::Gemma4AttentionRope(Runtime &runtime, size_t max_position_embeddings,
                                         size_t head_dim, double theta, double rotary_factor,
                                         double rope_factor, DataType dtype)
    : theta_(theta), rotary_factor_(rotary_factor), rope_factor_(rope_factor) {
    require_device(runtime, dtype);
    if (max_position_embeddings == 0 || head_dim == 0 || head_dim % 2 != 0 || head_dim > 512
        || max_position_embeddings > std::numeric_limits<size_t>::max() / head_dim / 2
        || !std::isfinite(theta) || theta <= 0 || !std::isfinite(rotary_factor)
        || rotary_factor <= 0 || rotary_factor > 1 || !std::isfinite(rope_factor) || rope_factor <= 0) {
        throw std::invalid_argument("Gemma 4 RoPE parameters are invalid");
    }
    const auto rotated_pairs = static_cast<size_t>(rotary_factor * head_dim / 2);
    if (rotated_pairs == 0) {
        throw std::invalid_argument("Gemma 4 RoPE needs at least one rotary pair");
    }
    // Each row stores both full half-head tables. Zero frequencies preserve the
    // suffix of each half without changing the rotation pairing or denominator.
    cos_sin_ = Tensor::empty_parameter(runtime, {max_position_embeddings, head_dim}, dtype);
    if (dtype == DataType::kBFloat16) {
        upload_rope_table<bf16_t>(runtime, cos_sin_, rotated_pairs, static_cast<float>(theta), static_cast<float>(rope_factor));
    } else {
        upload_rope_table<fp16_t>(runtime, cos_sin_, rotated_pairs, static_cast<float>(theta), static_cast<float>(rope_factor));
    }
}

void Gemma4AttentionRope::apply(Runtime &runtime, const Tensor &positions, Tensor query,
                                const std::optional<Tensor> &key) const {
    auto config = infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type());
    if (runtime.device().type() == Device::Type::kMetax) {
        config.set_implementation_index(0);
    }
    execution::submit<infini::ops::RotaryEmbedding>(
        runtime, device_only, config, positions, query, key, cos_sin_,
        static_cast<int64_t>(cos_sin_->size(1)), true, int64_t{0}, false);
}

Gemma4Attention::Gemma4Attention(Runtime &runtime, Gemma4AttentionSpec spec, DataType dtype,
                                 std::shared_ptr<const Gemma4AttentionRope> rope,
                                 const engine::distributed::RankInfo &rank)
    : spec_(spec), rope_(std::move(rope)) {
    require_device(runtime, dtype);
    const auto tp_size = tensor_parallel_size(runtime, rank);
    validate_spec(spec_, tp_size);
    local_heads_ = spec_.num_heads / tp_size;
    local_kv_heads_ = spec_.num_kv_heads / tp_size;
    if (!rope_ || rope_->cos_sin_->device() != runtime.device()
        || rope_->cos_sin_->size(1) != spec_.head_dim || rope_->cos_sin_->dtype() != dtype
        || rope_->theta_ != spec_.rope_theta || rope_->rotary_factor_ != spec_.rotary_factor
        || rope_->rope_factor_ != spec_.rope_factor) {
        invalid_layer(spec_.layer_idx, "has incompatible RoPE tables");
    }
    window_ = spec_.sliding_window ? std::vector<int64_t>{static_cast<int64_t>(spec_.sliding_window - 1), 0}
                                   : std::vector<int64_t>{-1, -1};

    const size_t q_width = spec_.num_heads * spec_.head_dim;
    const size_t kv_width = spec_.num_kv_heads * spec_.head_dim;
    const auto make_proj = [&](size_t out) {
        return std::make_shared<nn::ColumnParallelLinear>(
            runtime, spec_.hidden_size, out, spec_.attention_bias, dtype, rank.tp_rank, tp_size);
    };
    const auto make_norm = [&] {
        return std::make_shared<layers::RMSNorm>(runtime, spec_.head_dim, spec_.rms_norm_eps, dtype);
    };
    q_proj_ = bind_child("q_proj", make_proj(q_width));
    q_norm_ = bind_child("q_norm", make_norm());
    o_proj_ = bind_child("o_proj", std::make_shared<nn::RowParallelLinear>(
                                       runtime, q_width, spec_.hidden_size, spec_.attention_bias, dtype, rank.tp_rank, tp_size, rank.comm));
    if (spec_.kv_owner == spec_.layer_idx) {
        k_proj_ = bind_child("k_proj", make_proj(kv_width));
        k_norm_ = bind_child("k_norm", make_norm());
        if (!spec_.use_k_eq_v) {
            v_proj_ = bind_child("v_proj", make_proj(kv_width));
        }
        unit_v_scale_ = Tensor::empty_parameter(runtime, {spec_.head_dim}, dtype);
        if (dtype == DataType::kBFloat16) {
            const std::vector<bf16_t> ones(spec_.head_dim, ::utils::cast<bf16_t>(1.0F));
            runtime.memcpyH2D(unit_v_scale_->data(), ones.data(), unit_v_scale_->nbytes(), false);
        } else {
            const std::vector<fp16_t> ones(spec_.head_dim, ::utils::cast<fp16_t>(1.0F));
            runtime.memcpyH2D(unit_v_scale_->data(), ones.data(), unit_v_scale_->nbytes(), false);
        }
    }
}

Tensor Gemma4Attention::forward(const Tensor &hidden_states, const Tensor &position_ids,
                                global_state::ForwardContext &forward_context,
                                const Gemma4VisionMask &vision_mask) const {
    auto &runtime = forward_context.require_runtime();
    if (!hidden_states) {
        invalid_layer(spec_.layer_idx, "requires hidden states");
    }
    if (hidden_states->device() != runtime.device() || hidden_states->ndim() != 3
        || hidden_states->size(0) == 0 || hidden_states->size(1) == 0
        || hidden_states->size(2) != spec_.hidden_size || !position_ids
        || position_ids->device() != runtime.device() || position_ids->dtype() != DataType::kInt64
        || position_ids->shape() != Shape{hidden_states->size(0), hidden_states->size(1)}) {
        invalid_layer(spec_.layer_idx, "requires [B,S,H] states and [B,S] int64 position IDs on its device");
    }
    const auto batch = hidden_states->size(0);
    const auto length = hidden_states->size(1);
    require_device(runtime, hidden_states->dtype(), length == 1);
    const auto &caches = forward_context.kv_cache_vec;
    if (spec_.kv_owner >= caches.size()) {
        invalid_layer(spec_.layer_idx, "is missing its KV owner cache");
    }
    const auto &cache = caches[spec_.kv_owner];
    if (!cache || cache->device() != runtime.device() || cache->dtype() != hidden_states->dtype()
        || cache->ndim() != 5 || cache->size(0) != 2 || cache->size(1) < batch
        || cache->size(2) != local_kv_heads_ || cache->size(3) > rope_->cos_sin_->size(0)
        || cache->size(4) != spec_.head_dim) {
        invalid_layer(spec_.layer_idx, "has incompatible static KV cache layout");
    }
    auto &metadata = forward_context.attn_metadata;

    auto input = hidden_states;
    auto query = q_proj_->forward(runtime, input)->view({batch * length, local_heads_, spec_.head_dim});
    query = q_norm_->forward(runtime, query);
    Tensor key, value;
    if (k_proj_) {
        const Shape kv_shape{batch * length, local_kv_heads_, spec_.head_dim};
        auto raw_key = k_proj_->forward(runtime, input)->view(kv_shape);
        // The K=V variant shares the original projection, before either normalization.
        auto raw_value = v_proj_ ? v_proj_->forward(runtime, input)->view(kv_shape) : raw_key;
        key = k_norm_->forward(runtime, raw_key);
        value = Tensor::empty(runtime, kv_shape, raw_value->dtype());
        execution::submit<infini::ops::RmsNorm>(
            runtime, device_only, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            raw_value, unit_v_scale_, static_cast<float>(spec_.rms_norm_eps), value);
    }
    auto positions = position_ids->contiguous(runtime)->view({batch * length});
    rope_->apply(runtime, positions, query, key ? std::optional<Tensor>{key} : no_tensor);

    auto key_cache = cache->narrow({{0, 0, 1}})->squeeze(0);
    auto value_cache = cache->narrow({{0, 1, 1}})->squeeze(0);
    query = query->view({batch, length, local_heads_, spec_.head_dim});
    auto output = length == 1 ? decode(runtime, query, key, value, key_cache, value_cache, metadata)
                              : prefill(runtime, query, key, value, key_cache, value_cache, metadata, vision_mask);
    output = output->view({batch, length, local_heads_ * spec_.head_dim});
    return o_proj_->forward(runtime, output);
}

Tensor Gemma4Attention::prefill(Runtime &runtime, const Tensor &query, const Tensor &key,
                                const Tensor &value, Tensor key_cache, Tensor value_cache,
                                const global_state::AttentionMetadata &metadata,
                                const Gemma4VisionMask &vision_mask) const {
    const auto batch = query->size(0);
    const auto length = query->size(1);
    const auto capacity = key_cache->size(0);
    const auto page_size = key_cache->size(2);
    const auto &prefill = metadata.static_prefill_host;
    if (!prefill || prefill->batch_size != batch || prefill->query_length != length
        || prefill->cache_capacity != capacity || prefill->page_size != page_size
        || prefill->physical_row >= capacity || (batch != 1 && (batch != capacity || prefill->physical_row != 0))
        || prefill->past > page_size || length > page_size - prefill->past
        || prefill->total != prefill->past + length) {
        invalid_layer(spec_.layer_idx, "requires validated static prefill rows and sequence lengths");
    }
    if (batch == 1) {
        key_cache = key_cache->narrow({{0, prefill->physical_row, 1}});
        value_cache = value_cache->narrow({{0, prefill->physical_row, 1}});
    }
    if (key) {
        const Shape shape{batch, length, local_kv_heads_, spec_.head_dim};
        append_static_kv(runtime, key->view(shape)->permute({0, 2, 1, 3}),
                         key_cache->narrow({{2, prefill->past, length}}));
        append_static_kv(runtime, value->view(shape)->permute({0, 2, 1, 3}),
                         value_cache->narrow({{2, prefill->past, length}}));
    }

    const auto kv_length = prefill->total;
    const Shape kv_shape{batch * kv_length, local_kv_heads_, spec_.head_dim};
    auto packed_key = key_cache->narrow({{2, 0, kv_length}})->permute({0, 2, 1, 3})->contiguous(runtime)->view(kv_shape);
    auto packed_value = value_cache->narrow({{2, 0, kv_length}})->permute({0, 2, 1, 3})->contiguous(runtime)->view(kv_shape);
    if (spec_.sliding_window && !vision_mask.empty()) {
        auto output = Tensor::empty(runtime, query->shape(), query->dtype());
        for (size_t row = 0; row < batch; ++row) {
            auto q = query->narrow({{0, row, 1}})->squeeze(0);
            auto k = packed_key->narrow({{0, row * kv_length, kv_length}});
            auto v = packed_value->narrow({{0, row * kv_length, kv_length}});
            auto attended = gemma4_dense_attention(runtime, q, k, v, vision_mask[row]);
            output->narrow({{0, row, 1}})->squeeze(0)->copy_from(runtime, attended);
        }
        return output;
    }
    auto cu_q = metadata.input_offsets ? *metadata.input_offsets : uniform_offsets(runtime, batch, length);
    auto cu_k = metadata.cu_seqlens ? *metadata.cu_seqlens : uniform_offsets(runtime, batch, kv_length);
    auto packed_query = query->view({batch * length, local_heads_, spec_.head_dim});
    auto output = Tensor::empty(runtime, packed_query->shape(), query->dtype());
    auto config = infini::ops::Config::Automatic();
    select_flash_implementation(runtime, config);
    execution::submit<infini::ops::FlashAttnVarlenFunc>(
        runtime, device_only, config, packed_query, packed_key, packed_value, cu_q, cu_k,
        no_tensor, no_tensor, static_cast<int64_t>(length), static_cast<int64_t>(kv_length),
        0.0, std::optional<double>{1.0}, true, window_, 0.0, false, false,
        output, no_tensor, no_tensor);
    return output->view(query->shape());
}

Tensor Gemma4Attention::decode(Runtime &runtime, const Tensor &query, const Tensor &key,
                               const Tensor &value, const Tensor &key_cache, const Tensor &value_cache,
                               const global_state::AttentionMetadata &metadata) const {
    if (!metadata.static_decode_host || !metadata.past_sequence_lengths
        || !metadata.total_sequence_lengths || !metadata.block_tables || !*metadata.block_tables
        || (*metadata.block_tables)->shape() != Shape{query->size(0), 1}
        || (key && (!metadata.slot_mapping || !*metadata.slot_mapping || (*metadata.slot_mapping)->shape() != Shape{query->size(0)}))) {
        invalid_layer(spec_.layer_idx, "requires validated static decode rows, slots and sequence lengths");
    }
    // The static worker already supplies one physical row per request and a
    // per-token slot_mapping into [capacity, page_size, kv_heads, head_dim].
    // Write new K/V explicitly via ReshapeAndCacheFlash because MetaX's
    // head_dim=256 split-KV flash_attn_with_kvcache kernel does not support
    // in-kernel AppendKV.
    auto key_rows = key_cache->permute({0, 2, 1, 3});
    auto value_rows = value_cache->permute({0, 2, 1, 3});
    if (key) {
        const infini::ops::Tensor unused_scale{nullptr, {1}, DataType::kFloat32, runtime.device()};
        const std::string kv_cache_dtype{"auto"};
        execution::submit<infini::ops::ReshapeAndCacheFlash>(
            runtime, device_only, infini::ops::ReshapeAndCacheFlash::DefaultConfig(runtime.device().type()),
            key, value, *metadata.slot_mapping, unused_scale, unused_scale, kv_cache_dtype,
            key_rows, value_rows);
    }
    const auto rows = std::optional<Tensor>{(*metadata.block_tables)->squeeze(1)};
    auto output = Tensor::empty(runtime, query->shape(), query->dtype());
    auto config = infini::ops::FlashAttnWithKvcacheConfig{};
    select_flash_implementation(runtime, config);
    execution::submit<infini::ops::FlashAttnWithKvcache>(
        runtime, device_only, config, query, key_rows, value_rows,
        no_tensor, no_tensor, no_tensor, no_tensor, metadata.total_sequence_lengths, rows, no_tensor,
        no_tensor, no_tensor, std::optional<double>{1.0}, true, window_, 0.0,
        true, int64_t{1}, false, output, no_tensor);
    return output;
}

std::vector<Tensor> allocate_gemma4_static_kv_cache(Runtime &runtime, const std::vector<Gemma4AttentionSpec> &layers,
                                                    const cache::StaticKVCacheConfig &config,
                                                    size_t max_position_embeddings, DataType dtype,
                                                    const engine::distributed::RankInfo &rank) {
    require_device(runtime, dtype);
    cache::validate_cache_runtime(runtime, rank);
    const auto tp_size = tensor_parallel_size(runtime, rank);
    const size_t batch = config.max_batch_size();
    const auto configured_len = config.max_cache_len();
    const auto length = configured_len == 0 || configured_len == std::numeric_limits<size_t>::max()
                          ? max_position_embeddings
                          : configured_len;
    if (layers.empty() || batch == 0 || length == 0 || length > max_position_embeddings
        || length > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / batch) {
        throw std::invalid_argument("Gemma 4 static KV cache capacity is invalid");
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto &spec = layers[i];
        validate_spec(spec, tp_size);
        if (spec.layer_idx != i) {
            invalid_layer(i, "has an out-of-order cache specification");
        }
        const auto &owner = layers[spec.kv_owner];
        if (owner.kv_owner != spec.kv_owner || owner.head_dim != spec.head_dim
            || owner.num_kv_heads != spec.num_kv_heads || owner.sliding_window != spec.sliding_window
            || owner.rope_theta != spec.rope_theta || owner.rotary_factor != spec.rotary_factor
            || owner.rope_factor != spec.rope_factor || owner.use_k_eq_v != spec.use_k_eq_v) {
            invalid_layer(i, "has an incompatible KV owner");
        }
    }

    std::vector<Tensor> caches(layers.size());
    try {
        for (const auto &spec : layers) {
            if (spec.layer_idx == spec.kv_owner) {
                auto &owner_cache = caches[spec.layer_idx];
                owner_cache = Tensor::empty(runtime, {2, batch, spec.num_kv_heads / tp_size, length, spec.head_dim}, dtype);
                runtime.setDeviceMemoryAsync(owner_cache->data(), 0, owner_cache->nbytes(), runtime.stream());
            } else {
                caches[spec.layer_idx] = caches[spec.kv_owner];
            }
        }
        runtime.syncStream();
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
    return caches;
}

} // namespace infinilm::models::gemma4
