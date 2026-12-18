#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#include "compressor.hpp"
#include "native_ops.hpp"
#include "request_rows.hpp"
#include <cstdlib>

#include "execution/submit.hpp"
#include "layers/linear/dense.hpp"

#include <stdexcept>

namespace infinilm::models::deepseek_v4 {

Compressor::Compressor(runtime::Runtime &runtime, size_t hidden, size_t head_dim, size_t ratio,
                       double eps)
    : head_dim_(head_dim) {
    if (!hidden || (head_dim != 128 && head_dim != 512) || (ratio != 4 && (ratio != 128 || head_dim != 512))) {
        throw std::invalid_argument("Invalid DeepSeek V4 compressor geometry");
    }
    const auto width = ratio == 4 ? 2 * head_dim : head_dim;
    const auto dtype = runtime::DataType::kBFloat16;
    ape_ = bind_weight("ape", weights::Weight(runtime, {ratio, width}, runtime::DataType::kFloat32));
    projection_ = std::make_shared<layers::linear::GateUpParallelLinear>(
        runtime, hidden, width, "wkv", "wgate",
        [this](const std::string &name, weights::Weight weight) {
            bind_weight(name, std::move(weight));
        },
        nullptr, false, dtype, engine::distributed::RankInfo(runtime.device()));
    norm_ = bind_child("norm", std::make_shared<layers::RMSNorm>(
                                   runtime, head_dim, eps, runtime::DataType::kFloat32));
}

std::vector<std::shared_ptr<weights::ModelWeights>> Compressor::loading_children() const {
    auto children = weights::ModelWeights::loading_children();
    children.push_back(projection_);
    return children;
}

runtime::Tensor Compressor::joined_weight(runtime::Runtime &runtime, const Compressor &indexer) const {
    using runtime::DataType;
    const auto &main = projection_->weight();
    const auto &key = indexer.projection_->weight();
    if (head_dim_ != 512 || indexer.head_dim_ != 128 || !main || !key
        || main->dtype() != DataType::kBFloat16 || key->dtype() != DataType::kBFloat16
        || main->ndim() != 2 || key->ndim() != 2 || main->size(0) != 2048
        || key->size(0) != 512 || main->size(1) != 4096 || key->size(1) != 4096) {
        return {};
    }
    auto joined = runtime::Tensor::empty_parameter(runtime, {2560, 4096}, DataType::kBFloat16);
    joined->narrow({{0, 0, 2048}})->copy_from(runtime, main);
    joined->narrow({{0, 2048, 512}})->copy_from(runtime, key);
    return joined;
}

runtime::Tensor Compressor::project_and_pool(runtime::Runtime &runtime,
                                             const runtime::Tensor &hidden_states,
                                             const runtime::Tensor &sources,
                                             const runtime::Tensor &state_slots,
                                             const runtime::Tensor &state,
                                             const std::vector<size_t> &query_offsets, bool packed_projection,
                                             const runtime::Tensor &projected) const {
    if (!hidden_states || hidden_states->ndim() != 2 || !sources || sources->ndim() != 2) {
        throw std::invalid_argument("DeepSeek V4 compressor requires rank-two input and source rows");
    }
    // The Hygon packed path keeps the BF16 inputs, FP32 output and row order.
    const auto &weight = projection_->weight();
    const auto project = [&](const runtime::Tensor &input) {
        return layers::linear::dense_projection(
            runtime, input, weight, std::nullopt, 1.0f, runtime::DataType::kFloat32);
    };
    auto projection = projected ? projected
                    : packed_projection
                        ? project(hidden_states)
                        : project_requests(runtime, query_offsets, [&](const RequestRows &part) {
                              return project(part.slice(hidden_states));
                          });
    auto output = runtime::Tensor::empty(runtime, {sources->size(0), head_dim_}, projection->dtype());
    using Op = infini::ops::DeepseekV4Compress;
    const auto pool = [&](const runtime::Tensor &values, const runtime::Tensor &slots) {
        execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(runtime.device().type()), values, ape_, sources,
                              slots, state, output);
    };
    const auto *batched = std::getenv("IND03_C128_BATCH_STATE");
    const auto device = runtime.device().type();
    const bool packed_state = device == runtime::Device::Type::kIluvatar || (device == runtime::Device::Type::kHygon && batched && batched[0] == '1' && batched[1] == 0);
    const bool full_state = packed_state && packed_projection && projection->size(0) <= 64
                         && projection->dtype() == runtime::DataType::kFloat32;
    if (!sources->size(0) && projection->size(0) > 4 && !full_state) {
        // The Hygon state-only scatter accepts one speculative span (2-4 rows).
        // Preserve packed GEMM geometry and write each owner's own state slots.
        for_each_request(query_offsets, [&](const RequestRows &part) {
            pool(part.slice(projection), part.slice(state_slots));
        });
    } else {
        pool(projection, state_slots);
    }
    return output;
}

void Compressor::update_state(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                              const runtime::Tensor &state_slots, const runtime::Tensor &state,
                              const std::vector<size_t> &query_offsets, bool packed_projection) const {
    auto sources = runtime::Tensor::empty(runtime, {0, 128}, runtime::DataType::kInt32);
    project_and_pool(runtime, hidden_states, sources, state_slots, state, query_offsets, packed_projection);
}

runtime::Tensor Compressor::forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                                    const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                                    const runtime::Tensor &state, const runtime::Tensor &positions,
                                    const runtime::Tensor &cos_sin,
                                    const std::vector<size_t> &query_offsets, bool packed_projection) const {
    auto output = project_and_pool(runtime, hidden_states, sources, state_slots, state, query_offsets, packed_projection);
    auto kv = norm_->forward(runtime, output);
    apply_rotary_tail(runtime, kv, positions, cos_sin);
    return kv;
}

runtime::Tensor Compressor::forward_index_key(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                                              const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                                              const runtime::Tensor &state, const runtime::Tensor &positions,
                                              const runtime::Tensor &cos_sin, const std::vector<size_t> &query_offsets,
                                              bool packed_projection, bool fuse_norm_rope,
                                              const runtime::Tensor &projected) const {
    using runtime::DataType;
    if (fuse_norm_rope && head_dim_ == 128 && (runtime.device().type() == runtime::Device::Type::kHygon || runtime.device().type() == runtime::Device::Type::kIluvatar)) {
        auto pooled = project_and_pool(runtime, hidden_states, sources, state_slots, state,
                                       query_offsets, packed_projection, projected);
        auto key = runtime::Tensor::empty(runtime, pooled->shape(), DataType::kBFloat16);
        using Op = infini::ops::DeepseekV4QueryNormRope;
        execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(runtime.device().type()), pooled, norm_->weight(),
                              positions, cos_sin, static_cast<float>(norm_->eps()), key);
        return key;
    }
    auto kv = forward(runtime, hidden_states, sources, state_slots, state, positions, cos_sin,
                      query_offsets, packed_projection);
    auto key = runtime::Tensor::empty(runtime, kv->shape(), DataType::kBFloat16);
    using Op = infini::ops::Cast;
    execution::submit<Op>(runtime, Op::DefaultConfig(runtime.device().type()), kv, key);
    return key;
}

void Compressor::store_paged(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                             const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                             const runtime::Tensor &state, const runtime::Tensor &positions,
                             const runtime::Tensor &cos_sin, const std::vector<size_t> &query_offsets,
                             const runtime::Tensor &slots, const runtime::Tensor &pages,
                             size_t page_tokens, bool packed_projection,
                             const runtime::Tensor &projected) const {
    if (runtime.device().type() == runtime::Device::Type::kHygon || runtime.device().type() == runtime::Device::Type::kIluvatar) {
        using Op = infini::ops::DeepseekV4StoreCompressed;
        auto pooled = project_and_pool(runtime, hidden_states, sources, state_slots, state, query_offsets, packed_projection, projected);
        execution::submit<Op>(runtime, execution::RecordingPolicy::DeviceOnly,
                              Op::DefaultConfig(runtime.device().type()), pooled, norm_->weight(),
                              positions, cos_sin, slots, static_cast<float>(norm_->eps()),
                              static_cast<int64_t>(page_tokens), pages);
        return;
    }
    auto kv = forward(runtime, hidden_states, sources, state_slots, state, positions, cos_sin, query_offsets, packed_projection);
    auto rounded = runtime::Tensor::empty(runtime, kv->shape(), runtime::DataType::kBFloat16);
    using Cast = infini::ops::Cast;
    execution::submit<Cast>(runtime, execution::RecordingPolicy::DeviceOnly,
                            Cast::DefaultConfig(runtime.device().type()), kv, rounded);
    store_mla_rows(runtime, rounded, slots, pages, page_tokens);
}

} // namespace infinilm::models::deepseek_v4
#endif
