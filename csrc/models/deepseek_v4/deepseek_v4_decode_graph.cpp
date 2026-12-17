#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_decode_graph.hpp"
#include "../../global_state/forward_context.hpp"

#include <cstring>

namespace infinilm::models::deepseek_v4 {
namespace {
void pack_metadata(std::byte *destination, const std::vector<runtime::Tensor> &sources) {
    for (const auto &source : sources) {
        std::memcpy(destination, source->data(), source->nbytes());
        destination += source->nbytes();
    }
}
} // namespace

void DecodeStaging::copy_to_device(runtime::Runtime &runtime, runtime::Tensor destination,
                                   const std::vector<runtime::Tensor> &sources) {
    size_t bytes = 0;
    for (const auto &source : sources) {
        bytes += source->nbytes();
    }
    if (used == buffers.size()) {
        buffers.emplace_back();
    }
    auto &buffer = buffers[used++];
    if (!buffer || buffer->size() < bytes) {
        buffer = runtime.allocatePinnedHostMemory(bytes);
    }
    pack_metadata(buffer->data(), sources);
    runtime.memcpyH2D(destination->data(), buffer->data(), bytes, true);
}

DecodeGraphPlan::DecodeGraphPlan(runtime::Runtime &runtime, std::shared_ptr<cache::DeepseekV4CacheStorage> shared,
                                 const DecodeGraphKey &key, size_t hidden_size, size_t topk)
    : storage(std::move(shared)), role(std::get<0>(key)) {
    using runtime::DataType;
    using runtime::Tensor;
    const auto batch = std::get<1>(key), count = std::get<2>(key);
    const auto bound = storage->capacity;
    tokens = Tensor::empty(runtime, {batch, count}, DataType::kInt64);
    if (role != DecodeGraphRole::TargetVerify) {
        hidden = Tensor::empty(runtime, {batch, count, 4, hidden_size}, DataType::kBFloat16);
    }
    const bool learned = std::get<3>(key);
    const auto padded = (count + 1) / 2 * 2;
    const auto bytes = batch * count * sizeof(int64_t) + (2 * batch + (learned ? 2 * batch * padded : 0)) * sizeof(int32_t);
    metadata = Tensor::empty(runtime, {bytes}, DataType::kUInt8);
    size_t offset = 0;
    const auto field = [&](size_t elements, DataType dtype, size_t element_size) {
        auto view = Tensor::from_blob(metadata->data() + offset, {elements}, dtype,
                                      runtime.device(), metadata->shared_from_this());
        offset += elements * element_size;
        return view;
    };
    // Keep I64 positions first so every field has its required alignment.
    query_positions = field(batch * count, DataType::kInt64, sizeof(int64_t));
    starts = field(batch, DataType::kInt32, sizeof(int32_t));
    slots = field(batch, DataType::kInt32, sizeof(int32_t));
    if (role == DecodeGraphRole::TargetVerify) {
        projections.resize(storage->layers.size());
    }
    for (auto ratio : role == DecodeGraphRole::TargetVerify ? storage->ratios : std::vector<size_t>{0}) {
        if (attention.count(ratio)) {
            continue;
        }
        auto &m = attention[ratio];
        const auto extra = ratio ? ((ratio == 4 ? std::min(topk, bound / ratio) : bound / ratio) + 63) / 64 * 64 : 0;
        m.raw = Tensor::empty(runtime, {batch, count, storage->window}, DataType::kInt32);
        m.extra = Tensor::empty(runtime, {batch, count, extra}, DataType::kInt32);
        m.lengths = Tensor::empty(runtime, {batch * count}, DataType::kInt32);
        m.extra_lengths = Tensor::empty(runtime, {batch * count}, DataType::kInt32);
        m.write_slots = Tensor::empty(runtime, {batch * count}, DataType::kInt64);
        m.metadata = Tensor::empty(runtime, {mla_schedule_parts(runtime.device().type()), 8}, DataType::kInt32);
        m.splits = Tensor::empty(runtime, {batch * count + 1}, DataType::kInt32);
    }
    if (learned) {
        const auto columns = storage->rows * (storage->capacity / 4);
        mqa_starts = field(batch * padded, DataType::kInt32, sizeof(int32_t));
        mqa_ends = field(batch * padded, DataType::kInt32, sizeof(int32_t));
        mqa_scores = Tensor::empty(runtime, {batch * padded, columns}, DataType::kFloat32);
    }
}

void DecodeGraphPlan::prepare(runtime::Runtime &runtime, const InfinilmModel::Input &input,
                              const global_state::StaticHostInputs &host, const std::vector<cache::DeepseekV4Cache *> &states,
                              DecodeStaging *staging) {
    using runtime::DataType;
    using runtime::Tensor;
    const auto batch = tokens->size(0), count = tokens->size(1), active = states.size();
    tokens->narrow({{0, 0, active}})->copy_from(runtime, *input.input_ids);
    if (active < batch) {
        auto padding = tokens->narrow({{0, active, batch - active}});
        runtime.setDeviceMemoryAsync(padding->data(), 0, padding->nbytes(), runtime.stream());
    }
    if (hidden) {
        hidden->narrow({{0, 0, active}})->copy_from(runtime, *input.target_hidden_states);
        if (active < batch) {
            auto padding = hidden->narrow({{0, active, batch - active}});
            runtime.setDeviceMemoryAsync(padding->data(), 0, padding->nbytes(), runtime.stream());
        }
    }
    std::vector<int32_t> physical_slots(batch, -1), past(batch, 0);
    std::vector<int64_t> positions(batch * count, 0);
    std::memcpy(past.data(), (*host.past_sequence_lengths)->data(), active * sizeof(int32_t));
    std::memcpy(positions.data(), (*host.position_ids)->data(), active * count * sizeof(int64_t));
    for (size_t b = 0; b < active; ++b) {
        physical_slots[b] = states[b]->slot;
    }
    const runtime::Device cpu{runtime::Device::Type::kCpu, 0};
    std::vector<Tensor> sources{Tensor::from_blob(positions.data(), {batch * count}, DataType::kInt64, cpu),
                                Tensor::from_blob(past.data(), {batch}, DataType::kInt32, cpu),
                                Tensor::from_blob(physical_slots.data(), {batch}, DataType::kInt32, cpu)};
    std::vector<int32_t> lo, hi;
    if (mqa_starts) {
        const auto padded = (count + 1) / 2 * 2;
        lo.resize(batch * padded);
        hi.resize(batch * padded);
        for (size_t b = 0; b < active; ++b) {
            for (size_t t = 0; t < padded; ++t) {
                lo[b * padded + t] = physical_slots[b] * (storage->capacity / 4);
                hi[b * padded + t] = lo[b * padded + t] + (t < count ? (past[b] + t + 1) / 4 : 0);
            }
        }
        sources.push_back(Tensor::from_blob(lo.data(), {lo.size()}, DataType::kInt32, {runtime::Device::Type::kCpu, 0}));
        sources.push_back(Tensor::from_blob(hi.data(), {hi.size()}, DataType::kInt32, {runtime::Device::Type::kCpu, 0}));
    }
    if (staging) {
        staging->copy_to_device(runtime, metadata, sources);
    } else {
        std::vector<std::byte> buffer(metadata->nbytes());
        pack_metadata(buffer.data(), sources);
        runtime.memcpyH2D(metadata->data(), buffer.data(), buffer.size(), false);
    }
}
void DecodeGraphPlan::publish(const std::vector<cache::DeepseekV4Cache *> &states) const {
    for (size_t l = 0; l < projections.size(); ++l) {
        for (size_t b = 0; b < states.size(); ++b) {
            for (size_t i = 0; i < 2; ++i) {
                auto &pool = i ? states[b]->layers[l].index_compressor : states[b]->layers[l].compressor;
                const auto &p = projections[l][i];
                if (!pool.checkpointed || !p.values) {
                    continue;
                }
                pool.ape = p.ape;
                pool.checkpoint_inputs.push_back(p.rows[b]);
            }
        }
    }
}
} // namespace infinilm::models::deepseek_v4
#endif
