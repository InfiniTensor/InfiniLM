#pragma once
#include "execution/submit.hpp"
#include "state_plan.hpp"
#include <base/pack_fp4_rows.h>
#include <base/unpack_fp4_rows.h>

namespace infinilm::v2::deepseek_v41 {

// Per rank, one physical store per KV source, not one per indexer. Index
// keys are projected from the latent *before* applying KV RoPE. Both inputs
// to publish() must already have undergone their respective rotations.
class GlobalCache {
    struct Source {
        runtime::Tensor kv, keys;
    };
    std::vector<Source> sources_;
    std::vector<int> owners_;
    static constexpr int64_t kv_block = 16, index_block = 32;

    static size_t row_bytes(size_t width, size_t block) {
        if (!width || width > INT32_MAX || width % block) {
            throw std::invalid_argument("invalid FP4 cache width");
        }
        return width / 2 + width / block;
    }

    const Source &lookup(size_t layer) const {
        int owner = owners_.at(layer);
        if (owner < 0) {
            throw std::invalid_argument("local layer has no global cache");
        }
        return sources_.at(owner);
    }

    static void read(runtime::Runtime &rt, const runtime::Tensor &storage, const runtime::Tensor &ids, int64_t group, runtime::Tensor &out) {
        using Op = infini::ops::UnpackFp4Rows;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()), storage, ids, group, out);
    }

public:
    struct Shape {
        size_t full_rows, pair_rows, head_dim, index_dim;

        size_t bytes(const StatePlan &plan) const {
            size_t stride = row_bytes(head_dim, kv_block) + row_bytes(index_dim, index_block);
            size_t total = 0;
            for (size_t i = 0; i < plan.layers.size(); ++i) {
                const auto &layer = plan.layers[i];
                if (layer.kv_source != int(i)) {
                    continue;
                }
                auto n = layer.ratio == 2 ? pair_rows : full_rows;
                if (!n || n > INT32_MAX || n > (SIZE_MAX - total) / stride) {
                    throw std::invalid_argument("invalid global cache capacity");
                }
                total += n * stride;
            }
            return total;
        }
    };

    GlobalCache(runtime::Runtime &rt, const StatePlan &plan, Shape shape) : sources_(plan.layers.size()) {
        shape.bytes(plan);
        for (size_t i = 0; i < plan.layers.size(); ++i) {
            const auto &layer = plan.layers[i];
            owners_.push_back(layer.kv_source);
            ratios_.push_back(layer.ratio);
            if (layer.kv_source != int(i)) {
                continue;
            }
            auto rows = layer.ratio == 2 ? shape.pair_rows : shape.full_rows;
            auto alloc = [&](size_t stride) { return runtime::Tensor::empty(rt, {rows, stride}, runtime::DataType::kUInt8); };
            sources_[i] = {alloc(row_bytes(shape.head_dim, kv_block)), alloc(row_bytes(shape.index_dim, index_block))};
        }
    }

    const runtime::Tensor &packed_keys(size_t layer) const { return lookup(layer).keys; }
    const runtime::Tensor &packed_kv(size_t layer) const { return lookup(layer).kv; }
    int ratio(size_t layer) const { return ratios_.at(layer); }

    // Physical ids from the full or paired page table. Incomplete groups,
    // idle replicas and padding use -1, never a writable sentinel row.
    void publish(runtime::Runtime &rt, size_t layer, const runtime::Tensor &ids, const runtime::Tensor &kv, const runtime::Tensor &keys) {
        if (owners_.at(layer) != int(layer)) {
            throw std::invalid_argument("only KV sources may write global rows");
        }
        auto &source = sources_[layer];
        using Op = infini::ops::PackFp4Rows;
        auto cfg = Op::DefaultConfig(rt.device().type());
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, cfg, kv, ids, kv_block, source.kv);
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, cfg, keys, ids, index_block, source.keys);
    }
    void gather_kv(runtime::Runtime &rt, size_t layer, const runtime::Tensor &ids, runtime::Tensor &out) const {
        read(rt, lookup(layer).kv, ids, kv_block, out);
    }
    void gather_keys(runtime::Runtime &rt, size_t layer, const runtime::Tensor &ids, runtime::Tensor &out) const {
        read(rt, lookup(layer).keys, ids, index_block, out);
    }

private:
    std::vector<int> ratios_;
};
} // namespace infinilm::v2::deepseek_v41
