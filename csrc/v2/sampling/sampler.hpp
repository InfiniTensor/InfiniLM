#pragma once
#include "execution/submit.hpp"
#include "score_buffer.hpp"
#include "types.hpp"
#include <algorithm>
#include <stdexcept>

namespace infinilm::v2::sampling {

// A selective InfiniOps build may omit the generated operator entirely.
inline bool available(runtime::Device::Type device) {
#ifdef INFINI_OPS_BASE_SAMPLE_FROM_LOGITS_H_
    return !infini::ops::SampleFromLogits::active_implementation_indices(device).empty();
#else
    (void)device;
    return false;
#endif
}

inline bool required(const std::vector<SamplingRow> &rows) {
    return std::any_of(rows.begin(), rows.end(), [](const SamplingRow &r) { return !r.greedy() || r.top_logprobs >= 0; });
}

// Runs after graph replay. Packed prompt offsets select the final logits
// row for each request when the model has not already gathered the tails.
inline std::vector<TokenScore> sample(runtime::Runtime &rt, const runtime::Tensor &logits,
                                      runtime::Tensor ids, const std::vector<SamplingRow> &rows, const int32_t *offsets = nullptr, ScoreBuffer *pending = nullptr) {
#ifdef INFINI_OPS_BASE_SAMPLE_FROM_LOGITS_H_
    using Op = infini::ops::SampleFromLogits;
    const auto batch = rows.size();
    if (!logits->is_contiguous() || !batch || ids->numel() != batch || ids->dtype() != runtime::DataType::kInt64 || !ids->is_contiguous()) {
        throw std::invalid_argument("invalid V2 sampling tensors");
    }
    const auto vocab = logits->shape().back();
    int candidates = -1;
    std::vector<int32_t> top_k(batch);
    std::vector<float> top_p(batch), temperatures(batch), uniforms(batch);
    std::vector<int64_t> indices(offsets ? batch : 0);
    for (size_t i = 0; i < batch; ++i) {
        const auto &r = rows[i];
        if (offsets) {
            indices[i] = int64_t(offsets[i + 1]) - 1;
        }
        top_k[i] = r.top_k;
        top_p[i] = r.top_p;
        temperatures[i] = r.temperature;
        uniforms[i] = r.uniform;
        candidates = std::max(candidates, r.top_logprobs);
        if (r.sampling_mask) {
            candidates = std::max(candidates, r.greedy() ? 1 : r.top_k);
        }
    }
    if (candidates > 0 && static_cast<size_t>(candidates) > vocab) {
        throw std::invalid_argument("candidate count exceeds vocabulary");
    }

    ScoreBuffer local;
    auto &buffer = pending ? *pending : local;
    std::optional<runtime::Tensor> values, candidate_ids;
    if (candidates >= 0) {
        buffer.prepare(rt, rows, candidates, values, candidate_ids);
    }
    auto host = [batch](void *ptr, runtime::DataType type) {
        return infini::ops::Tensor(ptr, {batch}, type, runtime::Device{runtime::Device::Type::kCpu}, {1});
    };
    std::optional<infini::ops::Tensor> positions;
    if (offsets) {
        positions.emplace(host(indices.data(), runtime::DataType::kInt64));
    }
    execution::submit<Op>(rt, execution::RecordingPolicy::HostOnly, Op::DefaultConfig(rt.device().type()),
                          logits->view({logits->numel() / vocab, vocab}),
                          host(top_k.data(), runtime::DataType::kInt32), host(top_p.data(), runtime::DataType::kFloat32),
                          host(temperatures.data(), runtime::DataType::kFloat32), host(uniforms.data(), runtime::DataType::kFloat32),
                          positions, ids->view({batch}), values, candidate_ids);
    std::vector<TokenScore> scores;
    if (values) {
        buffer.download(rt);
        if (!pending) {
            rt.syncStream();
            buffer.collect(scores);
        }
    }
    return scores;
#else
    throw std::runtime_error("no V2 sampling provider for this build");
#endif
}
} // namespace infinilm::v2::sampling
