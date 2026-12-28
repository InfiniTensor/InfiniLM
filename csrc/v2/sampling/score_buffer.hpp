#pragma once
#include "../../runtime/runtime.hpp"
#include "../../runtime/tensor.hpp"
#include "../../runtime/utils.hpp"
#include "types.hpp"
#include <algorithm>
#include <stdexcept>

namespace infinilm::v2::sampling {

// Keep both ends of the score transfer alive through ticket completion.
class ScoreBuffer {
    std::shared_ptr<runtime::Memory> host_, device_;
    std::vector<SamplingRow> rows_;
    int width_{};

public:
    void prepare(runtime::Runtime &rt, const std::vector<SamplingRow> &rows, int width,
                 std::optional<runtime::Tensor> &values, std::optional<runtime::Tensor> &ids) {
        const size_t bytes = rows.size() * ((3 + width) * sizeof(float) + width * sizeof(int32_t));
        if (!host_ || host_->size() < bytes) {
            host_ = rt.allocatePinnedHostMemory(bytes);
        }
        if (!device_ || device_->size() < bytes) {
            device_ = rt.allocateMemory(bytes);
        }
        rows_ = rows;
        width_ = width;
        const auto n = static_cast<size_t>(width);
        values = runtime::Tensor::from_blob(device_->data(), {rows.size(), 3 + n},
                                            runtime::DataType::kFloat32, rt.device(), device_);
        if (width) {
            ids = runtime::Tensor::from_blob(device_->data() + values.value()->nbytes(), {rows.size(), n},
                                             runtime::DataType::kInt32, rt.device(), device_);
        }
    }
    void download(runtime::Runtime &rt) {
        const size_t bytes = rows_.size() * ((3 + width_) * sizeof(float) + width_ * sizeof(int32_t));
        INFINILM_CHECK_ERROR(infini::rt::runtime::MemcpyAsync(host_->data(), device_->data(), bytes,
                                                              infini::rt::runtime::kMemcpyDeviceToHost, rt.stream()));
    }
    float *values() { return reinterpret_cast<float *>(host_->data()); }
    int32_t *ids() { return reinterpret_cast<int32_t *>(values() + rows_.size() * (width_ + 3)); }

    // Only after the producing stream's completion event has fired.
    void collect(std::vector<TokenScore> &scores) {
        if (rows_.empty()) {
            return;
        }
        scores.resize(rows_.size());
        for (size_t i = 0; i < rows_.size(); ++i) {
            auto &r = rows_[i];
            if (r.top_logprobs < 0) {
                continue;
            }
            auto p = values() + i * (width_ + 3);
            auto &s = scores[i];
            s.logprob = p[0];
            s.sampling_logprob = p[1];
            s.support = r.sampling_mask ? int(p[2]) : 0;
            int n = std::max(s.support, r.top_logprobs);
            if (n > width_) {
                throw std::runtime_error("invalid sampling support size");
            }
            if (n) {
                auto start = ids() + i * width_;
                s.ids.assign(start, start + n);
                s.logprobs.assign(p + 3, p + 3 + n);
            }
        }
        rows_.clear();
    }
};
} // namespace infinilm::v2::sampling
