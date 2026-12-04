#include "gemma4_unified_rope.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <vector>

#include "runtime/context.hpp"
#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../execution/submit.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// 与框架 RoPE 相同的设备判定：这些设备上使用打包表 + RotaryEmbedding；
// 其余（CPU）用分表 + SeparateTableRope。
bool prefers_packed_table(const Device &device) {
    switch (device.type()) {
    case Device::Type::kNvidia:
    case Device::Type::kMetax:
    case Device::Type::kIluvatar:
    case Device::Type::kMoore:
    case Device::Type::kCambricon:
    case Device::Type::kAscend:
    case Device::Type::kHygon:
        return true;
    default:
        return false;
    }
}

// 把宿主 fp32 表按目标 dtype 上传（与框架 RoPE 的上传方式一致：
// F32 直传；BF16/F16 逐元素 round-to-nearest-even 转换后上传）。
template <typename Upload>
void upload_typed(std::vector<float> &data, const DataType &dtype, Upload &&upload) {
    if (dtype == DataType::kFloat32) {
        upload(data);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<bf16_t> converted(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            converted[i] = ::utils::cast<bf16_t, float>(data[i]);
        }
        upload(converted);
    } else if (dtype == DataType::kFloat16) {
        std::vector<fp16_t> converted(data.size());
        for (size_t i = 0; i < data.size(); ++i) {
            converted[i] = ::utils::cast<fp16_t, float>(data[i]);
        }
        upload(converted);
    } else {
        throw std::runtime_error(
            "gemma4_unified ProportionalRoPE cache dtype conversion not supported: "
            + std::to_string(static_cast<int>(dtype)));
    }
}

void upload_host_to(Runtime &runtime, Tensor destination, const void *host_data,
                    const std::vector<size_t> &shape, const DataType &dtype) {
    const auto cpu_device = Device(Device::Type::kCpu, 0);
    auto host = Tensor::from_blob(const_cast<void *>(host_data), shape, dtype, cpu_device);
    destination->copy_from(runtime, host);
}

} // namespace

ProportionalRoPE::ProportionalRoPE(infinilm::runtime::Runtime &runtime,
                                   size_t head_dim,
                                   size_t max_seq_len,
                                   double theta,
                                   size_t rope_angles,
                                   const infinilm::runtime::DataType &dtype)
    : head_dim_(head_dim), max_seq_len_(max_seq_len), theta_(theta),
      rope_angles_(rope_angles), dtype_(dtype) {
    runtime.assertOwnerThread();
    if (head_dim_ < 2 || head_dim_ % 2 != 0) {
        throw std::invalid_argument("ProportionalRoPE requires an even head_dim >= 2");
    }
    if (rope_angles_ == 0 || rope_angles_ * 2 > head_dim_) {
        throw std::invalid_argument("ProportionalRoPE rope_angles must be in (0, head_dim/2]");
    }
    if (max_seq_len_ == 0 || !(theta_ > 0.0)) {
        throw std::invalid_argument("ProportionalRoPE requires positive max_seq_len and theta");
    }
    device_ = runtime.device();
    construction_owner_ = &runtime;

    const size_t cache_dim = head_dim_ / 2;
    std::vector<float> sin_data(max_seq_len_ * cache_dim);
    std::vector<float> cos_data(max_seq_len_ * cache_dim);

    // 与 HF proportional 公式一致（E2 已实测）：分母是 head_dim 而不是 rotary_dim；
    // i >= rope_angles 的频率为 0（cos=1, sin=0 → 该配对维恒等）。
    std::vector<float> inv_freq(cache_dim);
    for (size_t i = 0; i < cache_dim; ++i) {
        if (i < rope_angles_) {
            inv_freq[i] = 1.0f / std::pow(static_cast<float>(theta_), 2.0f * static_cast<float>(i) / static_cast<float>(head_dim_));
        } else {
            inv_freq[i] = 0.0f;
        }
    }
    for (size_t pos = 0; pos < max_seq_len_; ++pos) {
        for (size_t i = 0; i < cache_dim; ++i) {
            const float angle = static_cast<float>(pos) * inv_freq[i];
            sin_data[pos * cache_dim + i] = std::sin(angle);
            cos_data[pos * cache_dim + i] = std::cos(angle);
        }
    }

    try {
        if (prefers_packed_table(device_)) {
            // 打包布局与框架一致：每行 [cos 半 | sin 半]，形状 [max_seq, head_dim]。
            std::vector<float> combined(max_seq_len_ * head_dim_);
            for (size_t pos = 0; pos < max_seq_len_; ++pos) {
                std::copy_n(cos_data.begin() + static_cast<long>(pos * cache_dim), cache_dim,
                            combined.begin() + static_cast<long>(pos * head_dim_));
                std::copy_n(sin_data.begin() + static_cast<long>(pos * cache_dim), cache_dim,
                            combined.begin() + static_cast<long>(pos * head_dim_ + cache_dim));
            }
            cos_sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, head_dim_}, dtype_);
            upload_typed(combined, dtype_, [&](auto &typed_data) {
                upload_host_to(runtime, cos_sin_cache_, typed_data.data(),
                               {max_seq_len_, head_dim_}, dtype_);
            });
        } else {
            sin_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, cache_dim}, dtype_);
            cos_cache_ = Tensor::empty_parameter(runtime, {max_seq_len_, cache_dim}, dtype_);
            upload_typed(sin_data, dtype_, [&](auto &typed_data) {
                upload_host_to(runtime, sin_cache_, typed_data.data(),
                               {max_seq_len_, cache_dim}, dtype_);
            });
            upload_typed(cos_data, dtype_, [&](auto &typed_data) {
                upload_host_to(runtime, cos_cache_, typed_data.data(),
                               {max_seq_len_, cache_dim}, dtype_);
            });
        }
        runtime.syncStream();
    } catch (...) {
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor ProportionalRoPE::forward(infinilm::runtime::Runtime &runtime,
                                                    const infinilm::runtime::Tensor &x,
                                                    const infinilm::runtime::Tensor &pos,
                                                    bool in_place) const {
    runtime.assertOwnerThread();
    if (construction_owner_ != &runtime) {
        throw std::invalid_argument("ProportionalRoPE cache belongs to another Runtime owner");
    }
    if (runtime.device() != device_ || x->device() != device_ || pos->device() != device_) {
        throw std::invalid_argument(
            "ProportionalRoPE Runtime, input, positions and cache devices must agree");
    }
    Tensor y = in_place ? Tensor(x) : Tensor::empty(runtime, x->shape(), x->dtype());
    if (!in_place) {
        y->copy_from(runtime, x);
    }
    if (cos_sin_cache_) {
        // GPU 系：打包表 + RotaryEmbedding（与框架 RoPE 在 metax 上的路径完全一致；
        // GPT_NEOX=true 表示半拆分配对，与 HF apply_rotary_pos_emb 语义一致）。
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
            pos, y, std::optional<Tensor>{}, cos_sin_cache_,
            static_cast<int64_t>(
                x->ndim() == pos->ndim() + 2 ? x->size(x->ndim() - 1) : head_dim_),
            /*gpt_neox=*/true, int64_t{0}, false);
        INFINILM_TRACE_OP(RotaryEmbedding, y);
        return y;
    }
    // CPU：分表 + SeparateTableRope（该 op 的 CUDA 实现 NVIDIA-gated，metax 不可用，
    // 因此 GPU 系绝不走这里）。
    infinilm::execution::submit<infini::ops::SeparateTableRope>(
        runtime, infinilm::execution::RecordingPolicy::HostOnly,
        infini::ops::SeparateTableRope::DefaultConfig(runtime.device().type()),
        x, pos, sin_cache_, cos_cache_, true, y);
    INFINILM_TRACE_OP(RoPE, y);
    return y;
}

} // namespace infinilm::models::gemma4_unified
