#pragma once

#include "../../execution/submit.hpp"
#include "../../runtime/runtime.hpp"
#include "gemma4_ops.hpp"

#include <base/add.h>
#include <base/cast.h>
#include <base/cat.h>
#include <base/clamp.h>
#include <base/conv1d.h>
#include <base/conv2d.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/gather.h>
#include <base/gelu.h>
#include <base/gemm.h>
#include <base/glu.h>
#include <base/layer_norm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/silu.h>
#include <base/softmax.h>
#include <base/softplus.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

inline uint16_t float_to_bf16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<uint16_t>(bits >> 16);
}

inline float bf16_bits_to_float(uint16_t bits) {
    uint32_t value = static_cast<uint32_t>(bits) << 16;
    float result = 0.0f;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

inline double tensor_scalar_to_double(const infinilm::runtime::Tensor &host) {
    if (!host) {
        throw std::invalid_argument("Gemma4 scalar metadata tensor is empty");
    }
    switch (host->dtype()) {
    case infinilm::runtime::DataType::kBFloat16: {
        uint16_t bits = 0;
        std::memcpy(&bits, host->data(), sizeof(bits));
        return static_cast<double>(bf16_bits_to_float(bits));
    }
    case infinilm::runtime::DataType::kFloat32: {
        float value = 0.0f;
        std::memcpy(&value, host->data(), sizeof(value));
        return static_cast<double>(value);
    }
    case infinilm::runtime::DataType::kFloat64: {
        double value = 0.0;
        std::memcpy(&value, host->data(), sizeof(value));
        return value;
    }
    default:
        throw std::invalid_argument("Gemma4 unsupported scalar dtype");
    }
}

inline double read_device_scalar(infinilm::runtime::Runtime &runtime,
                                 const infinilm::runtime::Tensor &tensor) {
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto host = tensor->device().type() == infinilm::runtime::Device::Type::kCpu
                  ? tensor
                  : tensor->to(runtime, cpu_device);
    runtime.syncStream();
    return tensor_scalar_to_double(host);
}

inline std::vector<uint8_t> download_contiguous(infinilm::runtime::Runtime &runtime,
                                                const infinilm::runtime::Tensor &tensor) {
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto contiguous = tensor->is_contiguous() ? tensor : tensor->contiguous(runtime);
    auto host = contiguous->device().type() == infinilm::runtime::Device::Type::kCpu
                  ? contiguous
                  : contiguous->to(runtime, cpu_device);
    runtime.syncStream();
    std::vector<uint8_t> bytes(host->nbytes());
    if (!bytes.empty()) {
        std::memcpy(bytes.data(), host->data(), bytes.size());
    }
    return bytes;
}

inline infinilm::runtime::Tensor gemma4_persist_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &src) {
    auto cont = src->is_contiguous() ? src : src->contiguous(runtime);
    auto dst = infinilm::runtime::Tensor::empty_parameter(
        runtime, cont->shape(), cont->dtype());
    dst->copy_from(runtime, cont);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    return dst;
}

inline infinilm::runtime::Tensor upload_bf16(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &values,
    const infinilm::runtime::Shape &shape,
    bool persistent = false) {
    std::vector<uint16_t> bits(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        bits[i] = float_to_bf16_bits(values[i]);
    }
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto host = infinilm::runtime::Tensor::from_blob(
        bits.data(), shape, infinilm::runtime::DataType::kBFloat16, cpu_device);
    auto device = persistent
                    ? infinilm::runtime::Tensor::empty_parameter(
                          runtime, shape, infinilm::runtime::DataType::kBFloat16)
                    : infinilm::runtime::Tensor::empty(
                          runtime, shape, infinilm::runtime::DataType::kBFloat16);
    device->copy_from(runtime, host);
    runtime.syncStream();
    return device;
}

inline infinilm::runtime::Tensor upload_f32(
    infinilm::runtime::Runtime &runtime,
    const std::vector<float> &values,
    const infinilm::runtime::Shape &shape) {
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto host = infinilm::runtime::Tensor::from_blob(
        const_cast<float *>(values.data()), shape,
        infinilm::runtime::DataType::kFloat32, cpu_device);
    auto device = infinilm::runtime::Tensor::empty(
        runtime, shape, infinilm::runtime::DataType::kFloat32);
    device->copy_from(runtime, host);
    runtime.syncStream();
    return device;
}

inline infinilm::runtime::Tensor upload_i64(
    infinilm::runtime::Runtime &runtime,
    const std::vector<int64_t> &values,
    const infinilm::runtime::Shape &shape,
    bool persistent = false) {
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto host = infinilm::runtime::Tensor::from_blob(
        const_cast<int64_t *>(values.data()), shape,
        infinilm::runtime::DataType::kInt64, cpu_device);
    auto device = persistent
                    ? infinilm::runtime::Tensor::empty_parameter(
                          runtime, shape, infinilm::runtime::DataType::kInt64)
                    : infinilm::runtime::Tensor::empty(
                          runtime, shape, infinilm::runtime::DataType::kInt64);
    device->copy_from(runtime, host);
    runtime.syncStream();
    return device;
}

inline infinilm::runtime::Tensor upload_i32(
    infinilm::runtime::Runtime &runtime,
    const std::vector<int32_t> &values,
    const infinilm::runtime::Shape &shape,
    bool persistent = false) {
    const infinilm::runtime::Device cpu_device{infinilm::runtime::Device::Type::kCpu, 0};
    auto host = infinilm::runtime::Tensor::from_blob(
        const_cast<int32_t *>(values.data()), shape,
        infinilm::runtime::DataType::kInt32, cpu_device);
    auto device = persistent
                    ? infinilm::runtime::Tensor::empty_parameter(
                          runtime, shape, infinilm::runtime::DataType::kInt32)
                    : infinilm::runtime::Tensor::empty(
                          runtime, shape, infinilm::runtime::DataType::kInt32);
    device->copy_from(runtime, host);
    runtime.syncStream();
    return device;
}

inline infinilm::runtime::Tensor gemma4_cast(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    infinilm::runtime::DataType dtype) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), dtype);
    gemma4_op_checked("Cast", [&] {
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
            input, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_clamp_scalar(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    double min_value,
    double max_value) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("Clamp", [&] {
        infinilm::execution::submit<infini::ops::Clamp>(
            runtime, infini::ops::Clamp::DefaultConfig(runtime.device().type()),
            input, std::optional<double>{min_value}, std::optional<double>{max_value}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_gemm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b,
    float alpha = 1.0f,
    float beta = 0.0f,
    const std::optional<infinilm::runtime::Tensor> &c = std::nullopt) {
    auto shape = a->shape();
    shape.back() = b->size(b->ndim() - 1);
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, a->dtype());
    gemma4_op_checked("Gemm", [&] {
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(runtime.device().type()),
            a, b, c, std::optional<float>{alpha}, std::optional<float>{beta},
            std::optional<int>{}, std::optional<int>{}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_softmax(
    infinilm::runtime::Runtime &runtime,
    infinilm::runtime::Tensor input,
    int64_t dim = -1) {
    gemma4_op_checked("Softmax", [&] {
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infini::ops::Softmax::DefaultConfig(runtime.device().type()),
            input, dim, std::optional<infinilm::runtime::DataType>{}, input);
    });
    return input;
}

inline infinilm::runtime::Tensor gemma4_cat(
    infinilm::runtime::Runtime &runtime,
    const std::vector<infinilm::runtime::Tensor> &inputs,
    int64_t dim) {
    if (inputs.empty()) {
        throw std::invalid_argument("Gemma4 Cat requires at least one input");
    }
    auto shape = inputs.front()->shape();
    const int64_t rank = static_cast<int64_t>(shape.size());
    int64_t axis = dim < 0 ? dim + rank : dim;
    if (axis < 0 || axis >= rank) {
        throw std::invalid_argument("Gemma4 Cat axis out of range");
    }
    size_t total = 0;
    for (const auto &item : inputs) {
        total += item->size(axis);
    }
    shape[axis] = total;
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, inputs.front()->dtype());
    gemma4_op_checked("Cat", [&] {
        infinilm::execution::submit<infini::ops::Cat>(
            runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()),
            inputs, dim, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_embedding(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &indices,
    const infinilm::runtime::Tensor &weight) {
    if (weight->ndim() != 2) {
        throw std::invalid_argument("Gemma4 embedding weight must be 2D");
    }
    auto out_shape = indices->shape();
    out_shape.push_back(weight->size(1));
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, weight->dtype());
    auto idx = indices->is_contiguous() ? indices : indices->contiguous(runtime);
    gemma4_op_checked("Embedding", [&] {
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            idx, weight, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_silu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("Silu", [&] {
        infinilm::execution::submit<infini::ops::Silu>(
            runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()),
            input, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_glu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) {
    auto shape = input->shape();
    if (shape.empty() || shape.back() % 2 != 0) {
        throw std::invalid_argument("Gemma4 GLU requires even last dimension");
    }
    shape.back() /= 2;
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, input->dtype());
    gemma4_op_checked("Glu", [&] {
        infinilm::execution::submit<infini::ops::Glu>(
            runtime, infini::ops::Glu::DefaultConfig(runtime.device().type()),
            input, int64_t{-1}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_softplus(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("Softplus", [&] {
        infinilm::execution::submit<infini::ops::Softplus>(
            runtime, infini::ops::Softplus::DefaultConfig(runtime.device().type()),
            input, double{1.0}, double{20.0}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_gather(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &index,
    int64_t dim) {
    auto out = infinilm::runtime::Tensor::empty(runtime, index->shape(), input->dtype());
    gemma4_op_checked("Gather", [&] {
        infinilm::execution::submit<infini::ops::Gather>(
            runtime, infini::ops::Gather::DefaultConfig(runtime.device().type()),
            input, index, dim, false, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_conv2d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight) {
    const auto in_shape = input->shape();
    const auto w_shape = weight->shape();
    if (in_shape.size() != 4 || w_shape.size() != 4) {
        throw std::invalid_argument("Gemma4 Conv2d expects NCHW input and OIHW weight");
    }
    const size_t out_h = (in_shape[2] + 2 - w_shape[2]) / 2 + 1;
    const size_t out_w = (in_shape[3] + 2 - w_shape[3]) / 2 + 1;
    auto out = infinilm::runtime::Tensor::empty(
        runtime, {in_shape[0], w_shape[0], out_h, out_w}, input->dtype());
    gemma4_op_checked("Conv2d", [&] {
        infinilm::execution::submit<infini::ops::Conv2d>(
            runtime, infini::ops::Conv2d::DefaultConfig(runtime.device().type()),
            input, weight, std::optional<infinilm::runtime::Tensor>{},
            std::vector<int64_t>{2, 2}, std::vector<int64_t>{1, 1},
            std::vector<int64_t>{1, 1}, int64_t{1}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_layer_norm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    float eps) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("LayerNorm", [&] {
        infinilm::execution::submit<infini::ops::LayerNorm>(
            runtime, infini::ops::LayerNorm::DefaultConfig(runtime.device().type()),
            input, weight, std::optional<infinilm::runtime::Tensor>{}, eps, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_conv1d(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight,
    int64_t groups) {
    const auto in_shape = input->shape();
    const auto w_shape = weight->shape();
    if (in_shape.size() != 3 || w_shape.size() != 3) {
        throw std::invalid_argument("Gemma4 Conv1d expects NCL input and out/in/kernel weight");
    }
    const size_t out_len = in_shape[2] - w_shape[2] + 1;
    auto out = infinilm::runtime::Tensor::empty(
        runtime, {in_shape[0], w_shape[0], out_len}, input->dtype());
    gemma4_op_checked("Conv1d", [&] {
        infinilm::execution::submit<infini::ops::Conv1d>(
            runtime, infini::ops::Conv1d::DefaultConfig(runtime.device().type()),
            input, weight, std::optional<infinilm::runtime::Tensor>{},
            std::vector<int64_t>{1}, std::vector<int64_t>{0},
            std::vector<int64_t>{1}, groups, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_relu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) {
    return gemma4_clamp_scalar(runtime, input, 0.0, 1e30);
}

inline infinilm::runtime::Tensor gemma4_make_ones(
    infinilm::runtime::Runtime &runtime,
    const std::vector<size_t> &shape,
    infinilm::runtime::DataType dtype) {
    auto out = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    gemma4_op_checked("FillOnes", [&] {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            out, 1.0, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_make_zeros(
    infinilm::runtime::Runtime &runtime,
    const std::vector<size_t> &shape,
    infinilm::runtime::DataType dtype,
    bool persistent = false) {
    auto out = persistent
                 ? infinilm::runtime::Tensor::empty_parameter(runtime, shape, dtype)
                 : infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    gemma4_op_checked("FillZeros", [&] {
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            out, 0.0, out);
    });
    return out;
}

} // namespace infinilm::models::gemma4
