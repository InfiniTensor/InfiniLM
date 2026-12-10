#pragma once

#include "../../execution/submit.hpp"
#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/cast.h>
#include <base/copy.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/sigmoid.h>
#include <string>

namespace infinilm::models::gemma4::ops {

inline infinilm::runtime::Tensor make_filled_tensor(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype,
    double value) {
    auto t = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

inline infinilm::runtime::Tensor make_filled_param(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Shape &shape,
    infinilm::runtime::DataType dtype,
    double value) {
    auto t = infinilm::runtime::Tensor::empty_parameter(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

inline infinilm::runtime::Tensor add(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime,
        infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

inline void add_inplace(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Add>(
        runtime,
        infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, a);
}

inline infinilm::runtime::Tensor mul(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime,
        infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

inline void mul_inplace(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &a,
    const infinilm::runtime::Tensor &b) {
    infinilm::execution::submit<infini::ops::Mul>(
        runtime,
        infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, a);
}

inline infinilm::runtime::Tensor scale_out(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double alpha) {
    auto s = make_filled_tensor(runtime, {1}, x->dtype(), alpha);
    return mul(runtime, x, s);
}

inline void scale_inplace(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double alpha) {
    auto s = make_filled_tensor(runtime, {1}, x->dtype(), alpha);
    mul_inplace(runtime, x, s);
}

inline infinilm::runtime::Tensor gelu_tanh(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime,
        infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        x, std::string{"tanh"}, out);
    return out;
}

inline infinilm::runtime::Tensor rms_norm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &weight,
    double eps) {
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime,
        infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, weight, static_cast<float>(eps), out);
    return out;
}

inline infinilm::runtime::Tensor cast(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    infinilm::runtime::DataType dst_dtype) {
    if (x->dtype() == dst_dtype) {
        return x;
    }
    const auto dev = runtime.device().type();
    if (dev == infini::ops::Device::Type::kMetax) {
        // Upstream InfiniOps does not ship a native MetaX Cast kernel (only
        // Nvidia/Ascend/CPU). Reuse native MetaX RmsNorm with x_ones (dst_dtype)
        // and weight = src_flat (src_dtype), eps = 0: rms = rsqrt(1.0) = 1.0,
        // yielding an exact bit-faithful GPU cast with zero CPU fallback.
        auto src_contig = x->is_contiguous() ? x : x->contiguous();
        const size_t total = src_contig->numel();
        auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), dst_dtype);
        if (total == 0) {
            return out;
        }
        constexpr size_t kMaxChunk = 1048576; // exact FP32 sum of 1.0f
        auto src_1d = src_contig->view({total});
        auto out_1d = out->view({total});
        for (size_t off = 0; off < total; off += kMaxChunk) {
            const size_t n = std::min(kMaxChunk, total - off);
            auto src_slice = src_1d->narrow({{0, off, n}});
            auto out_slice = out_1d->narrow({{0, off, n}})->view({1, n});
            auto ones = make_filled_tensor(runtime, {1, n}, dst_dtype, 1.0);
            infinilm::execution::submit<infini::ops::RmsNorm>(
                runtime,
                infini::ops::RmsNorm::DefaultConfig(dev),
                ones, src_slice, 0.0f, out_slice);
        }
        return out;
    }
    auto out = infinilm::runtime::Tensor::empty(runtime, x->shape(), dst_dtype);
    infinilm::execution::submit<infini::ops::Cast>(
        runtime,
        infini::ops::Cast::DefaultConfig(dev),
        x, out);
    return out;
}

// Exact softcap: softcap * tanh(x / softcap) == 2 * softcap * sigmoid(x * (2 / softcap)) - softcap.
// Uses native GPU Mul + Sigmoid + Add (zero CPU fallback on CUDA and MetaX C550).
inline void apply_softcap_inplace(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    double softcap) {
    if (softcap <= 0.0) {
        return;
    }
    const auto dtype = x->dtype();
    auto inv_half_cap = make_filled_tensor(runtime, {1}, dtype, 2.0 / softcap);
    auto two_cap = make_filled_tensor(runtime, {1}, dtype, 2.0 * softcap);
    auto neg_cap = make_filled_tensor(runtime, {1}, dtype, -softcap);
    mul_inplace(runtime, x, inv_half_cap);
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime,
        infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
        x, x);
    mul_inplace(runtime, x, two_cap);
    add_inplace(runtime, x, neg_cap);
}

} // namespace infinilm::models::gemma4::ops
