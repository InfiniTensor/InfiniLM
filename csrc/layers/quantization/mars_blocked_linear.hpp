#pragma once
#if defined(WITH_MARS) && __has_include(<base/blocked_bf16_linear.h>)
#define INFINILM_HAS_BLOCKED_BF16_LINEAR 1
#include "../../execution/submit.hpp"
#include "none_quantization.hpp"
#include <base/blocked_bf16_linear.h>
#if __has_include(<base/compact_bf16_weight.h>)
#include <base/compact_bf16_weight.h>
#define INFINILM_HAS_COMPACT_BF16_WEIGHT 1
#endif
#include <cstdlib>
#include <string_view>

namespace infinilm::quantization {
// A packed binding owns the only copy of the local projection weight.
// The same binding accepts dense prefill rows and fused decode inputs.
class MarsBlockedLinear final : public NoneQuantization {
    using Tensor = runtime::Tensor;
    using Op = infini::ops::BlockedBf16Linear;

public:
    static bool enabled() {
        const auto *opt = std::getenv("INFINILM_MARS_BLOCKED_LINEAR");
        return opt && std::string_view(opt) == "1" && !Op::active_implementation_indices(runtime::Device::Type::kMars).empty();
    }

    static std::shared_ptr<BaseQuantization> pack(runtime::Runtime &rt, ParamsMap &params) {
        const auto src = params.at("weight");
        if (!src || src->ndim() != 2) {
            throw std::invalid_argument("Mars BF16 projection requires a matrix");
        }
        const auto n = src->size(0), k = src->size(1);
        if (src->dtype() != runtime::DataType::kBFloat16 || src->device() != rt.device() || !src->is_contiguous()
            || !((k == 8192 && (n == 3072 || n == 7424)) || (n == 8192 && (k == 1024 || k == 3712)))) {
            throw std::invalid_argument("Unexpected Mars BF16 projection weight");
        }
        auto tiles = src->view({n / 16, 16, k / 32, 4, 8})->permute({2, 0, 3, 1, 4});
        auto packed = Tensor::empty_parameter(rt, tiles->shape(), src->dtype());
        auto binding = std::make_shared<MarsBlockedLinear>();
        try {
            packed->copy_from(rt, tiles);
            rt.syncStream();
        } catch (...) {
            try {
                rt.syncStream();
            } catch (...) { std::terminate(); }
            throw;
        }
#ifdef INFINILM_HAS_COMPACT_BF16_WEIGHT
        using Compact = infini::ops::CompactBf16Weight;
        const auto *compact = std::getenv("INFINILM_MARS_COMPACT_BF16");
        if (compact && std::string_view(compact) == "1" && !Compact::active_implementation_indices(rt.device().type()).empty()) {
            auto shape = packed->shape();
            shape.back() = 7;
            auto encoded = Tensor::empty_parameter(rt, shape, src->dtype());
            auto status = Tensor::empty(rt, {2}, runtime::DataType::kInt32);
            int32_t flags[2]{};
            try {
                execution::submit<Compact>(rt, Compact::DefaultConfig(rt.device().type()), packed, encoded, status);
                rt.memcpyD2H(flags, status->data(), sizeof(flags));
            } catch (...) {
                try {
                    rt.syncStream();
                } catch (...) { std::terminate(); }
                throw;
            }
            if (flags[1]) {
                throw std::runtime_error("Mars BF16 projection failed lossless verification");
            }
            // A shard with more than 128 exceptions per group keeps all its BF16 tiles.
            if (!flags[0]) {
                packed = std::move(encoded);
            }
        }
#endif
        params.at("weight") = packed;
        return binding;
    }

    std::shared_ptr<BaseQuantization> process_weights_after_loading(runtime::Runtime &rt, ParamsMap &params, bool transpose, int) const override {
        return transpose ? pack(rt, params) : nullptr;
    }

    std::vector<SplitParam> split_params(const std::unordered_map<std::string, weights::Weight> &params,
                                         const std::vector<SplitInfo> &splits, int dim, int rank, int size, int heads) const override {
        auto weight = params.at("weight").tensor();
        if (weight->ndim() == 2) {
            return NoneQuantization::split_params(params, splits, dim, rank, size, heads);
        }
        std::vector<SplitParam> result;
        for (const auto &s : splits) {
            auto start = s.start;
            if (weight->size(1) == 7424 / 16 && start == 3696) {
                start = 3712;
            }
            if (dim != 0 || start % 16 || s.size % 16) {
                throw std::invalid_argument("Unaligned Mars projection slice");
            }
            result.push_back({s.prefix + ".weight", weights::Weight(weight->narrow({{1, start / 16, s.size / 16}}), 1, rank, size, s.num_shards)});
            if (params.count("bias")) {
                result.push_back({s.prefix + ".bias", weights::Weight(params.at("bias")->narrow({{0, s.start, s.size}}), 0, rank, size, s.num_shards)});
            }
        }
        return result;
    }

    static Tensor project(runtime::Runtime &rt, const Tensor &input, const Tensor &weight,
                          const Tensor &residual = {}, const Tensor &norm = {}, float eps = 0.0f) {
        auto shape = input->shape();
        const auto width = shape.back();
        const auto rows = input->numel() / width;
        shape.back() = weight->size(1) * 16;
        auto output = Tensor::empty(rt, shape, input->dtype());
        std::optional<Tensor> r, w;
        if (residual) {
            r = residual->view({rows, width});
            w = norm;
        }
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              input->view({rows, width}), weight, r, w, eps, output->view({rows, shape.back()}));
        return output;
    }

#ifdef INFINIOPS_MARS_TILED_SWIGLU
    // Keep the physical [channel group, row, lane] shape across the two
    // submissions so a normal row-major down input remains unambiguous.
    static Tensor gate_swiglu(runtime::Runtime &rt, const Tensor &x, const Tensor &weight, const Tensor &residual, const Tensor &norm, float eps) {
        const auto rows = x->size(1);
        auto tiles = Tensor::empty(rt, {464, rows, 8}, x->dtype());
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              x->view({rows, 8192}), weight, std::optional<Tensor>{residual->view({rows, 8192})}, std::optional<Tensor>{norm}, eps, tiles);
        return tiles;
    }
#endif

    Tensor forward(runtime::Runtime &rt, const ParamsMap &params, const Tensor &input, bool bias, float alpha) const override {
        const auto &weight = params.at("weight");
        if (weight->ndim() == 2) {
            return NoneQuantization::forward(rt, params, input, bias, alpha);
        }
        if (alpha != 1.f) {
            throw std::invalid_argument("Mars blocked projection requires unit scale");
        }
#ifdef INFINIOPS_MARS_TILED_SWIGLU
        if (weight->size(0) == 3712 / 32 && input->ndim() == 3 && input->size(0) == 464 && input->size(2) == 8) {
            if (bias) {
                throw std::invalid_argument("Unexpected tiled down projection bias");
            }
            const auto rows = input->size(1);
            auto result = Tensor::empty(rt, {1, rows, 8192}, input->dtype());
            execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                                  input, weight, std::optional<Tensor>{}, std::optional<Tensor>{}, 0.f, result->view({rows, 8192}));
            return result;
        }
#endif
        auto output = project(rt, input->contiguous(rt), weight);
        if (bias) {
            const auto width = output->shape().back();
            auto y = output->view({output->numel() / width, width});
            execution::submit<infini::ops::Add>(rt, infini::ops::Add::DefaultConfig(rt.device().type()), y, params.at("bias"), y);
        }
        return output;
    }
};
} // namespace infinilm::quantization
#endif
