#pragma once
#include "execution/submit.hpp"
#include <base/hc_combine.h>
#include <base/hc_mix.h>

namespace infinilm::v2::deepseek_v41 {

// The attention pre-mix belongs to the FFN and the FFN pre-mix to the next
// layer (or final norm). Never feed a sublayer from its own fresh pre-mix.
// Keep weights separate from graph-bucket scratch so multiple buckets share them.
struct HyperConnections {
    runtime::Tensor weight, scale, bias;
    float rms_eps, eps;
    int64_t iterations;

    static void collapse(runtime::Runtime &rt, const runtime::Tensor &streams, const runtime::Tensor &previous, runtime::Tensor &input) {
        using Op = infini::ops::HcCombine;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              streams, previous, std::optional<runtime::Tensor>{}, input);
    }

    void begin(runtime::Runtime &rt, const runtime::Tensor &streams, const runtime::Tensor &previous, runtime::Tensor &input, runtime::Tensor &next) const {
        // Reading previous first also allows a single coefficient buffer.
        collapse(rt, streams, previous, input);
        using Op = infini::ops::HcMix;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              streams, weight, scale, bias, rms_eps, eps, iterations, next);
    }

    static void finish(runtime::Runtime &rt, const runtime::Tensor &streams, const runtime::Tensor &next, const runtime::Tensor &branch, runtime::Tensor &output) {
        using Op = infini::ops::HcCombine;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              streams, next, std::make_optional(branch), output);
    }
};
} // namespace infinilm::v2::deepseek_v41
