#pragma once
#include "execution/submit.hpp"
#include <base/topk_sqrt_softplus.h>
#include <nlohmann/json.hpp>

namespace infinilm::v2::deepseek_v41 {

// Gate projection must use FP32; do not round its logits to the hidden
// dtype. Only text routing is supported (gate.bias, never gate.bias_vl).
class TextRouter {
public:
    explicit TextRouter(const nlohmann::json &text)
        : experts_(text.at("n_routed_experts").get<int>()),
          k_(text.at("num_experts_per_tok").get<int>()),
          normalized_(text.at("norm_topk_prob").get<bool>() && k_ > 1),
          factor_(text.at("routed_scaling_factor").get<float>()) {
        if (k_ < 1 || experts_ < k_ || text.at("scoring_func") != "sqrtsoftplus" || text.value("gate_temp", 1.f) != 1.f) {
            throw std::invalid_argument("unsupported DeepSeek V4.1 text gate");
        }
    }
    void select(runtime::Runtime &rt, const runtime::Tensor &logits, const runtime::Tensor &correction,
                runtime::Tensor &weights, runtime::Tensor &indices) const {
        if (logits->ndim() != 2 || logits->size(1) != size_t(experts_) || weights->ndim() != 2 || weights->size(1) != size_t(k_)) {
            throw std::invalid_argument("expert dimensions differ from the text config");
        }
        using Op = infini::ops::TopkSqrtSoftplus;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              logits, correction, normalized_, factor_, weights, indices);
    }

private:
    int experts_, k_;
    bool normalized_;
    float factor_;
};
} // namespace infinilm::v2::deepseek_v41
