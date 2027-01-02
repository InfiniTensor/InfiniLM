#pragma once

#include "../../execution/submit.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * Gemma 4 RMSNorm: `y = x * rsqrt(mean(x^2) + eps) * w`.
 *
 * Unlike Gemma 2/3 (which fold a `1 + w` offset), Gemma 4 initialises `w` to
 * ones and multiplies by it directly.  Modules with `with_scale == false`
 * (V-norm and the multimodal pre-norms) expose no checkpoint tensor and use an
 * all-ones weight, so every layer reduces to a single `RmsNorm` device op.
 */
class Gemma4RMSNorm : public infinilm::weights::ModelWeights {
public:
    Gemma4RMSNorm(infinilm::runtime::Runtime &runtime, size_t normalized_shape,
                  double eps, const infinilm::runtime::DataType &dtype, bool with_scale);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x) const;

    size_t normalized_shape() const { return normalized_shape_; }
    double eps() const { return eps_; }
    bool with_scale() const { return with_scale_; }
    infinilm::runtime::Tensor weight() const { return weight_.tensor(); }

private:
    infinilm::weights::Weight weight_;
    infinilm::runtime::Tensor ones_;
    size_t normalized_shape_{0};
    double eps_{1e-6};
    bool with_scale_{true};
};

} // namespace infinilm::models::gemma4_unified
