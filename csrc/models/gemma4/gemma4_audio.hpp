#pragma once

#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

namespace infinilm::models::gemma4 {

class Gemma4AudioModel : public weights::ModelWeights {
public:
    Gemma4AudioModel(runtime::Runtime &runtime, const AudioConfig &config, runtime::DataType dtype);

    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &features,
                            size_t soft_tokens) const;

private:
    class SubsampleProjection;
    class EncoderLayer;
    class OutputProjection;

    AudioConfig config_;
    runtime::DataType dtype_;
    runtime::Tensor positions_;
    std::shared_ptr<SubsampleProjection> subsample_;
    std::vector<std::shared_ptr<EncoderLayer>> layers_;
    std::shared_ptr<OutputProjection> output_proj_;
};

} // namespace infinilm::models::gemma4
