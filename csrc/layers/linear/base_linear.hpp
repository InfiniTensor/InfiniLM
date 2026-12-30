#pragma once

#include <cstdio>

#include "../../weights/weights.hpp"
#include "../quantization/quantization.hpp"
#include "../quantization/w4_execution.hpp"
#include <infiniccl/infiniccl.h>
#include <optional>

namespace infinilm::nn {

using infinilm::weights::Weight;

class BaseLinear : public infinilm::weights::ModelWeights {
protected:
    bool skip_weight_ = false;
    infinilm::runtime::Device device_;

public:
    // Runtime-first supply.
    BaseLinear(infinilm::runtime::Runtime &runtime, size_t in_features, size_t out_features,
               std::shared_ptr<infinilm::quantization::BaseQuantization> quantization = std::make_shared<infinilm::quantization::NoneQuantization>(nullptr),
               bool bias = true,
               const infinilm::runtime::DataType &dtype = infinilm::runtime::DataType::kFloat32,
               int split_dim = -1, int tp_rank = 0, int tp_size = 1,
               int tp_num_heads = -1, bool skip_weight = false);

    // Forward pass: output = input @ weight.T + bias
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &input) const;

    // Forward pass with residual connection
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &input,
                                      infinilm::runtime::Tensor &residual) const;

    // Module information
    size_t in_features() const { return in_features_; }
    size_t out_features() const { return out_features_; }
    bool has_bias() const { return has_bias_; }
    infinilm::runtime::DataType dtype() const { return dtype_; }
    infinilm::runtime::DataType output_dtype() const { return output_dtype_; }
    float alpha() const { return alpha_; }
    void set_alpha(float alpha) { alpha_ = alpha; }

    // Accessors for parameters (backward compatible)
    infinilm::runtime::Tensor weight() const;

    // Tied heads: one-shot flag storage.  Declared before its users.
    static bool &skip_next_weight() {
        static bool flag = false;
        return flag;
    }

    // Tied heads: arm a one-shot flag so the NEXT BaseLinear construction
    // skips its "weight" allocation.  Used by Gemma4's tied lm_head, whose
    // private 1.88 GiB matrix does not fit beside the real weights.
    static void arm_skip_next_weight() { skip_next_weight() = true; }

    // Tied heads: skip allocating "weight" at construction time.
    void set_skip_weight(bool v) { skip_weight_ = v; }

    // Tied heads: replace this layer's "weight" with an existing tensor so the
    // layer shares another module's storage instead of holding a private copy.
    // Used by Gemma4, whose lm_head is tied to embed_tokens; a private
    // vocab-sized matrix does not fit next to the 22.28 GiB of real weights on
    // a 32 GiB device.
    void tie_weight(const infinilm::runtime::Tensor &shared) {
        this->bind_derived_weight("weight", shared);
        // compute_linear() reads bound_params_, not local_weights_, so the tie
        // must update both or the head forwards with no weight.
        bound_params_["weight"] = shared;
    }
    infinilm::runtime::Tensor bias() const;

    std::shared_ptr<infinilm::quantization::BaseQuantization> get_quantization() const { return quantization_; }
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;
    void validate_awq_metadata(infinilm::runtime::Runtime &runtime) const;
    // Pure checkpoint metadata + constructor geometry, never device-value readback.
    std::optional<int64_t> validate_gptq_metadata(
        infinilm::runtime::Runtime &runtime) const;
    // Loading-only stage; raw Parameter registrations and published binding stay
    // unchanged until publish. Caller must complete raw TP/fused loading first.
    std::shared_ptr<const infinilm::quantization::W4Execution> prepare_w4_after_loading(
        infinilm::runtime::Runtime &runtime);
    // Precondition: nonnull candidate returned by this layer's successful prepare;
    // model/worker must be quiescent.
    void publish_w4_after_loading(std::shared_ptr<const infinilm::quantization::W4Execution> candidate) noexcept;

    // Split fused linear parameters into named sub-parameters
    std::vector<infinilm::quantization::SplitParam> split_params(
        const std::vector<infinilm::quantization::SplitInfo> &splits,
        int tp_rank, int tp_size, int tp_num_heads) const;

    // Allow subclasses to access the raw parameters map
    const infinilm::weights::Weight &get_parameter_ref(const std::string &name) const;

protected:
    infinilm::runtime::Tensor compute_linear(infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &input) const;
    infinilm::runtime::Tensor compute_linear_allreduce(
        infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor &input, infinicclComm_t communicator) const;

    bool retained_gptq_scale_table() const;
    size_t in_features_;
    size_t out_features_;
    bool has_bias_;
    infinilm::runtime::DataType dtype_;
    const infinilm::runtime::DataType output_dtype_;
    int split_dim_ = -1;
    const int loading_tp_rank_;
    const int loading_tp_size_;
    float alpha_ = 1.0f;
    std::shared_ptr<infinilm::quantization::BaseQuantization> quantization_;
    // Bound once at construction and refreshed after post-load repacking.
    // The Tensor handles share the parameter storage while weights are loaded.
    infinilm::quantization::ParamsMap bound_params_;
    std::shared_ptr<const infinilm::quantization::W4Execution> w4_execution_;
    std::weak_ptr<const infinilm::quantization::W4Execution> w4_staged_identity_;
    bool w4_prepared_ = false; // successful prepare is single-use, not a model Ready state
    // Typed loading is one attempt, including a successful no-op. This is not
    // Ready: a failed transformation may have mutated shared quantization state.
    bool typed_postload_started_ = false;
};

} // namespace infinilm::nn
