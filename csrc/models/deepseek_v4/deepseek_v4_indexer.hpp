#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../layers/linear/base_linear.hpp"
#include "deepseek_v4_compressor.hpp"

namespace infinilm::models::deepseek_v4 {
struct DecodeGraphPlan;

// Decode can reuse the same normalized block-FP8 query for both projections.
// An empty scales tensor keeps the ordinary BF16 linear path.
struct DeepseekV4QueryInput {
    runtime::Tensor values, scales;
    runtime::Tensor project(runtime::Runtime &runtime, const nn::BaseLinear &linear) const;
};
class DeepseekV4Indexer : public weights::ModelWeights {
public:
    struct Projection {
        runtime::Tensor query, weights, compressed;
    };
    DeepseekV4Indexer(runtime::Runtime &runtime, const config::ModelConfig &config, const runtime::Tensor &projection);
    Projection project(runtime::Runtime &runtime, const runtime::Tensor &projection, const DeepseekV4QueryInput &qr,
                       const runtime::Tensor &positions, const runtime::Tensor &table, bool select, const DecodeGraphPlan *plan) const;
    std::vector<runtime::Tensor> forward(runtime::Runtime &runtime, const std::vector<Projection> &projections,
                                         const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4LayerState *> &states,
                                         const runtime::Tensor &table) const;

    const DeepseekV4Compressor &compressor() const { return *compressor_; }
    runtime::Tensor forward_prepared(runtime::Runtime &runtime, const Projection &projection,
                                     DecodeGraphPlan &plan, size_t layer, const runtime::Tensor &table, bool physical, bool stored) const;
    size_t heads() const { return heads_; }
    const runtime::Tensor &factors() const { return factors_; }
    const nn::BaseLinear &query_linear() const { return *wq_b_; }
    size_t topk() const { return topk_; }

private:
    size_t heads_, topk_;
    std::shared_ptr<nn::BaseLinear> wq_b_;
    runtime::Tensor factors_;
    std::shared_ptr<DeepseekV4Compressor> compressor_;
};
} // namespace infinilm::models::deepseek_v4
#endif
