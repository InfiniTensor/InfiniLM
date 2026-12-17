#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../cache/deepseek_v4_cache.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::deepseek_v4 {
class DeepseekV4Compressor : public weights::ModelWeights {
public:
    DeepseekV4Compressor(runtime::Runtime &runtime, const config::ModelConfig &config, size_t ratio, size_t dim,
                         const runtime::Tensor &projection, bool indexer = false);
    runtime::Tensor forward(runtime::Runtime &runtime, const std::vector<runtime::Tensor> &projected,
                            const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4CompressState *> &states,
                            const runtime::Tensor &table) const;
    bool store_decode(runtime::Runtime &runtime, const runtime::Tensor &projected,
                      const runtime::Tensor &starts, const runtime::Tensor &slots,
                      const cache::DeepseekV4LayerPages &pages, size_t cache_stride,
                      const runtime::Tensor &table, const DeepseekV4Compressor *indexer,
                      const runtime::Tensor &index, size_t index_capacity,
                      const std::vector<runtime::Tensor> &queries = {},
                      const std::vector<runtime::Tensor> &outputs = {}) const;
    void store_prepared(runtime::Runtime &runtime, const runtime::Tensor &projected,
                        const runtime::Tensor &starts, const runtime::Tensor &slots,
                        const cache::DeepseekV4LayerPages &pages, size_t cache_stride,
                        const runtime::Tensor &table) const;
    const runtime::Tensor &ape() const { return ape_; }
    void process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) override;

private:
    size_t ratio_, dim_;
    double eps_;
    bool indexer_;
    runtime::Tensor ape_, norm_, norm_fp32_;
};
} // namespace infinilm::models::deepseek_v4
#endif
