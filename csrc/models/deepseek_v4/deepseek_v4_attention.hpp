#pragma once

#include "deepseek_v4_common.hpp"

#include "../../config/model_config.hpp"
#include "infinicore/nn/module.hpp"
#include "infinicore/nn/rmsnorm.hpp"

#include <cstdint>
#include <utility>
#include <vector>

namespace infinilm::models::deepseek_v4 {

class RopePositions;
struct CompressionInput;

// The compressor keeps FP32 state. Overlap (`coff` = 2) is used when `compress_ratio` is 4.
class DeepseekV4Compressor : public infinicore::nn::Module {
public:
    DeepseekV4Compressor(size_t hidden_size,
                         size_t head_dim,
                         int compress_ratio,
                         double eps,
                         const infinicore::DataType &dtype,
                         const infinicore::Device &device);

    void append(const CompressionInput &input, const infinicore::Tensor &state_cache,
                const infinicore::Tensor &compressed_cache, bool fp32_projection) const;
    int compress_ratio() const { return compress_ratio_; }
    size_t head_dim() const { return head_dim_; }

private:
    int compress_ratio_{0};
    size_t head_dim_{0};
    size_t state_width_{0};
    mutable std::vector<float> compress_norm_weight_;
    mutable std::vector<float> compress_ape_;
    mutable infinicore::Tensor compress_norm_dev_;
    mutable infinicore::Tensor compress_inv_freq_dev_;
    double eps_;
    INFINICORE_NN_PARAMETER(ape);
    INFINICORE_NN_MODULE(infinicore::nn::RMSNorm, norm);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, wkv);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, wgate);
};

class DeepseekV4Indexer : public infinicore::nn::Module {
public:
    DeepseekV4Indexer(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                      const infinicore::Device &device,
                      int compress_ratio);

    const DeepseekV4Compressor &compressor() const { return *compressor_; }
    infinicore::Tensor select(const CompressionInput &input, const RopePositions &positions,
                              const infinicore::Tensor &qa, const infinicore::Tensor &rope_cache,
                              const infinicore::Tensor &keys, size_t topk) const;

private:
    size_t heads_;
    INFINICORE_NN_MODULE(infinilm::nn::Linear, wq_b);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, weights_proj);
    INFINICORE_NN_MODULE(DeepseekV4Compressor, compressor);
};

class DeepseekV4Attention : public infinicore::nn::Module {
public:
    DeepseekV4Attention(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                        const infinicore::Device &device,
                        int compress_ratio,
                        size_t layer_idx);

    void process_weights_after_loading() override;
    infinicore::Tensor forward(infinicore::Tensor hidden,
                               const RopePositions &rope_positions,
                               const std::vector<size_t> &req_offsets,
                               const std::vector<size_t> &req_slots,
                               size_t slot_cap) const;
    // Write this layer's sliding-window KV for `hidden` at `positions`.
    // DSpark prefill uses the projected target hidden here and skips the block.
    void cache_context_kv(infinicore::Tensor hidden,
                          const RopePositions &rope_positions,
                          const std::vector<size_t> &req_offsets,
                          const std::vector<size_t> &req_slots,
                          size_t slot_cap) const;

private:
    void ensure_rope_cache(size_t cache_len, const infinicore::Device &device) const;
    size_t layer_idx_{0};
    size_t local_heads_{0};
    size_t head_dim_{0};
    size_t rope_dim_{0};
    size_t local_groups_{0};
    size_t o_lora_{0};
    bool wo_a_w8a16_{false};
    infinicore::Tensor wo_a_dequantized_;
    int compress_ratio_{0};
    int sliding_window_{128};
    size_t index_topk_{512};
    double eps_{1e-6};
    double rope_theta_{10000.0};
    double compress_rope_theta_{160000.0};
    float scale_{1.0f};
    std::vector<float> rope_inv_freq_;
    mutable infinicore::Tensor rope_cache_;
    INFINICORE_NN_PARAMETER(attn_sink);
    INFINICORE_NN_MODULE(infinicore::nn::RMSNorm, q_norm);
    INFINICORE_NN_MODULE(infinicore::nn::RMSNorm, kv_norm);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, wq_a);
    INFINICORE_NN_MODULE(infinilm::nn::ColumnParallelLinear, wq_b);
    INFINICORE_NN_MODULE(infinilm::nn::Linear, wkv);
    INFINICORE_NN_MODULE(infinilm::nn::ColumnParallelLinear, wo_a);
    INFINICORE_NN_MODULE(infinilm::nn::RowParallelLinear, wo_b);
    std::shared_ptr<DeepseekV4Compressor> compressor_;
    std::shared_ptr<DeepseekV4Indexer> indexer_;
};

} // namespace infinilm::models::deepseek_v4
