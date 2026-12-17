#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../layers/moe/ep/ep_config.hpp"
#include "../infinilm_model.hpp"
#include "deepseek_v4_decode_graph.hpp"
#include "deepseek_v4_decoder_layer.hpp"
#include "deepseek_v4_mtp.hpp"

#include <map>

namespace infinilm::models::deepseek_v4 {
class DeepseekV4ForCausalLM : public InfinilmModel {
public:
    DeepseekV4ForCausalLM(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                          const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                          const layers::moe::EPConfig &ep, bool use_mla);
    Output forward(const Input &input, global_state::ForwardContext &context) const override;
    void process_weights_after_loading(runtime::Runtime &runtime, bool pre_transpose) override;
    bool prepare_graphs(global_state::ForwardContext &context) override;
    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override;

private:
    enum class OutputMode { Logits, Greedy, GreedyAllHidden };

    static cache::DeepseekV4CacheBatch &cache_state(global_state::ForwardContext &context);
    std::vector<size_t> validate_static_input(const Input &input, const global_state::ForwardContext &context,
                                              const cache::DeepseekV4CacheBatch &cache) const;
    Output forward_speculative(const Input &input, global_state::ForwardContext &context) const;
    Output forward_impl(const Input &input, global_state::ForwardContext &context, DecodeStaging *staging,
                        OutputMode mode) const;
    Output forward_prepared(const Input &input, runtime::Runtime &runtime,
                            const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4Cache *> &states,
                            const runtime::Tensor &query_positions, bool return_all_hidden_states, DecodeGraphPlan *plan = nullptr) const;
    Output forward_decode_graph(runtime::Runtime &runtime, DecodeGraphPlan &plan,
                                const std::vector<cache::DeepseekV4Cache *> &states) const;
    void capture_decode_graph(const Input &input, global_state::ForwardContext &context,
                              DecodeGraphPlan &plan, const std::vector<size_t> &starts,
                              const std::vector<cache::DeepseekV4Cache *> &states) const;
    engine::distributed::RankInfo rank_;
    runtime::Tensor embed_, head_, norm_, hc_fn_, hc_scale_, hc_base_, window_rope_, compress_rope_;
    std::vector<std::shared_ptr<DeepseekV4DecoderLayer>> layers_;
    std::shared_ptr<DeepseekV4MTP> mtp_;
    mutable std::map<DecodeGraphKey, DecodeGraphPlan> decode_plans_;
    mutable DecodeStaging decode_staging_;
    std::map<size_t, std::vector<size_t>> decode_graph_batches_;
};
std::shared_ptr<config::ModelConfig> create_deepseek_v4_model_config(std::shared_ptr<config::ModelConfig> config);
} // namespace infinilm::models::deepseek_v4
#endif
