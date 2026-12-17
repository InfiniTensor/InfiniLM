#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/base_linear.hpp"
#include "../../layers/moe/dispatcher/base_dispatcher.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::deepseek_v4 {
class DeepseekV4Expert : public weights::ModelWeights {
public:
    DeepseekV4Expert(runtime::Runtime &runtime, const config::ModelConfig &config, int tp_rank, int tp_size);
    std::vector<std::shared_ptr<weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(w13_);
        return result;
    }
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x) const;
    const nn::BaseLinear &gate_up() const { return *w13_; }
    const nn::BaseLinear &down() const { return *w2_; }

private:
    double limit_;
    std::shared_ptr<nn::BaseLinear> w13_, w2_;
};
class DeepseekV4PackedExperts : public weights::ModelWeights {
public:
    DeepseekV4PackedExperts(runtime::Runtime &runtime, const config::ModelConfig &config,
                            const layers::moe::ExpertPlacement &placement, int tp_rank, int tp_size);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x,
                            const runtime::Tensor &weights, const runtime::Tensor &ids,
                            const runtime::Tensor &expert_map, const DeepseekV4Expert *shared,
                            runtime::Tensor bytes, runtime::Tensor scales) const;

private:
    double limit_;
    runtime::Tensor w13_, w13_scale_, w2_, w2_scale_, route_indices_;
};
class DeepseekV4MoE : public weights::ModelWeights {
public:
    DeepseekV4MoE(runtime::Runtime &runtime, const config::ModelConfig &config, size_t layer,
                  const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x, const runtime::Tensor &ids, bool defer_reduce = false) const;

private:
    size_t experts_, topk_;
    double scale_;
    bool expert_tp_;
    runtime::Tensor gate_, bias_, table_;
    std::shared_ptr<DeepseekV4PackedExperts> packed_;
    std::shared_ptr<DeepseekV4Expert> shared_;
    layers::moe::ExpertPlacement placement_;
    std::shared_ptr<layers::moe::BaseDispatcher> dispatcher_;
    mutable layers::moe::MoeWorkspace workspace_;
};
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_FULL_INT8)
#pragma once

#include "config/model_config.hpp"
#include "deepseek_v4_ops.hpp"
#include "engine/distributed/communication_group.hpp"

namespace infinilm::models::deepseek_v4 {

class Moe final : public ModelWeights {
public:
    Moe(Runtime &runtime, const config::ModelConfig &cfg, size_t layer,
        const engine::distributed::RankInfo &rank);
    void process_weights_after_loading(Runtime &runtime, bool pre_transpose) override;
    Tensor forward(Runtime &runtime, const Tensor &input, const Tensor &ids) const;

private:
    struct GateUpProjection {
        GateUpProjection(Runtime &runtime, size_t experts, size_t hidden, size_t inter);
        void prepare(Runtime &runtime);
        Tensor forward(Runtime &runtime, const Tensor &input,
                       const std::optional<Tensor> &offsets, int64_t max_m) const;

        PackedProjection packed;
        Tensor up_smooth;
        std::optional<std::pair<PackedProjection, PackedProjection>> separate;
    };

    void bind_expert(const PackedProjection &proj, const Tensor &smooth,
                     const std::string &name, size_t expert, size_t offset, size_t width,
                     size_t tp_rank = 0, size_t tp_size = 1);
    Tensor forward_chunk(Runtime &runtime, const Tensor &input, const Tensor &ids) const;
    size_t hidden_, inter_, experts_, local_, first_, topk_;
    size_t max_routes_per_expert_{1};
    bool renormalize_;
    double routing_scale_, swiglu_limit_;
    infinicclComm_t comm_;
    Tensor router_, table_, bias_;
    GateUpProjection routed_gate_up_, shared_gate_up_;
    PackedProjection down_;
    std::shared_ptr<SmoothProjection> shared_down_;
};

} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/quantization/base_quantization.hpp"
#include "../../weights/weights.hpp"
#include <infiniccl/infiniccl.h>

namespace infinilm::global_state {
struct ForwardContext;
}
namespace infinilm::engine::distributed {
struct RankInfo;
}
namespace infinilm::backends {
enum class AttentionBackend;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::deepseek_v4 {

class DeepseekV4ExpertBank final : public infinilm::weights::ModelWeights {
public:
    DeepseekV4ExpertBank(infinilm::runtime::Runtime &runtime,
                         const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
                         const engine::distributed::RankInfo &rank_info,
                         size_t expert_count,
                         size_t intermediate_size,
                         bool grouped_layout);

    infinilm::runtime::Tensor slice(const infinilm::weights::Weight &weight, size_t expert_index) const;
    size_t expert_count() const { return expert_count_; }
    void process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    size_t expert_count_{0};
    size_t local_intermediate_size_{0};
    bool grouped_layout_{false};
    bool fused_w13_{true};

    // Routed experts are loaded directly into the ACLNN grouped-matmul layout.
    infinilm::weights::Weight w13_bank_;
    infinilm::weights::Weight w13_scale_bank_;
    infinilm::weights::Weight grouped_w2_bank_;
    infinilm::weights::Weight grouped_w2_scale_bank_;

    // The single shared expert keeps the regular linear layout.
    infinilm::weights::Weight w1_bank_;
    infinilm::weights::Weight w1_scale_bank_;
    infinilm::weights::Weight w2_bank_;
    infinilm::weights::Weight w2_scale_bank_;
    infinilm::weights::Weight w3_bank_;
    infinilm::weights::Weight w3_scale_bank_;
    friend class DeepseekV4Expert;
    friend class DeepseekV4MoE;
};

class DeepseekV4Expert final : public infinilm::weights::ModelWeights {
public:
    DeepseekV4Expert(infinilm::runtime::Runtime &runtime,
                     const std::shared_ptr<DeepseekV4ExpertBank> &bank,
                     size_t expert_index,
                     const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
                     const engine::distributed::RankInfo &rank_info);

    void process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      bool allreduce = true) const;

private:
    std::shared_ptr<infinilm::quantization::BaseQuantization> quantization_;
    infinicclComm_t communicator_{nullptr};
    infinilm::weights::Weight w1_;
    infinilm::weights::Weight w1_scale_;
    infinilm::weights::Weight w2_;
    infinilm::weights::Weight w2_scale_;
    infinilm::weights::Weight w3_;
    infinilm::weights::Weight w3_scale_;
    double shared_swiglu_limit_{0.0};
    infinilm::weights::Weight fused_gate_up_;
    infinilm::weights::Weight fused_gate_up_scale_;
    infinilm::runtime::Tensor fused_gate_up_nz_;
    infinilm::runtime::Tensor shared_down_nz_;
    infinilm::runtime::Tensor fused_gate_up_nz_scale_;
    infinilm::runtime::Tensor shared_down_nz_scale_;
    bool fused_gate_up_ready_{false};
};

class DeepseekV4MoE final : public infinilm::weights::ModelWeights {
public:
    DeepseekV4MoE(infinilm::runtime::Runtime &runtime,
                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                  size_t layer_idx,
                  const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend,
                  const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &input_ids,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t local_intermediate_size_{0};
    size_t expert_count_{0};
    size_t topk_{0};
    double routed_scaling_factor_{1.0};
    double swiglu_limit_{10.0};
    bool hash_router_{false};
    bool fused_w13_{true};
    infinicclComm_t communicator_{nullptr};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> gate_;
    infinilm::weights::Weight gate_bias_;
    infinilm::weights::Weight tid2eid_;
    std::shared_ptr<DeepseekV4ExpertBank> expert_bank_;
    std::vector<std::shared_ptr<DeepseekV4Expert>> experts_;
    std::shared_ptr<DeepseekV4ExpertBank> shared_expert_bank_;
    std::shared_ptr<DeepseekV4Expert> shared_experts_;
};

} // namespace infinilm::models::deepseek_v4
#endif
