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
