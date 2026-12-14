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
