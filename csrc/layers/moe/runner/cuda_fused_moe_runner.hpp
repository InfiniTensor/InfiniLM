#pragma once

#include "../common/moe_types.hpp"

namespace infinilm::layers::moe {

struct CudaFusedMoeRunnerInput {
    infinilm::runtime::Tensor hidden_states;
    TopKOutput topk_output;
    MoeRoutingMetadata routing_metadata;
};

struct CudaFusedMoeRunnerOutput {
    infinilm::runtime::Tensor hidden_states;
};

class CudaFusedMoeRunner final {
public:
    CudaFusedMoeRunner(size_t num_local_experts,
                       size_t hidden_size,
                       size_t intermediate_size_per_partition,
                       size_t align_block_size,
                       bool correct_gate_up = false);

    CombineInput run(infinilm::runtime::Runtime &runtime,
                     const DispatchOutput &dispatch_output,
                     const MoeWeights &weights,
                     MoeWorkspace &workspace) const;

private:
    CombineInput run_w8a8(infinilm::runtime::Runtime &runtime, const DispatchOutput &input, const MoeWeights &weights) const;

    CudaFusedMoeRunnerInput prepare_runner_input(infinilm::runtime::Runtime &runtime,
                                                 const DispatchOutput &dispatch_output,
                                                 MoeWorkspace &workspace) const;

    CudaFusedMoeRunnerOutput run_fused_core(infinilm::runtime::Runtime &runtime,
                                            const CudaFusedMoeRunnerInput &runner_input,
                                            const MoeWeights &weights,
                                            MoeWorkspace &workspace) const;

    size_t num_local_experts_ = 0;
    size_t hidden_size_ = 0;
    size_t intermediate_size_per_partition_ = 0;
    size_t align_block_size_ = 16;
    bool correct_gate_up_ = false;
};

} // namespace infinilm::layers::moe
