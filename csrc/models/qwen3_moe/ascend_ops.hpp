#pragma once

#include <infini/ops.h>

// A pruned installation may omit the entire EP path. API presence alone
// does not imply that the currently selected device has a provider.
#if defined(INFINI_OPS_API_NPU_GROUPED_MATMUL) && defined(INFINI_OPS_API_NPU_MOE_GATING_TOP_K) && defined(INFINI_OPS_API_NPU_MOE_INIT_ROUTING_V2) && defined(INFINI_OPS_API_NPU_MOE_FINALIZE_ROUTING) && defined(INFINI_OPS_API_NPU_MOE_DISTRIBUTE_DISPATCH_V2) && defined(INFINI_OPS_API_NPU_MOE_DISTRIBUTE_COMBINE_V2) && defined(INFINI_OPS_API_NPU_MOE_TOKEN_PERMUTE) && defined(INFINI_OPS_API_NPU_MOE_TOKEN_UNPERMUTE)
#define INFINILM_QWEN3_MOE_EP_OPS 1
#endif

#if defined(INFINI_OPS_API_MOE_GROUPED_MATMUL) && defined(INFINI_OPS_API_DYNAMIC_QUANT_I8) && defined(INFINI_OPS_API_I8_GEMM) && defined(INFINI_OPS_API_PER_CHANNEL_QUANT_I8)
#define INFINILM_QWEN3_MOE_W8A8 1
#endif

namespace infinilm::models::qwen3_moe {

// Placement and execution must agree before the checkpoint is sharded.
inline bool has_grouped_ep(infini::ops::Device::Type device) {
#ifdef INFINILM_QWEN3_MOE_EP_OPS
    using namespace infini::ops;
    return !NpuGroupedMatmul::active_implementation_indices(device).empty()
        && !NpuMoeGatingTopK::active_implementation_indices(device).empty()
        && !NpuMoeInitRoutingV2::active_implementation_indices(device).empty()
        && !NpuMoeFinalizeRouting::active_implementation_indices(device).empty()
        && !NpuMoeDistributeDispatchV2::active_implementation_indices(device).empty()
        && !NpuMoeDistributeCombineV2::active_implementation_indices(device).empty()
        && !NpuMoeTokenPermute::active_implementation_indices(device).empty()
        && !NpuMoeTokenUnpermute::active_implementation_indices(device).empty();
#else
    return false;
#endif
}

} // namespace infinilm::models::qwen3_moe
