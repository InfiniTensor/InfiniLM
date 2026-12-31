#ifndef INFINI_OPS_ILUVATAR_MAMBA_SELECTIVE_SCAN_KERNEL_H_
#define INFINI_OPS_ILUVATAR_MAMBA_SELECTIVE_SCAN_KERNEL_H_

// The generic CUDA Mamba scan kernel is valid for CoreX. This provider
// specialization supplies the Iluvatar registry entry that is absent from
// older pinned InfiniOps revisions.
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/ops/mamba_selective_scan/kernel.h"

namespace infini::ops {

struct MambaScanIluvatarBackend : Runtime<Device::Type::kIluvatar> {
    static void CheckLaunch() {
        if (cudaGetLastError() != cudaSuccess) {
            throw std::runtime_error("MambaSelectiveScan Iluvatar launch failed");
        }
    }
};

template <>
class Operator<MambaSelectiveScan, Device::Type::kIluvatar>
    : public CudaMambaSelectiveScan<MambaScanIluvatarBackend> {
public:
    using CudaMambaSelectiveScan<MambaScanIluvatarBackend>::CudaMambaSelectiveScan;
};

} // namespace infini::ops

#endif // INFINI_OPS_ILUVATAR_MAMBA_SELECTIVE_SCAN_KERNEL_H_
