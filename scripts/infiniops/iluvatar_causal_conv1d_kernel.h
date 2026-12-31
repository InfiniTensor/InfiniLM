#ifndef INFINILM_ILUVATAR_CAUSAL_CONV1D_KERNEL_H_
#define INFINILM_ILUVATAR_CAUSAL_CONV1D_KERNEL_H_

#include "native/cuda/iluvatar/caster.cuh"
#include "native/cuda/iluvatar/runtime_.h"
#include "native/cuda/ops/causal_conv1d/kernel.h"

namespace infini::ops {

// The pinned InfiniOps revision ships the CUDA causal-conv implementation but
// does not register it for Iluvatar. The kernel uses the CUDA-compatible
// runtime and caster interfaces, so the same implementation is valid here.
template <>
class Operator<CausalConv1d, Device::Type::kIluvatar>
    : public CudaCausalConv1d<Runtime<Device::Type::kIluvatar>> {
 public:
  using CudaCausalConv1d<Runtime<Device::Type::kIluvatar>>::CudaCausalConv1d;
};

}  // namespace infini::ops

#endif  // INFINILM_ILUVATAR_CAUSAL_CONV1D_KERNEL_H_
