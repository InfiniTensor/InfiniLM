#pragma once
#include "rmsnorm.hpp"

namespace infinilm::layers {
class PeerRms {
public:
    void init(runtime::Runtime &runtime, int64_t group, int rank);
    bool enabled(runtime::Runtime &runtime, const runtime::Tensor &x) const;
    void apply(runtime::Runtime &runtime, const RMSNorm &norm,
               runtime::Tensor &x, runtime::Tensor &residual,
               runtime::Tensor *retain_input = nullptr) const;

private:
    runtime::Tensor signals_;
    std::shared_ptr<const int64_t> comm_;
    std::shared_ptr<const int64_t> deferred_comm_;
};
} // namespace infinilm::layers
