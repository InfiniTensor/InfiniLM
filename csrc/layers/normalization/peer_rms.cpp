#include "peer_rms.hpp"
#include "../../execution/submit.hpp"
#include <vector>

namespace infinilm::layers {
#if defined(INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_)
using PeerNormOp = infini::ops::MusaFusedAllreduceResidualRmsNormNoRaw;
#endif

void PeerRms::init(runtime::Runtime &runtime, int64_t group, int rank) {
#if defined(INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_)
    if (PeerNormOp::active_implementation_indices(runtime.device().type()).empty()) {
        return;
    }
    constexpr auto words = infini::ops::peer_rms::kSignalWords;
    signals_ = runtime::Tensor::empty(runtime, {words}, runtime::DataType::kInt32);
    const std::vector<int32_t> zero(words);
    runtime.memcpyH2D(signals_->data(), zero.data(), signals_->nbytes(), false);
    comm_ = infini::ops::peer_rms::Register(group, rank, execution::detail::view(signals_));
#endif
}

bool PeerRms::enabled(runtime::Runtime &runtime, const runtime::Tensor &x) const {
    return comm_ && runtime.isGraphRecording() && x->is_contiguous()
        && (x->shape() == runtime::Shape{1, 16, 8192} || x->shape() == runtime::Shape{1, 4, 8192})
        && x->dtype() == runtime::DataType::kBFloat16;
}

void PeerRms::apply(runtime::Runtime &runtime, const RMSNorm &norm, runtime::Tensor &x, runtime::Tensor &residual) const {
#if defined(INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_)
    if (!enabled(runtime, x) || !residual || residual->shape() != x->shape() || !residual->is_contiguous()) {
        throw std::logic_error("Invalid peer RMS graph inputs");
    }
    auto output = runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    auto updated = runtime::Tensor::empty(runtime, residual->shape(), residual->dtype());
    const runtime::Shape flat{x->size(1), 8192};
    execution::submit<PeerNormOp>(runtime, PeerNormOp::DefaultConfig(runtime.device().type()),
                                  x->view(flat), residual->view(flat), norm.weight(),
                                  static_cast<float>(norm.eps()), *comm_, output->view(flat), updated->view(flat));
    x = std::move(output);
    residual = std::move(updated);
#else
    throw std::logic_error("Missing peer RMS implementation");
#endif
}
} // namespace infinilm::layers
