#if defined(INFINILM_V4_BLOCK_FP8)
#ifndef INFINI_OPS_CAPTURE_HANDLE_H_
#define INFINI_OPS_CAPTURE_HANDLE_H_

#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "handle.h"
#include "tensor.h"

namespace infini::ops {

// Resolve a recorded tensor to stable, contiguous host storage with the same
// dtype, shape and logical contents. An empty owner means no binding exists.
using HostInputLookup = std::function<std::shared_ptr<const void>(const Tensor &)>;

// Optional interface for providers that can qualify an otherwise unsafe
// prepared instance by binding additional inputs before capture.
class CapturePreparation {
public:
    virtual ~CapturePreparation() = default;
    virtual bool PrepareCapture(const HostInputLookup &lookup) = 0;
};

class CaptureHandle final : public Handle {
public:
    using Updates = std::vector<std::function<void()>>;

    explicit CaptureHandle(const std::shared_ptr<Updates> &updates)
        : updates_(updates) {}

    std::unique_ptr<Handle> Clone() const override {
        return std::make_unique<CaptureHandle>(*this);
    }

    // Called during capture. The segment runs these callbacks on its owning
    // device immediately before launch and keeps the recorded operators alive.
    void BeforeReplay(std::function<void()> update) const {
        auto updates = updates_.lock();
        if (!updates) {
            throw std::logic_error("expired graph capture");
        }
        updates->push_back(std::move(update));
    }

private:
    std::weak_ptr<Updates> updates_;
};

} // namespace infini::ops

#endif // INFINI_OPS_CAPTURE_HANDLE_H_
#endif
