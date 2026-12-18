#pragma once
#include "engine/distributed/communication_group.hpp"
#include "layers/moe/ep/ep_config.hpp"
#include <functional>
#include <map>

namespace infinilm::layers::moe {
class FusedMoE;
}

namespace infinilm::v2 {
// A worker owns one runtime and one model for its thread's entire lifetime.
// The shared model ABI carries only the attention rank. V2 binds the separate
// expert collective here, without changing the legacy model factory.
struct ExpertParallel {
    ::infinilm::engine::distributed::RankInfo rank;
    layers::moe::EPConfig placement;
    size_t replica;
    size_t attention_tp;
    size_t hidden_size;
    runtime::DataType dtype;
    std::vector<size_t> tokens;
    // Borrowed callbacks: only used on the owner thread while the model is
    // alive. Layer order, never container iteration order, defines the protocol.
    std::map<size_t, std::function<void(runtime::Runtime &)>> idle_layers;
    std::shared_ptr<struct SparseDispatch> sparse;
    bool sparse_prefill_only = false;
    bool global_has_prefill = false;
    infinicclComm_t graph_comm = nullptr;
    layers::moe::FusedMoE *capture_runner = nullptr;
    enum class Exchange { Gather,
                          SumLen };
    Exchange exchange = Exchange::Gather;
    bool use_sum_len() const { return exchange == Exchange::SumLen && !use_sparse(); }
    bool use_sparse() const { return sparse && (!sparse_prefill_only || global_has_prefill); }
    bool idle() const { return !tokens.empty() && tokens.at(replica) == 0; }
    void forward_idle(runtime::Runtime &rt) const;

    runtime::Tensor gather(runtime::Runtime &rt, const runtime::Tensor &local) const;
    runtime::Tensor sum_len(runtime::Runtime &rt, const runtime::Tensor &partial, runtime::Tensor &residual) const;
    runtime::Tensor local_rows(const runtime::Tensor &global) const;
};
inline thread_local ExpertParallel *active_experts = nullptr;

class ExpertScope {
    ExpertParallel *previous_ = active_experts;

public:
    explicit ExpertScope(ExpertParallel *context) { active_experts = context; }
    ~ExpertScope() { active_experts = previous_; }
};
} // namespace infinilm::v2
