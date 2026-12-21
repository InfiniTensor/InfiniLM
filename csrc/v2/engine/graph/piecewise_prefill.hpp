#pragma once
#include "../execution_ticket.hpp"
#include "execution/submit.hpp"
#include <base/flash_attn_varlen_func.h>

namespace infinilm::v2 {
// Only the token-major portions of forward have invariant views. Attention
// must see this iteration's request offsets, KV prefix lengths and page table.
class PiecewisePrefill {
    using Tensor = runtime::Tensor;
    using Graph = execution::graph::Graph;
    struct Boundary {
        std::shared_ptr<Graph> before;
        Tensor q, k, v, out;
        float scale;
        std::vector<int64_t> window;
    };
    std::vector<Boundary> boundaries_;
    inline static thread_local PiecewisePrefill *active_{};

public:
    class Scope {
    public:
        explicit Scope(PiecewisePrefill *plan) {
            if (active_) {
                throw std::logic_error("nested V2 piecewise capture");
            }
            active_ = plan;
        }
        ~Scope() { active_ = nullptr; }
        Scope(const Scope &) = delete;
    };
    static PiecewisePrefill *current() { return active_; }

    void split(runtime::Runtime &rt, Tensor q, Tensor k, Tensor v, Tensor out,
               float scale, const std::vector<int64_t> &window) {
        auto segment = rt.stopGraphRecording();
        const auto report = segment->execution_report();
        if (!report.device_graph_segments || report.host_segments) {
            throw std::runtime_error("V2 prefill segment not device-only: " + report.fallback_reason);
        }
        boundaries_.push_back({std::move(segment), q, k, v, out, scale, window});
        rt.startGraphRecording(true);
    }

    size_t boundaries() const { return boundaries_.size(); }
    void run(runtime::Runtime &rt, const Graph &tail, const RankTicket::Views &live,
             int64_t max_q, int64_t max_k) const {
        if (boundaries_.empty()) {
            throw std::logic_error("piecewise capture did not encounter varlen attention");
        }
        for (const auto &b : boundaries_) {
            b.before->run();
            const std::optional<Tensor> none;
            execution::submit<infini::ops::FlashAttnVarlenFunc>(
                rt, execution::RecordingPolicy::DeviceOnly, infini::ops::Config::Automatic(),
                b.q, b.k, b.v, live[4], live[5], none, std::optional<Tensor>{live[6]},
                max_q, max_k, 0.0, std::optional<double>{b.scale}, true, b.window, 0.0, false, false,
                b.out, none, none);
        }
        tail.run();
    }
};
} // namespace infinilm::v2
