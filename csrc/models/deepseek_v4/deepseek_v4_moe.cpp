#include "deepseek_v4_moe.hpp"

#include "layers/linear/dense.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/moe_permute.h>
#include <base/moe_unpermute.h>
#include <base/topk_softplus_sqrt.h>
#include <cstring>

namespace infinilm::models::deepseek_v4 {

Moe::Moe(Runtime &runtime, const config::ModelConfig &cfg, size_t layer,
         const engine::distributed::RankInfo &rank)
    : hidden_(cfg.get<size_t>("hidden_size")), inter_(cfg.get<size_t>("moe_intermediate_size")),
      experts_(cfg.get<size_t>("n_routed_experts")), local_(experts_ / rank.tp_size),
      first_(rank.tp_rank * local_), topk_(cfg.get<size_t>("num_experts_per_tok")),
      renormalize_(cfg.get<bool>("norm_topk_prob")),
      routing_scale_(cfg.get<double>("routed_scaling_factor")), swiglu_limit_(cfg.get<double>("swiglu_limit")),
      comm_(rank.comm),
      router_(bind_weight("gate.weight", Weight(runtime, {experts_, hidden_}, kActivation))),
      routed_gate_up_(runtime, local_, hidden_, inter_),
      shared_gate_up_(runtime, 1, hidden_,
                      inter_ * cfg.get<size_t>("n_shared_experts") / rank.tp_size),
      down_(runtime, local_, inter_, hidden_) {
    if (layer < cfg.get<size_t>("num_hash_layers")) {
        max_routes_per_expert_ = topk_;
        table_ = bind_weight("gate.tid2eid", Weight(runtime, {cfg.get<size_t>("vocab_size"), topk_}, DataType::kInt64));
    } else {
        bias_ = bind_weight("gate.bias", Weight(runtime, {experts_}, kScale));
    }
    for (size_t e = 0; e < local_; ++e) {
        const auto prefix = "experts." + std::to_string(first_ + e);
        bind_expert(routed_gate_up_.packed, routed_gate_up_.packed.smooth,
                    prefix + ".w1", e, 0, inter_);
        bind_expert(routed_gate_up_.packed, routed_gate_up_.up_smooth,
                    prefix + ".w3", e, inter_, inter_);
        bind_expert(down_, down_.smooth, prefix + ".w2", e, 0, hidden_);
    }
    const size_t shared = inter_ * cfg.get<size_t>("n_shared_experts");
    if (shared % rank.tp_size != 0) {
        throw std::invalid_argument("Shared expert width must be divisible by TP size");
    }
    const size_t local_shared = shared / rank.tp_size;
    bind_expert(shared_gate_up_.packed, shared_gate_up_.packed.smooth,
                "shared_experts.w1", 0, 0, local_shared, rank.tp_rank, rank.tp_size);
    bind_expert(shared_gate_up_.packed, shared_gate_up_.up_smooth,
                "shared_experts.w3", 0, local_shared, local_shared, rank.tp_rank, rank.tp_size);
    shared_down_ = bind_child("shared_experts.w2",
                              std::make_shared<SmoothProjection>(runtime, shared, hidden_, 1, rank.tp_rank, rank.tp_size));
}

void Moe::bind_expert(const PackedProjection &proj, const Tensor &smooth,
                      const std::string &name, size_t e, size_t offset, size_t width,
                      size_t tp_rank, size_t tp_size) {
    const auto row = [&](const Tensor &t) {
        auto slice = t->narrow({{0, e, 1}});
        Shape dims(t->shape().begin() + 1, t->shape().end());
        return slice->view(dims);
    };
    bind_weight(name + ".qweight", Weight(row(proj.data)->narrow({{0, offset, width}}), 0, tp_rank, tp_size));
    bind_weight(name + ".per_channel_scale", Weight(row(proj.scale)->narrow({{0, offset, width}}), 0, tp_rank, tp_size));
    bind_weight(name + ".smooth", Weight(row(smooth)));
}

void Moe::process_weights_after_loading(Runtime &runtime, bool) {
    // SmoothQuant can share the input quantization when the checkpoint scales match.
    const auto cpu = runtime::Device{runtime::Device::Type::kCpu};
    if (table_) {
        const auto host_table = table_->to(runtime, cpu);
        runtime.syncStream();
        const auto *experts = reinterpret_cast<const int64_t *>(host_table->data());
        max_routes_per_expert_ = 1;
        for (size_t row = 0; row < table_->size(0) && max_routes_per_expert_ == 1; ++row) {
            const auto *begin = experts + row * topk_;
            for (size_t i = 0; i < topk_; ++i) {
                if (std::find(begin, begin + i, begin[i]) != begin + i) {
                    max_routes_per_expert_ = topk_;
                    break;
                }
            }
        }
    }
    routed_gate_up_.prepare(runtime);
    shared_gate_up_.prepare(runtime);
}

Moe::GateUpProjection::GateUpProjection(Runtime &runtime, size_t experts,
                                        size_t hidden, size_t inter)
    : packed(runtime, experts, hidden, 2 * inter),
      up_smooth(empty(runtime, {experts, hidden})) {}

void Moe::GateUpProjection::prepare(Runtime &runtime) {
    const auto cpu = runtime::Device{runtime::Device::Type::kCpu};
    const auto gate = packed.smooth->to(runtime, cpu);
    const auto up = up_smooth->to(runtime, cpu);
    runtime.syncStream();
    if (std::memcmp(gate->data(), up->data(), gate->nbytes()) == 0) {
        separate.reset();
        return;
    }

    const auto experts = packed.data->size(0);
    const auto inter = packed.data->size(1) / 2;
    const auto hidden = packed.data->size(2);
    PackedProjection gate_projection(runtime, experts, hidden, inter);
    PackedProjection up_projection(runtime, experts, hidden, inter);
    gate_projection.smooth = packed.smooth;
    up_projection.smooth = up_smooth;
    gate_projection.data->copy_from(runtime, packed.data->narrow({{1, 0, inter}}));
    gate_projection.scale->copy_from(runtime, packed.scale->narrow({{1, 0, inter}}));
    up_projection.data->copy_from(runtime, packed.data->narrow({{1, inter, inter}}));
    up_projection.scale->copy_from(runtime, packed.scale->narrow({{1, inter, inter}}));
    separate.emplace(std::move(gate_projection), std::move(up_projection));
}

Tensor Moe::GateUpProjection::forward(
    Runtime &runtime, const Tensor &input, const std::optional<Tensor> &offsets,
    int64_t max_m) const {
    if (separate) {
        const auto gate = separate->first.forward(runtime, input, offsets, max_m);
        const auto up = separate->second.forward(runtime, input, offsets, max_m);
        return pack_gate_up(runtime, gate, up);
    }
    return packed.forward(runtime, input, offsets, max_m);
}

Tensor Moe::forward_chunk(Runtime &runtime, const Tensor &input, const Tensor &ids) const {
    const auto rows = input->size(0), pairs = rows * topk_;
    auto weights = empty(runtime, {rows, topk_}, kScale);
    auto experts = empty(runtime, {rows, topk_}, DataType::kInt32);
    const std::optional<Tensor> none;
    if (table_) {
        run<infini::ops::TopkSoftplusSqrt>(
            runtime, input, renormalize_, routing_scale_, none,
            std::optional<Tensor>{ids}, std::optional<Tensor>{table_}, none,
            std::optional<Tensor>{router_}, weights, experts, none);
    } else {
        const auto logits = layers::linear::dense_projection(runtime, input, router_, std::nullopt);
        run<infini::ops::TopkSoftplusSqrt>(
            runtime, logits, renormalize_, routing_scale_, std::optional<Tensor>{bias_},
            none, none, none, none, weights, experts, none);
    }
    auto gathered = empty(runtime, {pairs, hidden_});
    auto gathered_weights = empty(runtime, {pairs});
    auto offsets = empty(runtime, {local_ + 1}, DataType::kInt32);
    auto row_map = empty(runtime, {rows, topk_}, DataType::kInt32);
    run<infini::ops::MoePermute>(
        runtime, input, experts, none, static_cast<int64_t>(first_),
        std::optional<Tensor>{weights}, gathered, offsets, row_map, none,
        std::optional<Tensor>{gathered_weights});

    const auto max_m = static_cast<int64_t>(rows * max_routes_per_expert_);
    const auto both = routed_gate_up_.forward(runtime, gathered, std::optional<Tensor>{offsets}, max_m);
    auto routed = down_.forward(runtime, both, offsets, max_m, swiglu_limit_, gathered_weights);
    auto reduced = empty(runtime, {rows, hidden_});
    run<infini::ops::MoeUnpermute>(runtime, routed, none, row_map, none, reduced);

    const auto shared_both = shared_gate_up_.forward(
        runtime, input, std::nullopt, static_cast<int64_t>(rows));
    auto shared = shared_down_->forward(runtime, shared_both, swiglu_limit_);
    auto out = empty(runtime, {rows, hidden_});
    run<infini::ops::Add>(runtime, reduced, shared, out);
    if (comm_) {
        engine::distributed::allreduce_(runtime, out, out, infinicclSum, comm_);
    }
    return out;
}

Tensor Moe::forward(Runtime &runtime, const Tensor &input, const Tensor &ids) const {
    constexpr size_t kMaxChunk = 4096;
    if (input->size(0) <= kMaxChunk) {
        return forward_chunk(runtime, input, ids);
    }
    auto output = empty(runtime, input->shape());
    for (size_t begin = 0; begin < input->size(0); begin += kMaxChunk) {
        const size_t rows = std::min(kMaxChunk, input->size(0) - begin);
        const auto chunk = forward_chunk(runtime, input->narrow({{0, begin, rows}}),
                                         ids->narrow({{0, begin, rows}}));
        output->narrow({{0, begin, rows}})->copy_from(runtime, chunk);
    }
    return output;
}

} // namespace infinilm::models::deepseek_v4
