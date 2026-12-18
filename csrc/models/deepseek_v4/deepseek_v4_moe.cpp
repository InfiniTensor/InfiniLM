#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_moe.hpp"
#include "../../layers/moe/dispatcher/dispatcher_factory.hpp"
#include "deepseek_v4_ops.hpp"

#include <numeric>

namespace infinilm::models::deepseek_v4 {
DeepseekV4Expert::DeepseekV4Expert(Runtime &runtime, const config::ModelConfig &config, int tp_rank, int tp_size)
    : limit_(config.get<double>("swiglu_limit")) {
    const auto hidden = config.get<size_t>("hidden_size"), mid = config.get<size_t>("moe_intermediate_size");
    const auto quant = config.get_quantization_method();
    w13_ = std::make_shared<nn::BaseLinear>(runtime, hidden, 2 * mid, quant, false, DataType::kBFloat16, 0, tp_rank, tp_size);
    const auto local_mid = mid / tp_size;
    for (auto &param : w13_->split_params({{"w1", 0, local_mid}, {"w3", local_mid, local_mid}}, tp_rank, tp_size, -1)) {
        bind_weight(param.full_name, std::move(param.param));
    }
    w2_ = bind_child("w2", std::make_shared<nn::BaseLinear>(runtime, mid, hidden, quant, false, DataType::kBFloat16, 1, tp_rank, tp_size));
}

Tensor DeepseekV4Expert::forward(Runtime &runtime, const Tensor &x) const {
    const auto type = runtime.device().type();
    auto input = x;
    auto gate_up = w13_->forward(runtime, input);
    auto shape = gate_up->shape();
    shape.back() /= 2;
    auto intermediate = Tensor::empty(runtime, shape, DataType::kBFloat16);
    execution::submit<infini::ops::SiluAndMulClamp>(runtime, infini::ops::SiluAndMulClamp::DefaultConfig(type),
                                                    gate_up, static_cast<float>(limit_), intermediate);
    return w2_->forward(runtime, intermediate);
}

DeepseekV4PackedExperts::DeepseekV4PackedExperts(Runtime &runtime, const config::ModelConfig &config,
                                                 const layers::moe::ExpertPlacement &placement, int tp_rank, int tp_size)
    : limit_(config.get<double>("swiglu_limit")) {
    const auto experts = placement.local_num_experts, hidden = config.get<size_t>("hidden_size"),
               full_mid = config.get<size_t>("moe_intermediate_size"), mid = full_mid / tp_size;
    if (full_mid % tp_size || hidden % 128 || !mid || mid % 128) {
        throw std::invalid_argument("Packed FP8 expert TP requires block-aligned local dimensions");
    }
    w13_ = weights::Weight(runtime, {experts, 2 * mid, hidden}, DataType::kUInt8);
    w13_scale_ = weights::Weight(runtime, {experts, 2 * mid / 128, hidden / 128}, DataType::kFloat32);
    w2_ = weights::Weight(runtime, {experts, hidden, mid}, DataType::kUInt8);
    w2_scale_ = weights::Weight(runtime, {experts, hidden / 128, mid / 128}, DataType::kFloat32);
    if (experts == 256 && hidden == 4096 && mid == 256 && config.get<size_t>("num_experts_per_tok") == 6) {
        std::vector<int32_t> indices(80 * 6 + 1);
        std::iota(indices.begin(), indices.end(), 0);
        route_indices_ = Tensor::empty(runtime, {indices.size()}, DataType::kInt32);
        route_indices_->copy_from(runtime, Tensor::from_blob(indices.data(), {indices.size()}, DataType::kInt32,
                                                             {runtime::Device::Type::kCpu, 0}));
    }
    for (size_t e = 0; e < experts; ++e) {
        const auto prefix = std::to_string(placement.local_expert_start + e) + ".";
        for (size_t half = 0; half < 2; ++half) {
            const auto name = prefix + (half ? "w3" : "w1");
            bind_weight(name + ".weight", weights::Weight(w13_->narrow({{0, e, 1}, {1, half * mid, mid}})->squeeze(0), 0, tp_rank, tp_size));
            bind_weight(name + ".scale", weights::Weight(w13_scale_->narrow({{0, e, 1}, {1, half * mid / 128, mid / 128}})->squeeze(0), 0, tp_rank, tp_size));
        }
        bind_weight(prefix + "w2.weight", weights::Weight(w2_->narrow({{0, e, 1}})->squeeze(0), 1, tp_rank, tp_size));
        bind_weight(prefix + "w2.scale", weights::Weight(w2_scale_->narrow({{0, e, 1}})->squeeze(0), 1, tp_rank, tp_size));
    }
}

Tensor DeepseekV4PackedExperts::forward(Runtime &runtime, const Tensor &x, const Tensor &weights, const Tensor &ids,
                                        const Tensor &expert_map, const DeepseekV4Expert *shared,
                                        Tensor bytes, Tensor scales) const {
    const auto type = runtime.device().type();
    const size_t block = 128, tokens = x->size(0), hidden = x->size(1), mid = w2_->size(2), routes = ids->numel();
    if (!bytes) {
        bytes = Tensor::empty(runtime, x->shape(), DataType::kUInt8);
        scales = Tensor::empty(runtime, {tokens, hidden / 128}, DataType::kFloat32);
        execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(type), x, int64_t{128}, bytes, scales);
    }
    const bool direct = route_indices_ && tokens <= 80 && !expert_map;
    // On S5000 the shared SQMMA path also wins for four decode rows
    // and their eight-row single-draft verification batch.
    if (direct && tokens >= 4 && shared) {
        using Op = infini::ops::Fp8MoeSharedInfinilm;
        const auto &up = shared->gate_up(), &down = shared->down();
        auto projections = Tensor::empty(runtime, {routes + tokens, hidden}, DataType::kBFloat16);
        execution::submit<Op>(runtime, Op::DefaultConfig(type), bytes, scales, ids, weights,
                              w13_, w13_scale_, w2_, w2_scale_,
                              up.weight(), up.get_parameter_ref("scale").tensor(),
                              down.weight(), down.get_parameter_ref("scale").tensor(),
                              static_cast<float>(limit_), projections);
        auto out = Tensor::empty(runtime, x->shape(), DataType::kBFloat16);
        execution::submit<infini::ops::MoeUnpermuteFp8>(runtime, infini::ops::MoeUnpermuteFp8::DefaultConfig(type),
                                                        projections->narrow({{0, 0, routes}}), route_indices_->narrow({{0, 0, routes}})->view(ids->shape()),
                                                        std::optional<Tensor>{projections->narrow({{0, routes, tokens}})}, out);
        return out;
    }
    auto residual = shared ? shared->forward(runtime, x) : Tensor{};
    if (direct) {
        auto projection = infini::ops::Fp8MoeGemv::DefaultConfig(type);
        if (tokens >= 10) {
            projection.set_implementation_index(1);
        }
        auto gate_up = Tensor::empty(runtime, {routes, 2 * mid}, DataType::kBFloat16);
        execution::submit<infini::ops::Fp8MoeGemv>(runtime, projection,
                                                   bytes, w13_, scales, w13_scale_, ids, gate_up);
        auto intermediate = Tensor::empty(runtime, {routes, mid}, DataType::kUInt8);
        auto intermediate_scales = Tensor::empty(runtime, {routes, mid / 128}, DataType::kFloat32);
        auto order = route_indices_->narrow({{0, 0, routes}});
        execution::submit<infini::ops::MoeSiluAndMulQuant>(runtime, infini::ops::MoeSiluAndMulQuant::DefaultConfig(type),
                                                           gate_up, weights->view({routes, 1}), order,
                                                           route_indices_->narrow({{0, routes, 1}}), static_cast<int64_t>(routes),
                                                           static_cast<float>(limit_), intermediate, intermediate_scales);
        auto down = Tensor::empty(runtime, {routes, hidden}, DataType::kBFloat16);
        execution::submit<infini::ops::Fp8MoeGemv>(runtime, projection,
                                                   intermediate, w2_, intermediate_scales, w2_scale_, ids, down);
        auto out = Tensor::empty(runtime, x->shape(), residual ? DataType::kBFloat16 : DataType::kFloat32);
        execution::submit<infini::ops::MoeUnpermuteFp8>(runtime, infini::ops::MoeUnpermuteFp8::DefaultConfig(type),
                                                        down, order->view(ids->shape()),
                                                        residual ? std::optional<Tensor>{residual} : std::nullopt, out);
        return out;
    }
    const auto rows = (std::min(routes + w2_->size(0) * (block - 1), routes * block) + block - 1) / block * block;
    auto sorted = Tensor::empty(runtime, {rows}, DataType::kInt32);
    auto experts = Tensor::empty(runtime, {rows / block}, DataType::kInt32);
    auto total = Tensor::empty(runtime, {1}, DataType::kInt32);
    execution::submit<infini::ops::MoeAlignBlockSize>(runtime, infini::ops::MoeAlignBlockSize::DefaultConfig(type),
                                                      ids, expert_map ? std::optional<Tensor>{expert_map} : std::nullopt,
                                                      static_cast<int64_t>(w2_->size(0)), int64_t{128}, sorted, experts, total);
    auto packed = Tensor::empty(runtime, {rows, hidden}, DataType::kUInt8);
    auto packed_scales = Tensor::empty(runtime, {rows, hidden / 128}, DataType::kFloat32);
    auto packed_weights = Tensor::empty(runtime, {rows, 1}, DataType::kFloat32);
    auto expert_rows = Tensor::empty(runtime, {rows}, DataType::kInt32);
    auto inverse = Tensor::empty(runtime, ids->shape(), DataType::kInt32);
    fill(runtime, inverse, -1);
    execution::submit<infini::ops::MoePermuteFp8>(runtime, infini::ops::MoePermuteFp8::DefaultConfig(type),
                                                  bytes, scales, ids, weights, sorted, experts, total, int64_t{128},
                                                  packed, packed_scales, packed_weights, expert_rows, inverse);
    auto gate_up = Tensor::empty(runtime, {rows, 2 * mid}, DataType::kBFloat16);
    execution::submit<infini::ops::Fp8GroupedGemm>(runtime, infini::ops::Fp8GroupedGemm::DefaultConfig(type),
                                                   packed, w13_, packed_scales, w13_scale_, expert_rows, gate_up);
    auto down_bytes = Tensor::empty(runtime, {rows, mid}, DataType::kUInt8);
    auto down_scales = Tensor::empty(runtime, {rows, mid / 128}, DataType::kFloat32);
    execution::submit<infini::ops::MoeSiluAndMulQuant>(runtime, infini::ops::MoeSiluAndMulQuant::DefaultConfig(type),
                                                       gate_up, packed_weights, sorted, total, static_cast<int64_t>(routes),
                                                       static_cast<float>(limit_), down_bytes, down_scales);
    auto down = Tensor::empty(runtime, {rows, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::Fp8GroupedGemm>(runtime, infini::ops::Fp8GroupedGemm::DefaultConfig(type),
                                                   down_bytes, w2_, down_scales, w2_scale_, expert_rows, down);
    auto out = Tensor::empty(runtime, x->shape(), residual ? DataType::kBFloat16 : DataType::kFloat32);
    execution::submit<infini::ops::MoeUnpermuteFp8>(runtime, infini::ops::MoeUnpermuteFp8::DefaultConfig(type), down, inverse,
                                                    residual ? std::optional<Tensor>{residual} : std::nullopt, out);
    return out;
}

DeepseekV4MoE::DeepseekV4MoE(Runtime &runtime, const config::ModelConfig &config, size_t layer,
                             const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep)
    : experts_(config.get<size_t>("n_routed_experts")), topk_(config.get<size_t>("num_experts_per_tok")),
      scale_(config.get<double>("routed_scaling_factor")), expert_tp_(ep.backend == layers::moe::EPBackend::Disabled && rank.tp_size > 1),
      placement_(layers::moe::make_expert_placement(ep, experts_)) {
    const int tp_rank = ep.backend == layers::moe::EPBackend::Disabled ? rank.tp_rank : 0;
    const int tp_size = ep.backend == layers::moe::EPBackend::Disabled ? rank.tp_size : 1;
    gate_ = bind_weight("gate.weight", weights::Weight(runtime, {experts_, config.get<size_t>("hidden_size")}, DataType::kBFloat16));
    if (layer < config.get<size_t>("num_hash_layers")) {
        table_ = bind_weight("gate.tid2eid", weights::Weight(runtime, {config.get<size_t>("vocab_size"), topk_}, DataType::kInt64));
    } else {
        bias_ = bind_weight("gate.bias", weights::Weight(runtime, {experts_}, DataType::kFloat32));
    }
    packed_ = bind_child("experts", std::make_shared<DeepseekV4PackedExperts>(runtime, config, placement_, tp_rank, tp_size));
    shared_ = bind_child("shared_experts", std::make_shared<DeepseekV4Expert>(runtime, config, tp_rank, tp_size));
    dispatcher_ = layers::moe::make_dispatcher(ep, experts_, rank);
    dispatcher_->initialize(runtime, workspace_);
}

Tensor DeepseekV4MoE::forward(Runtime &runtime, const Tensor &x, const Tensor &ids, bool defer_reduce) const {
    const auto type = runtime.device().type();
    const auto tokens = x->size(0);
    auto logits = project(runtime, x, gate_);
    auto weights = Tensor::empty(runtime, {tokens, topk_}, DataType::kFloat32);
    auto selected = Tensor::empty(runtime, {tokens, topk_}, DataType::kInt32);
    Tensor bytes, scales;
#if defined(INFINI_OPS_BASE_ROUTE_QUANT_INFINILM_H_)
    if (expert_tp_ && bias_ && !table_
        && tokens >= 4 && tokens <= 80 && topk_ == 6 && experts_ == 256
        && x->size(1) == 4096 && x->dtype() == DataType::kBFloat16 && x->is_contiguous()) {
        // Gate selection and input conversion are independent once logits are ready.
        using Op = infini::ops::RouteQuantInfinilm;
        bytes = Tensor::empty(runtime, x->shape(), DataType::kUInt8);
        scales = Tensor::empty(runtime, {tokens, x->size(1) / 128}, DataType::kFloat32);
        execution::submit<Op>(runtime, Op::DefaultConfig(type), logits, bias_, x, static_cast<float>(scale_),
                              weights, selected, bytes, scales);
    } else
#endif
    {
        execution::submit<infini::ops::TopkSoftplusSqrtFp8>(runtime, infini::ops::TopkSoftplusSqrtFp8::DefaultConfig(type),
                                                            logits, bias_ ? std::optional<Tensor>{bias_} : std::nullopt,
                                                            table_ ? std::optional<Tensor>{ids} : std::nullopt, table_ ? std::optional<Tensor>{table_} : std::nullopt,
                                                            scale_, weights, selected);
    }
    Tensor out;
    const auto dispatched = dispatcher_->dispatch(runtime, x, layers::moe::TopKOutput{weights, selected, logits}, workspace_);
    Tensor shared;
    if (!expert_tp_) {
        shared = cast(runtime, shared_->forward(runtime, x), DataType::kFloat32);
    }
    out = packed_->forward(runtime, x, weights, selected, dispatched.expert_map, expert_tp_ ? shared_.get() : nullptr,
                           bytes, scales);
    if (defer_reduce && expert_tp_) {
        return out;
    }
    layers::moe::CombineInput combined;
    combined.hidden_states = out;
    out = dispatcher_->combine(runtime, combined, workspace_);
    if (!expert_tp_) {
        execution::submit<infini::ops::Add>(runtime, infini::ops::Add::DefaultConfig(type), out, shared, out);
    }
    return cast(runtime, out, DataType::kBFloat16);
}
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_FULL_INT8)
#include "deepseek_v4_moe.hpp"
#include <cstdlib>

#include "layers/linear/dense.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/moe_permute.h>
#include <base/moe_permute_quant.h>
#include <base/moe_unpermute.h>
#include <base/moe_unpermute_add.h>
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
    const auto down_smooth = down_.smooth->to(runtime, cpu);
    runtime.syncStream();
    down_.unit = unit_smoothing(down_smooth);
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
        packed.unit = unit_smoothing(gate);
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
    Tensor routed, shared;
    auto row_map = empty(runtime, {rows, topk_}, DataType::kInt32);
    const auto routed_branch = [&] {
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
        auto gathered_weights = empty(runtime, {pairs});
        auto offsets = empty(runtime, {local_ + 1}, DataType::kInt32);
        const auto max_m = static_cast<int64_t>(rows * max_routes_per_expert_);
        const auto &projection = routed_gate_up_.packed;
        Tensor both;
        if (!routed_gate_up_.separate && projection.unit && hidden_ == 4096 && local_ == 32 && first_ <= 224 && topk_ <= 32 && pairs <= 2048 && !infini::ops::MoePermuteQuant::active_implementation_indices(runtime.device().type()).empty()) {
            auto packed = empty(runtime, {pairs, hidden_}, DataType::kInt8);
            auto scales = empty(runtime, {pairs}, kScale);
            run<infini::ops::MoePermuteQuant>(
                runtime, input, experts, weights, static_cast<int64_t>(first_),
                packed, scales, offsets, row_map, gathered_weights);
            both = empty(runtime, {pairs, projection.data->size(1)});
            run<infini::ops::GroupedInt8ScaledMm>(
                runtime, packed, projection.data, scales, projection.scale,
                std::optional<Tensor>{offsets}, std::optional<int64_t>{max_m}, both);
        } else {
            auto gathered = empty(runtime, {pairs, hidden_});
            run<infini::ops::MoePermute>(
                runtime, input, experts, none, static_cast<int64_t>(first_),
                std::optional<Tensor>{weights}, gathered, offsets, row_map, none,
                std::optional<Tensor>{gathered_weights});
            both = routed_gate_up_.forward(runtime, gathered, std::optional<Tensor>{offsets}, max_m);
        }
        routed = down_.forward(runtime, both, offsets, max_m, swiglu_limit_, gathered_weights);
    };
    const auto shared_branch = [&] {
        const auto shared_both = shared_gate_up_.forward(
            runtime, input, std::nullopt, static_cast<int64_t>(rows));
        shared = shared_down_->forward(runtime, shared_both, swiglu_limit_);
    };
    if (runtime.isGraphRecording() && std::getenv("INFINILM_V4_PARALLEL_EXPERTS")) {
        runtime.recordGraphParallelBranches(shared_branch, routed_branch);
    } else {
        routed_branch();
        shared_branch();
    }
    auto out = empty(runtime, {rows, hidden_});
    if (hidden_ <= 4096 && hidden_ % 128 == 0 && topk_ <= 32 && !infini::ops::MoeUnpermuteAdd::active_implementation_indices(runtime.device().type()).empty()) {
        run<infini::ops::MoeUnpermuteAdd>(runtime, routed, row_map, shared, out);
    } else {
        const std::optional<Tensor> none;
        auto reduced = empty(runtime, {rows, hidden_});
        run<infini::ops::MoeUnpermute>(runtime, routed, none, row_map, none, reduced);
        run<infini::ops::Add>(runtime, reduced, shared, out);
    }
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
#endif
