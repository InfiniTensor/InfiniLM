#include "gemma4_moe.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "gemma4_ops.hpp"
#include <base/embedding.h>
#include <base/fill.h>
#include <base/gemm.h>
#include <base/topk_softmax.h>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace infinilm::models::gemma4 {

Gemma4TextRouter::Gemma4TextRouter(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const Gemma4TextSpec &spec)
    : hidden_size_(spec.hidden_size),
      num_experts_(spec.num_experts),
      top_k_experts_(spec.top_k_experts),
      rms_norm_eps_(spec.rms_norm_eps),
      scalar_root_size_(1.0 / std::sqrt(static_cast<double>(spec.hidden_size))) {
    runtime.assertOwnerThread();
    const auto dtype = model_config->get_dtype();
    try {
        proj_ = this->bind_child(
            "proj",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size_, num_experts_, false /* bias */, dtype));
        scale_ = infinilm::weights::Weight(runtime, {hidden_size_}, dtype);
        this->bind_weight("scale", scale_);
        per_expert_scale_ = infinilm::weights::Weight(runtime, {num_experts_}, dtype);
        this->bind_weight("per_expert_scale", per_expert_scale_);

        ones_hidden_ = ops::make_filled_param(runtime, {hidden_size_}, dtype, 1.0);
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

void Gemma4TextRouter::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    ModelWeights::process_weights_after_loading(runtime, pre_transpose);
    scale_eff_ = ops::scale_out(runtime, scale_.tensor(), scalar_root_size_);
    auto pes_fp32 = ops::cast(runtime, per_expert_scale_.tensor(), infinilm::runtime::DataType::kFloat32);
    per_expert_scale_fp32_ = pes_fp32->contiguous(runtime)->view({num_experts_, 1});
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> Gemma4TextRouter::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states_2d) const {
    runtime.assertOwnerThread();
    const size_t ntoken = hidden_states_2d->size(0);

    // 1. Unscaled RMSNorm -> * (scale * hidden_size^-0.5)
    auto x_norm = ops::rms_norm(runtime, hidden_states_2d, ones_hidden_, rms_norm_eps_);
    auto eff = scale_eff_ ? scale_eff_ : ops::scale_out(runtime, scale_.tensor(), scalar_root_size_);
    auto x_scaled = ops::mul(runtime, x_norm, eff);

    // 2. Router projection -> [ntoken, num_experts]
    auto logits = proj_->forward(runtime, x_scaled);

    // 3. Softmax(fp32) + top-k + renorm via native TopkSoftmax
    auto scores = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kFloat32);
    auto indices = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kInt32);
    auto scratch = infinilm::runtime::Tensor::empty(runtime, {ntoken, top_k_experts_}, infinilm::runtime::DataType::kInt32);

    infini::ops::TopkSoftmaxConfig topk_config{0.0f, 0.0f};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, topk_config,
        logits, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{}, true /* renorm */, scores, indices, scratch);
    INFINILM_TRACE_OP(MoeTopkSoftmax, scores);

    // 4. Multiply by per_expert_scale[top_k_index] on GPU via Embedding + Mul
    auto pes_table = per_expert_scale_fp32_
                       ? per_expert_scale_fp32_
                       : ops::cast(runtime, per_expert_scale_.tensor(), infinilm::runtime::DataType::kFloat32)->view({num_experts_, 1});
    auto gathered_scale = infinilm::runtime::Tensor::empty(
        runtime, {ntoken, top_k_experts_, 1}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Embedding>(
        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
        indices, pes_table, gathered_scale);
    ops::mul_inplace(runtime, scores, gathered_scale->view({ntoken, top_k_experts_}));

    return {scores, indices};
}

Gemma4TextExperts::Gemma4TextExperts(infinilm::runtime::Runtime &runtime,
                                     std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                     const Gemma4TextSpec &spec,
                                     const engine::distributed::RankInfo &rank_info)
    : num_experts_(spec.num_experts),
      top_k_experts_(spec.top_k_experts),
      hidden_size_(spec.hidden_size),
      moe_intermediate_size_(spec.moe_intermediate_size),
      tp_size_(rank_info.tp_size),
      tp_comm_(rank_info.comm) {
    runtime.assertOwnerThread();
    const size_t tp = static_cast<size_t>(rank_info.tp_size);
    if (moe_intermediate_size_ % tp != 0) {
        throw std::invalid_argument("Gemma4TextExperts: moe_intermediate_size must be divisible by tp_size");
    }
    moe_intermediate_per_rank_ = moe_intermediate_size_ / tp;
    const auto dtype = model_config->get_dtype();
    try {
        // TP-sharded 3D expert weights (zero-copy split from gate_up_proj in _remap_gemma4):
        //   gate_proj: [E, M/tp, H] (sharded on dim 1)
        //   up_proj:   [E, M/tp, H] (sharded on dim 1)
        //   down_proj: [E, H, M/tp] (sharded on dim 2)
        gate_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, moe_intermediate_size_, hidden_size_}, dtype,
            /*tp_dim=*/1, rank_info.tp_rank, rank_info.tp_size);
        this->bind_weight("gate_proj", gate_proj_);
        up_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, moe_intermediate_size_, hidden_size_}, dtype,
            /*tp_dim=*/1, rank_info.tp_rank, rank_info.tp_size);
        this->bind_weight("up_proj", up_proj_);
        down_proj_ = infinilm::weights::Weight(
            runtime, {num_experts_, hidden_size_, moe_intermediate_size_}, dtype,
            /*tp_dim=*/2, rank_info.tp_rank, rank_info.tp_size);
        this->bind_weight("down_proj", down_proj_);
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4TextExperts::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states_2d,
    const infinilm::runtime::Tensor &top_k_index,
    const infinilm::runtime::Tensor &top_k_weights) const {
    runtime.assertOwnerThread();
    const size_t num_tokens = hidden_states_2d->size(0);
    const auto dtype = hidden_states_2d->dtype();

    // Read small routing indices [num_tokens, top_k] to host to dispatch only active experts.
    const size_t total_assignments = num_tokens * top_k_experts_;
    std::vector<int32_t> host_indices(total_assignments);
    if (runtime.device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(host_indices.data(), top_k_index->data(), total_assignments * sizeof(int32_t));
    } else {
        runtime.memcpyD2H(host_indices.data(), top_k_index->data(), total_assignments * sizeof(int32_t));
        runtime.syncStream();
    }

    infinilm::runtime::Tensor final_out;
    if (num_tokens == 1) {
        // Ultra-fast single-token decode path: fold scalar routing weight into Gemm alpha
        // and reuse one [1, H] scratch buffer across active experts.
        std::vector<float> host_weights(total_assignments);
        if (runtime.device().type() == infinilm::runtime::Device::Type::kCpu) {
            std::memcpy(host_weights.data(), top_k_weights->data(), total_assignments * sizeof(float));
        } else {
            runtime.memcpyD2H(host_weights.data(), top_k_weights->data(), total_assignments * sizeof(float));
            runtime.syncStream();
        }
        final_out = ops::make_filled_tensor(runtime, {1, hidden_size_}, dtype, 0.0);
        auto single_out_buf = infinilm::runtime::Tensor::empty(runtime, {1, hidden_size_}, dtype);
        for (size_t k = 0; k < top_k_experts_; ++k) {
            const int32_t eid = host_indices[k];
            if (eid < 0 || static_cast<size_t>(eid) >= num_experts_) {
                continue;
            }
            auto w_gate = gate_proj_.tensor()->narrow({{0, static_cast<size_t>(eid), 1}})->squeeze(0);
            auto w_up = up_proj_.tensor()->narrow({{0, static_cast<size_t>(eid), 1}})->squeeze(0);
            auto w_down = down_proj_.tensor()->narrow({{0, static_cast<size_t>(eid), 1}})->squeeze(0);

            auto gate = infinilm::layers::linear::dense_projection(runtime, hidden_states_2d, w_gate, std::nullopt);
            auto up = infinilm::layers::linear::dense_projection(runtime, hidden_states_2d, w_up, std::nullopt);
            auto act = ops::mul(runtime, ops::gelu_tanh(runtime, gate), up);
            infinilm::layers::linear::dense_projection(
                runtime, act, w_down, std::nullopt, host_weights[k], std::nullopt, false, single_out_buf);
            ops::add_inplace(runtime, final_out, single_out_buf);
        }
    } else {
        // Batched prefill path: 1 global Embedding gather -> per-expert contiguous slices ->
        // 1 global Embedding un-permute -> 1 batched Gemm weighted reduction across top_k.
        // Zero per-token scatter loops and zero H2D weight copies; 100% native slot-0 ops.
        struct ExpertSlice {
            size_t eid;
            size_t offset;
            size_t count;
        };
        std::vector<std::vector<int32_t>> bucket_slots(num_experts_);
        for (size_t s = 0; s < total_assignments; ++s) {
            const int32_t eid = host_indices[s];
            if (eid >= 0 && static_cast<size_t>(eid) < num_experts_) {
                bucket_slots[static_cast<size_t>(eid)].push_back(static_cast<int32_t>(s));
            }
        }

        std::vector<int32_t> gather_token_ids;
        gather_token_ids.reserve(total_assignments);
        std::vector<int32_t> inv_perm(total_assignments, 0);
        std::vector<ExpertSlice> active_experts;
        active_experts.reserve(num_experts_);
        for (size_t eid = 0; eid < num_experts_; ++eid) {
            const auto &slots = bucket_slots[eid];
            if (slots.empty()) {
                continue;
            }
            const size_t offset = gather_token_ids.size();
            for (int32_t slot : slots) {
                inv_perm[static_cast<size_t>(slot)] = static_cast<int32_t>(gather_token_ids.size());
                gather_token_ids.push_back(static_cast<int32_t>(static_cast<size_t>(slot) / top_k_experts_));
            }
            active_experts.push_back({eid, offset, slots.size()});
        }

        const size_t active_total = gather_token_ids.size();
        const auto cpu_device = infinilm::runtime::Device(infinilm::runtime::Device::Type::kCpu, 0);
        const auto dev_type = runtime.device().type();
        const auto emb_cfg = infini::ops::Embedding::DefaultConfig(dev_type);

        auto idx_dev = infinilm::runtime::Tensor::empty(runtime, {active_total}, infinilm::runtime::DataType::kInt32);
        idx_dev->copy_from(runtime, infinilm::runtime::Tensor::from_blob(
                                        gather_token_ids.data(), {active_total},
                                        infinilm::runtime::DataType::kInt32, cpu_device));
        auto all_x = infinilm::runtime::Tensor::empty(runtime, {active_total, hidden_size_}, dtype);
        infinilm::execution::submit<infini::ops::Embedding>(runtime, emb_cfg, idx_dev, hidden_states_2d, all_x);

        auto all_y = infinilm::runtime::Tensor::empty(runtime, {active_total, hidden_size_}, dtype);
        for (const auto &ex : active_experts) {
            auto x_e = all_x->narrow({{0, ex.offset, ex.count}});
            auto y_e = all_y->narrow({{0, ex.offset, ex.count}});
            auto w_gate = gate_proj_.tensor()->narrow({{0, ex.eid, 1}})->squeeze(0);
            auto w_up = up_proj_.tensor()->narrow({{0, ex.eid, 1}})->squeeze(0);
            auto w_down = down_proj_.tensor()->narrow({{0, ex.eid, 1}})->squeeze(0);

            auto gate = infinilm::layers::linear::dense_projection(runtime, x_e, w_gate, std::nullopt);
            auto up = infinilm::layers::linear::dense_projection(runtime, x_e, w_up, std::nullopt);
            auto act = ops::mul(runtime, ops::gelu_tanh(runtime, gate), up);
            infinilm::layers::linear::dense_projection(
                runtime, act, w_down, std::nullopt, 1.0F, std::nullopt, false, y_e);
        }

        // Un-permute expert outputs to [num_tokens, top_k_experts_, hidden_size_] in 1 Embedding op
        auto inv_dev = infinilm::runtime::Tensor::empty(
            runtime, {total_assignments}, infinilm::runtime::DataType::kInt32);
        inv_dev->copy_from(runtime, infinilm::runtime::Tensor::from_blob(
                                        inv_perm.data(), {total_assignments},
                                        infinilm::runtime::DataType::kInt32, cpu_device));
        auto gathered_y = infinilm::runtime::Tensor::empty(
            runtime, {total_assignments, hidden_size_}, dtype);
        infinilm::execution::submit<infini::ops::Embedding>(runtime, emb_cfg, inv_dev, all_y, gathered_y);

        // Weighted sum across top_k in 1 batched Gemm: [T, 1, K] @ [T, K, H] -> [T, 1, H]
        auto w_3d = ops::cast(runtime, top_k_weights, dtype)->view({num_tokens, 1, top_k_experts_});
        auto y_3d = gathered_y->view({num_tokens, top_k_experts_, hidden_size_});
        auto out_3d = infinilm::runtime::Tensor::empty(runtime, {num_tokens, 1, hidden_size_}, dtype);
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Gemm::DefaultConfig(dev_type), w_3d, y_3d,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
            std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out_3d);
        final_out = out_3d->view({num_tokens, hidden_size_});
    }

    if (tp_size_ > 1) {
        infinilm::engine::distributed::allreduce_(runtime, final_out, final_out, infinicclSum, tp_comm_);
    }
    return final_out;
}

} // namespace infinilm::models::gemma4
