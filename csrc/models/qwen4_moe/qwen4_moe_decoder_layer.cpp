#include "qwen4_moe_decoder_layer.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include <algorithm>
#include <base/grouped_rms_norm.h>
#include <base/hc_block_gate.h>
#include <base/hc_combine_weighted.h>
#include <base/hc_combine_weighted_rms_norm.h>
#include <base/hc_up_gate.h>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace infinilm::models::qwen4_moe {

namespace {

bool qwen4_moe_debug_enabled() {
    return std::getenv("INFINILM_QWEN4_DEBUG") != nullptr;
}

} // namespace

using infini::ops::Add;
using infini::ops::Mul;
using infini::ops::Sigmoid;
using infini::ops::Silu;

Qwen4MoeDecoderLayer::Qwen4MoeDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config)
    : layer_idx_(layer_idx) {
    runtime.assertOwnerThread();

    const auto layer_types = model_config->get<std::vector<std::string>>("layer_types");
    layer_type_ = layer_types.at(layer_idx);
    if (layer_type_ != "linear_attention" && layer_type_ != "full_attention") {
        throw std::invalid_argument("Qwen4MoeDecoderLayer: unsupported layer_type '" + layer_type_ + "'");
    }

    const auto &dtype = model_config->get_dtype();
    hidden_size_ = model_config->get<size_t>("hidden_size");
    hc_count_ = model_config->get_config_json().value("hc_count", 4);
    hc_lowrank_ = model_config->get_config_json().value("hc_lowrank", 256);
    hc_hidden_size_ = hc_count_ * hidden_size_;
    const double rms_norm_eps = model_config->get<double>("rms_norm_eps");

    for (size_t g = 0; g < hc_count_; ++g) {
        hc_norm_attn_[g] = this->bind_child(
            "attn_hyper_connection.hc_norm_" + std::to_string(g),
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size_, rms_norm_eps, dtype));
        hc_norm_mlp_[g] = this->bind_child(
            "mlp_hyper_connection.hc_norm_" + std::to_string(g),
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size_, rms_norm_eps, dtype));
    }

    input_mix_down_attn_ = this->bind_child(
        "attn_hyper_connection.input_mix_weight_down",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_hidden_size_, hc_lowrank_, false, dtype));
    input_mix_up_attn_ = this->bind_child(
        "attn_hyper_connection.input_mix_weight_up",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_lowrank_, hc_hidden_size_, false, dtype));
    block_inject_attn_ = this->bind_child(
        "attn_hyper_connection.block_inject_weight",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_hidden_size_, hc_count_, false, dtype));

    input_mix_down_mlp_ = this->bind_child(
        "mlp_hyper_connection.input_mix_weight_down",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_hidden_size_, hc_lowrank_, false, dtype));
    input_mix_up_mlp_ = this->bind_child(
        "mlp_hyper_connection.input_mix_weight_up",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_lowrank_, hc_hidden_size_, false, dtype));
    block_inject_mlp_ = this->bind_child(
        "mlp_hyper_connection.block_inject_weight",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hc_hidden_size_, hc_count_, false, dtype));

    if (layer_type_ == "linear_attention") {
        linear_attn_ = this->bind_child(
            "linear_attn",
            std::make_shared<qwen3_next::Qwen3NextGatedDeltaNet>(
                runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
    } else {
        self_attn_ = this->bind_child(
            "self_attn",
            std::make_shared<qwen3_5::Qwen35Attention>(
                runtime, model_config, layer_idx, rank_info, attention_backend));
    }

    mlp_ = this->bind_child(
        "mlp",
        std::make_shared<qwen3_next::Qwen3NextSparseMoeBlock>(
            runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));

    const auto &config_json = model_config->get_config_json();
    if (config_json.contains("ple_layer_ids")) {
        const auto ple_layer_ids =
            config_json.at("ple_layer_ids").get<std::vector<int>>();
        if (std::find(ple_layer_ids.begin(), ple_layer_ids.end(),
                      static_cast<int>(layer_idx + 1))
                != ple_layer_ids.end()) {
        ple_ = this->bind_child(
                "ple",
                std::make_shared<Qwen4MoePLELayer>(
                    runtime, model_config, rank_info));
        }
    }
}

void Qwen4MoeDecoderLayer::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    runtime.assertOwnerThread();
    // hc_mix folds 1/hc_count into these projections instead of scaling their
    // outputs on every forward. Qwen4 uses hc_count=4, so the fold is exact in
    // BF16; any other count keeps the runtime scaling in the reference path.
    hc_norm_eps_ = hc_norm_attn_[0]->eps();
    folded_scales_ = hc_count_ != 0 && (hc_count_ & (hc_count_ - 1)) == 0;
    if (!folded_scales_) {
        return;
    }
    const double scale = 1.0 / static_cast<double>(hc_count_);
    hc_norm_weight_attn_ = concat_norm_weights(runtime, hc_norm_attn_);
    hc_norm_weight_mlp_ = concat_norm_weights(runtime, hc_norm_mlp_);
    fold_weight_scale(runtime, input_mix_down_attn_->weight(), scale);
    fold_weight_scale(runtime, input_mix_down_mlp_->weight(), scale);
    fold_weight_scale(runtime, block_inject_attn_->weight(), scale);
    fold_weight_scale(runtime, block_inject_mlp_->weight(), scale);
    // Packed weights must be consumed through the child linear layout metadata.
    if (pre_transpose) {
        return;
    }
    // `down` and `inject` read the same `normed`; one projection serves both.
    hc_down_inject_attn_ = concat_projection_weights(
        runtime, input_mix_down_attn_->weight(), block_inject_attn_->weight());
    hc_down_inject_mlp_ = concat_projection_weights(
        runtime, input_mix_down_mlp_->weight(), block_inject_mlp_->weight());
}

infinilm::runtime::Tensor Qwen4MoeDecoderLayer::concat_projection_weights(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &first,
    const infinilm::runtime::Tensor &second) const {
    // Children keep their native [out, in] weights: `weight()` is the
    // registered parameter, which is also what the projection reads. Both
    // projections read the same `normed`, so stacked output rows give one
    // projection for both. An unexpected layout is an error, not a fallback:
    // silently skipping the merge once went unnoticed.
    if (!first || !second || first->ndim() != 2 || second->ndim() != 2
        || first->size(1) != hc_hidden_size_ || second->size(1) != hc_hidden_size_
        || first->dtype() != second->dtype()) {
        throw std::invalid_argument("Qwen4MoeDecoderLayer: unexpected hyper-connection weight layout");
    }
    // Pad the merged output width to a multiple of 16 so cuBLAS keeps an
    // aligned fast path; the pad rows are never read.
    const size_t total = first->size(0) + second->size(0);
    const size_t padded = (total + 15) / 16 * 16;
    auto merged = infinilm::runtime::Tensor::empty(
        runtime, {padded, hc_hidden_size_}, first->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        merged, 0.0, merged);
    merged->narrow({{0, 0, first->size(0)}})->copy_from(runtime, first);
    merged->narrow({{0, first->size(0), second->size(0)}})->copy_from(runtime, second);
    runtime.syncStream();
    return merged;
}

infinilm::runtime::Tensor Qwen4MoeDecoderLayer::concat_norm_weights(
    infinilm::runtime::Runtime &runtime,
    const std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> &norms) {
    auto weight = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{hc_count_ * hidden_size_}, norms[0]->weight()->dtype());
    for (size_t g = 0; g < hc_count_; ++g) {
        weight->narrow({{0, g * hidden_size_, hidden_size_}})->copy_from(runtime, norms[g]->weight());
    }
    return weight;
}

void Qwen4MoeDecoderLayer::fold_weight_scale(
    infinilm::runtime::Runtime &runtime, infinilm::runtime::Tensor weight,
    double scale) {
    auto scaled = infinilm::runtime::Tensor::empty(runtime, weight->shape(), weight->dtype());
    auto factor = infinilm::runtime::Tensor::empty(runtime, weight->shape(), weight->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        factor, scale, factor);
    infinilm::execution::submit<Mul>(
        runtime, Mul::DefaultConfig(runtime.device().type()), weight, factor, scaled);
    weight->copy_from(runtime, scaled);
    runtime.syncStream();
}

namespace {

void dump_first8(const char *name, const infinilm::runtime::Tensor &t) {
    const size_t last = t->size(t->ndim() - 1);
    auto rows = t->view({t->numel() / last, last});
    std::cerr << "[HcMixCheck] " << name << ": "
              << rows->narrow({{0, 0, 1}, {1, 0, last < 8 ? last : 8}}) << std::endl;
}

} // namespace

std::tuple<infinilm::runtime::Tensor,
           infinilm::runtime::Tensor,
           infinilm::runtime::Tensor,
           infinilm::runtime::Tensor>
Qwen4MoeDecoderLayer::hc_mix(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hyper_input,
    bool is_attn,
    const infinilm::runtime::Tensor &combine_block,
    const infinilm::runtime::Tensor &combine_inject) {
    static const bool use_reference = std::getenv("INFINILM_QWEN4_HC_REFERENCE") != nullptr;
    if (use_reference || !folded_scales_) {
        auto input = hyper_input;
        if (combine_block) {
            input = hc_combine(runtime, hyper_input, combine_block, combine_inject);
        }
        auto reference = hc_mix_reference(runtime, input, is_attn);
        return std::make_tuple(std::get<0>(reference), std::get<1>(reference),
                               std::get<2>(reference), input);
    }

    const auto &shape = hyper_input->shape();

    // One fused kernel normalizes every HC group; the per-group weights were
    // concatenated into a single [hc_count * H] tensor after loading.
    // Keep the caller-facing shapes of the reference path: `normed` matches
    // the hyper input and `inject` ends with hc_count.
    std::vector<size_t> out_shape(shape.begin(), shape.end() - 1);
    out_shape.push_back(hidden_size_);
    std::vector<size_t> inject_shape(shape.begin(), shape.end() - 1);
    inject_shape.push_back(hc_count_);
    auto normed = infinilm::runtime::Tensor::empty(runtime, shape, hyper_input->dtype());
    const auto &norm_weight = is_attn ? hc_norm_weight_attn_ : hc_norm_weight_mlp_;
    infinilm::runtime::Tensor residual = hyper_input;
    const bool fuse_combine = combine_block && combine_inject
                           && (runtime.device().type() == infinilm::runtime::Device::Type::kNvidia
                               || runtime.device().type() == infinilm::runtime::Device::Type::kAscend)
                           && hyper_input->is_contiguous() && combine_block->is_contiguous()
                           && combine_inject->is_contiguous()
                           && combine_block->dtype() == hyper_input->dtype()
                           && combine_inject->dtype() == hyper_input->dtype();
    if (fuse_combine) {
        // The combine and the group norm read and write the same 8192 values,
        // so one launch produces both the residual and the normalized input.
        residual = infinilm::runtime::Tensor::empty(runtime, shape, hyper_input->dtype());
        infinilm::execution::submit<infini::ops::HcCombineWeightedRmsNorm>(
            runtime, infini::ops::HcCombineWeightedRmsNorm::DefaultConfig(runtime.device().type()), hyper_input,
            combine_block, combine_inject, norm_weight, hidden_size_, hc_count_, hc_norm_eps_, residual,
            normed);
    } else {
        if (combine_block) {
            residual = hc_combine(runtime, hyper_input, combine_block, combine_inject);
        }
        infinilm::execution::submit<infini::ops::GroupedRmsNorm>(
            runtime, infini::ops::GroupedRmsNorm::DefaultConfig(runtime.device().type()), residual, norm_weight,
            hc_norm_eps_, hidden_size_, normed);
    }

    // 1/hc_count is folded into the projections, so no runtime scaling is needed.
    const auto &merged = is_attn ? hc_down_inject_attn_ : hc_down_inject_mlp_;
    infinilm::runtime::Tensor down;
    infinilm::runtime::Tensor inject_logits;
    if (merged) {
        // One Gemm produces [down | inject_logits] from the same `normed`.
        auto both = infinilm::layers::linear::dense_projection(
            runtime, normed, merged, std::nullopt, 1.0F, std::nullopt, false);
        if (!both) {
            throw std::logic_error("Qwen4MoeDecoderLayer: merged hyper-connection projection returned no output");
        }
        const size_t last = both->ndim() - 1;
        down = both->narrow({{last, 0, hc_lowrank_}});
        inject_logits = both->narrow({{last, hc_lowrank_, hc_count_}});
    } else {
        down = (is_attn ? input_mix_down_attn_ : input_mix_down_mlp_)->forward(runtime, normed);
        inject_logits = (is_attn ? block_inject_attn_ : block_inject_mlp_)->forward(runtime, normed);
    }
    auto mixed = infinilm::runtime::Tensor::empty(runtime, out_shape, hyper_input->dtype());
    auto inject = infinilm::runtime::Tensor::empty(runtime, inject_shape, hyper_input->dtype());
    // The silu, the up projection and the block gate read and write the same
    // 8192 values, so one kernel can do all three. The silu rounding is the
    // SiluKernel expression, so the activation is unchanged; only the dot
    // order differs from cuBLAS.
    static const char *up_gate_env = std::getenv("INFINILM_QWEN4_HC_UP_GATE");
    static const bool use_up_gate = up_gate_env == nullptr || std::string(up_gate_env) != "0";
    const auto &up_linear = is_attn ? input_mix_up_attn_ : input_mix_up_mlp_;
    const auto &up_weight = up_linear->weight();
    if (use_up_gate && normed->numel() / hc_hidden_size_ <= 4
        && runtime.device().type() == infinilm::runtime::Device::Type::kNvidia
        && down->stride(down->ndim() - 1) == 1
        && inject_logits->stride(inject_logits->ndim() - 1) == 1
        && normed->is_contiguous() && up_weight && up_weight->is_contiguous()
        && down->dtype() == normed->dtype()
        && down->dtype() == up_weight->dtype()
        && down->size(down->ndim() - 1) == hc_lowrank_) {
        infinilm::execution::submit<infini::ops::HcUpGate>(
            runtime, infini::ops::HcUpGate::DefaultConfig(runtime.device().type()), down, up_weight, normed,
            inject_logits, hidden_size_, hc_count_, mixed, inject);
    } else {
        auto act = infinilm::runtime::Tensor::empty(runtime, down->shape(), down->dtype());
        infinilm::execution::submit<Silu>(
            runtime, Silu::DefaultConfig(runtime.device().type()), down, act);
        auto up = up_linear->forward(runtime, act);
        infinilm::execution::submit<infini::ops::HcBlockGate>(
            runtime, infini::ops::HcBlockGate::DefaultConfig(runtime.device().type()), up, normed,
            inject_logits, hidden_size_, hc_count_, mixed, inject);
    }
    auto mixed_reshaped = mixed;

    if (qwen4_moe_debug_enabled() && layer_idx_ == 3 && runtime.device().index() == 0) {
        runtime.syncStream();
        auto reference = hc_mix_reference(runtime, hyper_input, is_attn);
        std::cerr << "[HcMixCheck] layer 3 " << (is_attn ? "attn" : "mlp") << std::endl;
        dump_first8("  mixed ref   ", std::get<0>(reference));
        dump_first8("  mixed fused ", mixed_reshaped);
        dump_first8("  inject ref  ", std::get<2>(reference));
        dump_first8("  inject fused", inject);
    }
    return std::make_tuple(mixed_reshaped, normed, inject, residual);
}

std::tuple<infinilm::runtime::Tensor,
           infinilm::runtime::Tensor,
           infinilm::runtime::Tensor>
Qwen4MoeDecoderLayer::hc_mix_reference(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hyper_input,
    bool is_attn) {
    const auto &shape = hyper_input->shape();
    const size_t leading = hyper_input->numel() / hc_hidden_size_;

    // Weights are pre-scaled by 1/hc_count after loading; only apply the
    // runtime scale when that fold is unavailable.
    const double proj_scale = folded_scales_ ? 1.0 : 1.0 / static_cast<double>(hc_count_);

    auto input_view = hyper_input->view({leading, hc_count_, hidden_size_});
    auto normed = infinilm::runtime::Tensor::empty(runtime, shape, hyper_input->dtype());
    auto normed_2d = normed->view({leading, hc_hidden_size_});
    for (size_t g = 0; g < hc_count_; ++g) {
        auto in_g = input_view->narrow({{1, g, 1}})->view({leading, hidden_size_});
        auto out_g = (is_attn ? hc_norm_attn_[g] : hc_norm_mlp_[g])->forward(runtime, in_g);
        auto out_slice = normed_2d->narrow({{1, g * hidden_size_, hidden_size_}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            out_g, false, out_slice);
    }

    if (layer_idx_ == 3 && is_attn && runtime.device().index() == 0) {
        auto normed_slice = normed_2d->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer3] attn_normed first8: " << normed_slice << std::endl;
        }
    }

    if (layer_idx_ == 3 && !is_attn && runtime.device().index() == 0) {
        auto normed_slice = normed_2d->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer3] mlp_normed first8: " << normed_slice << std::endl;
        }
    }

    auto down = (is_attn ? input_mix_down_attn_ : input_mix_down_mlp_)->forward(runtime, normed);
    {
        auto scaled = infinilm::runtime::Tensor::empty(runtime, down->shape(), down->dtype());
        auto inv_hc = infinilm::runtime::Tensor::empty(runtime, down->shape(), down->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            inv_hc, proj_scale, inv_hc);
        infinilm::execution::submit<Mul>(
            runtime, Mul::DefaultConfig(runtime.device().type()),
            down, inv_hc, scaled);
        auto activated = infinilm::runtime::Tensor::empty(runtime, down->shape(), down->dtype());
        infinilm::execution::submit<Silu>(
            runtime, Silu::DefaultConfig(runtime.device().type()),
            scaled, activated);
        down = activated;
    }

    auto up = (is_attn ? input_mix_up_attn_ : input_mix_up_mlp_)->forward(runtime, down);
    auto gate = infinilm::runtime::Tensor::empty(runtime, up->shape(), up->dtype());
    infinilm::execution::submit<Sigmoid>(
        runtime, Sigmoid::DefaultConfig(runtime.device().type()),
        up, gate);

    auto gate_view = gate->view({leading, hc_count_, hidden_size_});
    auto normed_view = normed->view({leading, hc_count_, hidden_size_});
    auto mixed = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{leading, hidden_size_}, gate->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        mixed, 0.0, mixed);
    for (size_t h = 0; h < hc_count_; ++h) {
        auto g = gate_view->narrow({{1, h, 1}});
        auto n = normed_view->narrow({{1, h, 1}});
        auto prod = infinilm::runtime::Tensor::empty(runtime, g->shape(), g->dtype());
        infinilm::execution::submit<Mul>(
            runtime, Mul::DefaultConfig(runtime.device().type()),
            g, n, prod);
        auto prod_2d = prod->view({leading, hidden_size_});
        infinilm::execution::submit<Add>(
            runtime, Add::DefaultConfig(runtime.device().type()),
            mixed, prod_2d, mixed);
    }
    {
        auto inv_hc = infinilm::runtime::Tensor::empty(
            runtime, mixed->shape(), mixed->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            inv_hc, 1.0 / static_cast<double>(hc_count_), inv_hc);
        infinilm::execution::submit<Mul>(
            runtime, Mul::DefaultConfig(runtime.device().type()),
            mixed, inv_hc, mixed);
    }

    std::vector<size_t> out_shape(shape.begin(), shape.end() - 1);
    out_shape.push_back(hidden_size_);
    auto mixed_reshaped = mixed->view(out_shape);

    auto inj = (is_attn ? block_inject_attn_ : block_inject_mlp_)->forward(runtime, normed);
    auto inj_div = infinilm::runtime::Tensor::empty(runtime, inj->shape(), inj->dtype());
    auto inj_inv_hc = infinilm::runtime::Tensor::empty(runtime, inj->shape(), inj->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        inj_inv_hc, proj_scale, inj_inv_hc);
    infinilm::execution::submit<Mul>(
        runtime, Mul::DefaultConfig(runtime.device().type()),
        inj, inj_inv_hc, inj_div);
    auto inj_sig = infinilm::runtime::Tensor::empty(runtime, inj->shape(), inj->dtype());
    infinilm::execution::submit<Sigmoid>(
        runtime, Sigmoid::DefaultConfig(runtime.device().type()),
        inj_div, inj_sig);
    auto inj_two = infinilm::runtime::Tensor::empty(runtime, inj_sig->shape(), inj_sig->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        inj_two, 2.0, inj_two);
    auto inj_final = infinilm::runtime::Tensor::empty(runtime, inj_sig->shape(), inj_sig->dtype());
    infinilm::execution::submit<Mul>(
        runtime, Mul::DefaultConfig(runtime.device().type()),
        inj_sig, inj_two, inj_final);

    return std::make_tuple(mixed_reshaped, normed, inj_final);
}

infinilm::runtime::Tensor Qwen4MoeDecoderLayer::hc_combine(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hyper_input,
    const infinilm::runtime::Tensor &block_output,
    const infinilm::runtime::Tensor &injection_weights) {
    // out[..., hc*H + j] = hyper_input[..., hc*H + j] + block_output[..., j] * injection_weights[..., hc]
    auto out = infinilm::runtime::Tensor::empty(runtime, hyper_input->shape(), hyper_input->dtype());
    infinilm::execution::submit<infini::ops::HcCombineWeighted>(
        runtime, infini::ops::HcCombineWeighted::DefaultConfig(runtime.device().type()), hyper_input,
        block_output, injection_weights, hidden_size_, hc_count_, out);
    return out;
}

std::tuple<infinilm::runtime::Tensor,
           infinilm::runtime::Tensor,
           infinilm::runtime::Tensor>
Qwen4MoeDecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::runtime::Tensor &hyper_states,
    const infinilm::runtime::Tensor &prev_block_output,
    const infinilm::runtime::Tensor &prev_injection,
    infinilm::global_state::ForwardContext &forward_context) {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();

    const bool use_ple = ple_ && std::getenv("INFINILM_DISABLE_PLE") == nullptr;

    // A PLE sits between the previous block's combine and this mix, so only a
    // layer without one can fold the combine into the norm launch.
    if (prev_block_output && use_ple) {
        hyper_states = hc_combine(
            runtime, hyper_states, prev_block_output, prev_injection);
    }

    if (use_ple) {
        hyper_states = ple_->forward(
            runtime, hyper_states, input_ids, forward_context);
    }

    infinilm::runtime::Tensor attn_block_input;
    infinilm::runtime::Tensor attn_injection;
    std::tie(attn_block_input, std::ignore, attn_injection, hyper_states) = hc_mix(runtime, hyper_states, true,
                                                                                   prev_block_output && !use_ple ? prev_block_output : infinilm::runtime::Tensor(),
                                                                                   prev_block_output && !use_ple ? prev_injection : infinilm::runtime::Tensor());

    if (qwen4_moe_debug_enabled() && (layer_idx_ == 0 || layer_idx_ == 3)
        && runtime.device().index() == 0) {
        auto inj_slice = attn_injection->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 4}});
        std::cerr << "[Qwen4MoeLayer" << layer_idx_ << "] attn_injection: " << inj_slice << std::endl;
        std::cerr << "[Qwen4MoeLayer" << layer_idx_ << "] attn_inject_weight first8: "
                  << block_inject_attn_->weight()->narrow({{0, 0, 1}, {1, 0, 8}}) << std::endl;
    }

    if (layer_idx_ == 0 && runtime.device().index() == 0) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer0] attn_injection shape=";
        }
        for (auto d : attn_injection->shape()) {
            if (qwen4_moe_debug_enabled()) {
                std::cerr << d << ",";
            }
        }
        if (qwen4_moe_debug_enabled()) {
            std::cerr << " strides=";
        }
        for (auto d : attn_injection->strides()) {
            if (qwen4_moe_debug_enabled()) {
                std::cerr << d << ",";
            }
        }
        if (qwen4_moe_debug_enabled()) {
            std::cerr << std::endl;
        }
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer0] hyper_states shape=";
        }
        for (auto d : hyper_states->shape()) {
            if (qwen4_moe_debug_enabled()) {
                std::cerr << d << ",";
            }
        }
        if (qwen4_moe_debug_enabled()) {
            std::cerr << " strides=";
        }
        for (auto d : hyper_states->strides()) {
            if (qwen4_moe_debug_enabled()) {
                std::cerr << d << ",";
            }
        }
        if (qwen4_moe_debug_enabled()) {
            std::cerr << std::endl;
        }
    }

    if ((layer_idx_ == 0 || layer_idx_ == 1 || layer_idx_ == 3) && runtime.device().index() == 0) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer" << layer_idx_ << "] attn_block_input first8:";
        }
        auto debug_input = attn_block_input->view({attn_block_input->numel() / hidden_size_, hidden_size_});
        auto debug_input_slice = debug_input->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << debug_input_slice << std::endl;
        }
    }

    infinilm::runtime::Tensor attn_out;
    if (layer_type_ == "linear_attention") {
        attn_out = linear_attn_->forward(attn_block_input, forward_context);
    } else {
        attn_out = self_attn_->forward(positions, attn_block_input, forward_context);
    }

    infinilm::runtime::Tensor mlp_block_input;
    infinilm::runtime::Tensor mlp_injection;
    std::tie(mlp_block_input, std::ignore, mlp_injection, hyper_states) = hc_mix(runtime, hyper_states, false, attn_out, attn_injection);

    if (qwen4_moe_debug_enabled() && layer_idx_ == 0 && runtime.device().index() == 0) {
        runtime.syncStream();
        auto combined_slice3 = hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 3 * hidden_size_, 8}});
        std::cerr << "[Qwen4MoeLayer0] after_attention_combine stream3: " << combined_slice3 << std::endl;
    }

    if ((layer_idx_ == 0 || layer_idx_ == 1 || layer_idx_ == 3) && runtime.device().index() == 0) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer" << layer_idx_ << "] attn_out first8:";
        }
        auto debug_attn = attn_out->view({attn_out->numel() / hidden_size_, hidden_size_});
        auto debug_attn_slice = debug_attn->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << debug_attn_slice << std::endl;
        }
    }

    if (qwen4_moe_debug_enabled() && layer_idx_ == 0 && runtime.device().index() == 0) {
        runtime.syncStream();
        auto inj_slice = mlp_injection->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 4}});
        std::cerr << "[Qwen4MoeLayer0] mlp_injection: " << inj_slice << std::endl;
    }

    if (false && layer_idx_ == 1) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer1] mlp_block_input first8:";
        }
        auto debug_mlp_input = mlp_block_input->view({mlp_block_input->numel() / hidden_size_, hidden_size_});
        auto debug_mlp_input_slice = debug_mlp_input->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << debug_mlp_input_slice << std::endl;
        }
    }

    if (std::getenv("INFINILM_QWEN4_DEBUG") != nullptr && layer_idx_ == 0 && runtime.device().index() == 0) {
        runtime.syncStream();
        std::cerr << "[Qwen4MoeLayer0] mlp_block_input first8: " << mlp_block_input->view({mlp_block_input->numel() / hidden_size_, hidden_size_})->narrow({{0, 0, 1}, {1, 0, 8}}) << std::endl;
        std::cerr << "[Qwen4MoeLayer0] mlp_injection first4: " << mlp_injection->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 4}}) << std::endl;
    }

    auto mlp_out = mlp_->forward(runtime, mlp_block_input);

    if (std::getenv("INFINILM_QWEN4_DEBUG") != nullptr && layer_idx_ == 0 && runtime.device().index() == 0) {
        runtime.syncStream();
        std::cerr << "[Qwen4MoeLayer0] hyper_after_mlp first8: " << hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 8}}) << std::endl;
    }

    if (std::getenv("INFINILM_LAYER_SCAN") != nullptr && runtime.device().index() == 0) {
        runtime.syncStream();
        auto scan_all = mlp_out->view({mlp_out->numel() / hidden_size_, hidden_size_});
        auto scan_first = scan_all->narrow({{0, 0, 1}, {1, 0, 4}});
        auto scan_last = scan_all->narrow({{0, scan_all->size(0) - 1, 1}, {1, 0, 4}});
        std::cerr << "[Qwen4 layer " << layer_idx_ << " mlp_out first] " << scan_first << std::endl;
        std::cerr << "[Qwen4 layer " << layer_idx_ << " mlp_out last] " << scan_last << std::endl;
    }

    if (false && layer_idx_ == 1) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4MoeLayer1] mlp_out first8:";
        }
        auto debug_mlp_out = mlp_out->view({mlp_out->numel() / hidden_size_, hidden_size_});
        auto debug_mlp_out_slice = debug_mlp_out->narrow({{0, 0, 1}, {1, 0, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << debug_mlp_out_slice << std::endl;
        }
    }

    return std::make_tuple(hyper_states, mlp_out, mlp_injection);
}

} // namespace infinilm::models::qwen4_moe
