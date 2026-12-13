/**
 * gemma4_unified (composite multimodal, encoder-free) - S3 text numerics
 * bring-up implementation.
 *
 * References:
 *  - Design doc: the gemma4_unified skeleton design and implementation plan v1
 *    (team working notes);
 *  - Reference patterns: csrc/models/qwen3_vl (composite top level) and
 *    text_causal_lm.hpp (logits collection / softcap placement);
 *  - Weight-key and shape facts: /data/experiments/out/tiny/e1_report.{md,json}
 *    (measured in E1).
 *
 * S3 numeric semantics (aligned with HF v5.10.0):
 *  - forward: model (text) -> lm_head; packed prefill gathers the last token
 *    the same way as TextCausalLM;
 *  - softcap: logits = cap*tanh(logits/cap); tanh uses the dedicated Tanh op
 *    (the R9 metax kernel, or any profile-provided implementation), falling
 *    back to tanh(x)=2*sigmoid(2x)-1 only when the build profile has no tanh
 *    (explicit one-time warning; see gemma4_unified_fused_ops.hpp);
 *  - reset_cache: per-layer heterogeneous KV (sliding/global geometries),
 *    STATIC backend only.
 */
#include "gemma4_unified_for_conditional_generation.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/device.hpp"
#include "runtime/runtime.hpp"

#include <base/add.h>
#include <base/fill.h>
#include <base/mul.h>
#include <base/sigmoid.h>

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_unified_fused_ops.hpp"
#include "gemma4_unified_model.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// HF composite-config sub-configs (text/vision/audio) may omit dtype or carry
// null (tiny's vision_config has "dtype": null) - both are treated as absent
// and filled from the root dtype (the framework ModelConfig::get_dtype
// requires a non-empty string).
void inherit_dtype_from_root(nlohmann::json &sub, const nlohmann::json &root) {
    if (sub.is_null() || !sub.is_object()) {
        return;
    }
    if (sub.contains("dtype") && !sub["dtype"].is_null()) {
        return;
    }
    if (root.contains("torch_dtype") && !root["torch_dtype"].is_null()) {
        sub["dtype"] = root["torch_dtype"];
    } else if (root.contains("dtype") && !root["dtype"].is_null()) {
        sub["dtype"] = root["dtype"];
    }
}

// Read the per-layer geometry from text_config (the same rules as the
// Gemma4Attention constructor).
struct LayerGeometry {
    size_t head_dim;
    size_t num_kv_heads;
};

LayerGeometry layer_geometry(const infinilm::config::ModelConfig &text_config,
                             const std::string &layer_type) {
    const size_t head_dim = text_config.get<size_t>("head_dim");
    if (layer_type == "sliding_attention") {
        return {head_dim, text_config.get<size_t>("num_key_value_heads")};
    }
    if (layer_type != "full_attention") {
        throw std::invalid_argument("gemma4_unified unsupported layer type: " + layer_type);
    }
    return {text_config.get_or<size_t>("global_head_dim", head_dim),
            text_config.get_or<size_t>("num_global_key_value_heads",
                                       text_config.get<size_t>("num_key_value_heads"))};
}

} // namespace

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("gemma4_unified text configuration is required");
    }
    const std::string type = model_config->get<std::string>("model_type");
    if (type != "gemma4_unified_text") {
        throw std::runtime_error(
            "create_gemma4_unified_text_model_config: model_type is not gemma4_unified_text");
    }

    auto &json = model_config->get_config_json();

    // head_dim: usually present in the HF gemma4 config; when absent it is
    // derived as hidden/heads (matching the HF convention).
    if (!json.contains("head_dim")) {
        json["head_dim"] = model_config->get<size_t>("hidden_size") / model_config->get<size_t>("num_attention_heads");
    }

    // The framework's generic validation
    // (validate_dense_construction_metadata) requires a top-level rope_theta.
    // gemma4's rope parameters are nested
    // (rope_parameters.{sliding_attention,full_attention}); the sliding-layer
    // default (theta=1e4, standard rope) is promoted to the top level here.
    // The global-layer proportional parameters are read from rope_parameters
    // directly by the in-model custom RoPE, bypassing the framework default
    // path.
    if (!json.contains("rope_theta")) {
        double theta = 10000.0;
        if (json.contains("rope_parameters") && json["rope_parameters"].is_object()) {
            const auto &rp = json["rope_parameters"];
            if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()
                && rp["sliding_attention"].contains("rope_theta")) {
                theta = rp["sliding_attention"]["rope_theta"].get<double>();
            }
        }
        json["rope_theta"] = theta;
    }

    // With attention_k_eq_v, the global-layer KV head count is configured
    // separately; when absent it falls back to num_key_value_heads.
    if (!json.contains("num_global_key_value_heads")) {
        json["num_global_key_value_heads"] = model_config->get<size_t>("num_key_value_heads");
    }

    models::validate_dense_construction_metadata(model_config, "Gemma4Unified text");
    return model_config;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("gemma4_unified configuration is required");
    }
    const std::string &model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4_unified") {
        throw std::runtime_error(
            "create_gemma4_unified_model_config: model_type is not gemma4_unified");
    }

    nlohmann::json &root = model_config->get_config_json();
    if (!root.contains("text_config") || !root["text_config"].is_object()) {
        throw std::invalid_argument("gemma4_unified requires a text_config object");
    }

    // dtype resolution order (holds for config shapes written by all HF
    // versions):
    //   1) keep a non-empty text_config dtype, otherwise inherit the root
    //      dtype;
    //   2) when the root torch_dtype is missing/null, fall back to dtype then
    //      text_config.dtype in order;
    //   3) propagate the final root value into vision/audio dtype (tiny has
    //      "dtype": null in vision_config).
    // Note: the framework ModelConfig::get_dtype reads the "dtype" key first -
    // a null value there is a type error, so the root null dtype is erased
    // before finalization to keep the torch_dtype fallback path usable.
    inherit_dtype_from_root(root["text_config"], root);

    // The text sub-config goes through the same normalization/validation as
    // the standalone text model.
    auto text_config = std::make_shared<infinilm::config::ModelConfig>(root["text_config"]);
    create_gemma4_unified_text_model_config(text_config);
    root["text_config"] = text_config->get_config_json();

    if (root.contains("dtype") && root["dtype"].is_null()) {
        root.erase("dtype");
    }
    if (!root.contains("torch_dtype") || root["torch_dtype"].is_null()) {
        if (root.contains("dtype")) {
            root["torch_dtype"] = root["dtype"];
        } else if (root["text_config"].contains("dtype") && !root["text_config"]["dtype"].is_null()) {
            root["torch_dtype"] = root["text_config"]["dtype"];
        }
    }
    if (root.contains("vision_config")) {
        inherit_dtype_from_root(root["vision_config"], root);
    }
    if (root.contains("audio_config")) {
        inherit_dtype_from_root(root["audio_config"], root);
    }
    return model_config;
}

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank);
    model_config_ = model_config;
    try {
        const auto &json = model_config->get_config_json();
        const auto &text = json.at("text_config");
        if (!text.contains("num_hidden_layers") || !text.contains("layer_types")) {
            throw std::invalid_argument(
                "gemma4_unified text_config requires num_hidden_layers and layer_types");
        }
        const size_t hidden_size = text.at("hidden_size").get<size_t>();
        const size_t vocab_size = text.at("vocab_size").get<size_t>();
        const auto &dtype{model_config->get_dtype()};

        // Final softcap (HF final_logit_softcapping; 30 for gemma4).
        // HF semantics: a missing/null field disables the softcap; when the
        // field is present it must be > 0 (a serialized 0/negative value is
        // rejected instead of being silently treated as "disabled").
        softcap_ = 0.0;
        if (text.contains("final_logit_softcapping") && !text["final_logit_softcapping"].is_null()) {
            softcap_ = text["final_logit_softcapping"].get<double>();
            if (!(softcap_ > 0.0)) {
                throw std::invalid_argument(
                    "gemma4_unified final_logit_softcapping must be positive when present");
            }
        }

        // S3 weight tree: the whole model.* subtree plus lm_head (tied; the
        // checkpoint has no such tensor and the python loader fills it from
        // embed_tokens when tie_word_embeddings is set - relying on the tie
        // key special case in modeling_utils.py, see operation card Step 2).
        //
        // Softcap precision note (bf16 scoring measurement, 2026-12-02):
        // gemma4 always applies the final softcap (30*tanh(x/30)). In the
        // early C550 days, without a single tanh op, only the sigmoid
        // composition (2cap*sigmoid(2x/cap)-cap) was available, and it
        // suffers catastrophic cancellation in bf16 (at sigmoid ~0.5 the bf16
        // step is 2^-9, which times 2cap=60 becomes an ~0.117 staircase that
        // flattens the logits). Final fix: add a metax Tanh kernel to
        // InfiniOps (R9; fp32 internal math, output cast to the dtype), and
        // run the chain logits/cap -> Tanh -> x cap at the end of forward
        // (see the comments inside forward). P5: profiles without tanh
        // (e.g. the official pristine profiles) keep the sigmoid composition
        // as an explicit, warned fallback.
        // (Note: the mixed-precision bf16 x bf16 -> f32 GEMM for lm_head is
        // not supported by mcblas - the measured error is "combination of the
        // parameters Atype, Btype and Ctype is not supported" - so the
        // prepare_lm_head_output_dtype route is not used and lm_head stays in
        // the model dtype.)
        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4UnifiedModel>(runtime, model_config, rank, attention_backend, ep_config));
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, vocab_size, false, dtype));

        // int32 shift constant (-1) for the packed-prefill last-token
        // gather, the same approach as TextCausalLM.
        int32_t shift_value = -1;
        auto shift_host = Tensor::from_blob(&shift_value, {1}, infinilm::runtime::DataType::kInt32,
                                            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);
        // The H2D copy completes asynchronously on the device; the transfer
        // must finish before the host shift_value goes out of scope.
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!model_ || !lm_head_) {
        throw std::logic_error("gemma4_unified forward requires a constructed model");
    }
    auto hidden_states = model_->forward(input, forward_context);

    // Packed-prefill last-token gather (same as TextCausalLM; the decode step
    // with seq=1 does not gather).
    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow({{0, 1, num_requests}});
            auto last_token_positions = Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets, last_token_shift_, last_token_positions);
            INFINILM_TRACE_OP(Add, last_token_positions);
            auto packed_hidden = hidden_states->view(
                {hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions, packed_hidden, gathered_hidden);
            INFINILM_TRACE_OP(Embedding, gathered_hidden);
            lm_head_input = gathered_hidden->view({1, num_requests, hidden_states->size(2)});
        }
    }

    auto logits = lm_head_->forward(runtime, lm_head_input);

    if (softcap_ <= 0.0) {
        // HF final_logit_softcapping=None: no softcap (used for the monotone
        // equivalence check in S3 token scoring).
        return {logits, hidden_states};
    }

    // Final softcap: cap*tanh(x/cap), matching the HF op chain
    // (logits/cap -> tanh -> x cap). The reciprocal 1/cap is precomputed in
    // the model dtype (bf16 rounding of 1/30 is +0.342%), bounding the
    // deviation from HF's exact division by <= ~0.05 absolute logits at
    // |logits| <= 30 - below one bf16 ULP at that magnitude; the ops
    // profiles expose no Div op, so the multiply form is the portable
    // choice. The dedicated Tanh op (fp32
    // internal math, output cast to the tensor dtype; the R9 fix) is used
    // whenever the build profile provides it (INFINI_OPS_HAS_TANH plus a
    // live implementation for this device). Profiles without tanh fall back
    // to tanh(x) = 2*sigmoid(2x)-1 with a one-time explicit warning (the
    // earlier sigmoid composition had an ~0.117 bf16 staircase; that
    // disclosure-tagged trade-off is only taken where no tanh exists). If
    // even the fallback chain is unavailable the softcap fails explicitly.
    const auto device_type = runtime.device().type();
    const auto fill_config = infini::ops::Fill::DefaultConfig(device_type);
    const auto mul_config = infini::ops::Mul::DefaultConfig(device_type);
    // P1-C: the softcap constant tensors (1/cap, cap; plus 2 and -1 when the
    // tanh fallback is in use) are cached per shape. Decode (including the
    // post-gather prefill last-token path) has the fixed shape
    // [1, num_requests, vocab], so Fill runs once and every later step
    // issues only Mul/Add; numerics stay bit-identical.
    if (!softcap_scale_inv_ || softcap_scale_inv_->shape() != logits->shape()
        || softcap_scale_inv_->dtype() != logits->dtype()) {
        softcap_scale_inv_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
        softcap_scale_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, fill_config, softcap_scale_inv_, 1.0 / softcap_, softcap_scale_inv_);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, fill_config, softcap_scale_, softcap_, softcap_scale_);
        // The fallback constants are only materialized when the sigmoid tanh
        // fallback can actually run (tanh availability is constant per
        // process), so the default fused path issues exactly the same ops as
        // before this change.
        if (!gemma_tanh_enabled(runtime)) {
            softcap_two_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
            softcap_minus_one_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, fill_config, softcap_two_, 2.0, softcap_two_);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, fill_config, softcap_minus_one_, -1.0, softcap_minus_one_);
        }
    }
    auto scaled = Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, logits, softcap_scale_inv_, scaled);
    INFINILM_TRACE_OP(Mul, scaled);

    auto capped = Tensor::empty(runtime, logits->shape(), logits->dtype());
#if defined(INFINI_OPS_HAS_TANH)
    if (gemma_tanh_enabled(runtime)) {
        auto tanh_out = Tensor::empty(runtime, scaled->shape(), scaled->dtype());
        infinilm::execution::submit<infini::ops::Tanh>(
            runtime, infini::ops::Tanh::DefaultConfig(device_type), scaled, tanh_out);
        INFINILM_TRACE_OP(Tanh, tanh_out);
        infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, tanh_out, softcap_scale_, capped);
        INFINILM_TRACE_OP(Mul, capped);
        return {capped, hidden_states};
    }
#endif // defined(INFINI_OPS_HAS_TANH)

    // Portable tanh fallback: tanh(x) = 2*sigmoid(2x) - 1 (one-time warning;
    // see the softcap precision note in the constructor). The dependency
    // chain is probed first: when Sigmoid/Add/Mul are not usable on this
    // device the profile has no tanh support at all, and the softcap must
    // fail explicitly instead of silently degrading.
    if (!gemma_tanh_fallback_available(runtime)) {
        throw std::runtime_error(
            "gemma4_unified final logit softcap: this build profile has no tanh support "
            "(neither the Tanh op nor the sigmoid fallback chain is available for this device)");
    }
    static const bool fallback_warned = [] {
        std::fprintf(stderr,
                     "[gemma4_unified] WARNING: fused Tanh path disabled (portable override or profile without tanh); final logit softcap uses the "
                     "sigmoid fallback tanh(x)=2*sigmoid(2x)-1 (bf16 staircase up to ~0.12 on the "
                     "logits; disclosed trade-off)\n");
        return true;
    }();
    (void)fallback_warned;
    auto doubled = Tensor::empty(runtime, scaled->shape(), scaled->dtype());
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, scaled, softcap_two_, doubled);
    INFINILM_TRACE_OP(Mul, doubled);
    auto sigmoid_out = Tensor::empty(runtime, doubled->shape(), doubled->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(device_type), doubled, sigmoid_out);
    INFINILM_TRACE_OP(Sigmoid, sigmoid_out);
    auto sigmoid_twice = Tensor::empty(runtime, sigmoid_out->shape(), sigmoid_out->dtype());
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, sigmoid_out, softcap_two_, sigmoid_twice);
    INFINILM_TRACE_OP(Mul, sigmoid_twice);
    auto tanh_fallback = Tensor::empty(runtime, sigmoid_twice->shape(), sigmoid_twice->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(device_type), sigmoid_twice, softcap_minus_one_, tanh_fallback);
    INFINILM_TRACE_OP(Add, tanh_fallback);
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, tanh_fallback, softcap_scale_, capped);
    INFINILM_TRACE_OP(Mul, capped);

    return {capped, hidden_states};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (nullptr == cache_config) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "gemma4_unified currently supports the STATIC attention backend only");
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();

    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    if (nullptr == static_config) {
        throw std::invalid_argument(
            "gemma4_unified requires a StaticKVCacheConfig for the STATIC backend");
    }
    // Adversarial-review hardening (2026-12-13): with more than one cache row
    // the frame AttentionLayer fallback decodes several rows at once and the
    // sliding-window truncation (ledger P1-D / L1) cannot be expressed there;
    // sliding layers would silently attend the full history. Refuse
    // explicitly instead of degrading silently.
    if (static_config->max_batch_size() > 1) {
        throw std::invalid_argument(
            "gemma4_unified requires static-cache max_batch_size=1: batched multi-row decode "
            "cannot preserve the sliding-window truncation semantics");
    }

    const auto &json = model_config_->get_config_json();
    const auto &text = json.at("text_config");
    auto text_config = std::make_shared<infinilm::config::ModelConfig>(text);
    const auto layer_types = text_config->get<std::vector<std::string>>("layer_types");
    const size_t num_hidden_layers = text_config->get<size_t>("num_hidden_layers");
    if (layer_types.size() != num_hidden_layers) {
        throw std::invalid_argument(
            "gemma4_unified layer_types length must equal num_hidden_layers");
    }
    const size_t max_position_embeddings = text_config->get<size_t>("max_position_embeddings");
    const auto kv_dtype = model_config_->get_kv_cache_dtype();

    // Per-layer heterogeneous KV: sliding layers (head_dim,
    // num_key_value_heads); global layers (global_head_dim,
    // num_global_key_value_heads).
    const auto [local_layer_begin, local_layer_end] = parallel::Topology(static_cast<size_t>(rank.tp_size), rank.pp_size, rank.pp_stage)
                                                          .layer_range(num_hidden_layers);
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.assign(num_hidden_layers, Tensor{});
    try {
        for (size_t layer_idx = local_layer_begin; layer_idx < local_layer_end; ++layer_idx) {
            const auto geometry = layer_geometry(*text_config, layer_types[layer_idx]);
            kv_cache_vec[layer_idx] = cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank,
                geometry.head_dim, geometry.head_dim,
                geometry.num_kv_heads, geometry.num_kv_heads,
                max_position_embeddings, kv_dtype, *static_config);
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

} // namespace infinilm::models::gemma4_unified

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);

// Config-only handler for the text sub-config (same pattern as qwen3_vl's
// qwen3_vl_text).
const bool g_gemma4_unified_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_unified_text",
        infinilm::models::gemma4_unified::create_gemma4_unified_text_model_config);
    return true;
}();
} // namespace
