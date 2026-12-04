/**
 * gemma4_unified（复合多模态，encoder-free）— S3 文本数值打通实现。
 *
 * 依据：
 *  - 设计文档《工作笔记/gemma4_unified骨架设计与实施计划_v1.md》
 *  - 参考范式：csrc/models/qwen3_vl（复合顶层）、text_causal_lm.hpp（logits 收集/softcap 位置）
 *  - 权重键名与形状事实：/data/experiments/out/tiny/e1_report.{md,json}（E1 实测）
 *
 * S3 数值语义（HF v5.10.0 对齐）：
 *  - forward：model（文本）→ lm_head；packed prefill 时按 TextCausalLM 相同做法取末 token；
 *  - softcap：logits = cap·tanh(logits/cap)，tanh 使用本队为 InfiniOps 补充的 metax Tanh 算子（R9，对齐 torch.tanh）；
 *  - reset_cache：逐层异构 KV（滑窗/全局两种几何），仅 STATIC backend。
 */
#include "gemma4_unified_for_conditional_generation.hpp"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/device.hpp"
#include "runtime/runtime.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_unified_model.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// HF 复合 config 的子配置（text/vision/audio）可能不携带 dtype，
// 或携带 null（tiny 的 vision_config 即 "dtype": null）——均视为缺失，
// 用根级 dtype 下沉（框架 ModelConfig::get_dtype 要求非空字符串）。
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

// 读取 text_config 里某一层的网络几何（与 Gemma4Attention 构造解析保持同一规则）。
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

    // head_dim：HF gemma4 配置通常自带；缺失时按 hidden/heads 推导（与 HF 约定一致）。
    if (!json.contains("head_dim")) {
        json["head_dim"] = model_config->get<size_t>("hidden_size") / model_config->get<size_t>("num_attention_heads");
    }

    // 框架通用校验（validate_dense_construction_metadata）要求顶层 rope_theta。
    // gemma4 的 rope 参数是嵌套结构（rope_parameters.{sliding_attention,full_attention}），
    // 这里顶层化滑窗层默认值（θ=1e4，标准 rope）；全局层的 proportional 参数
    // 由模型内自定义 RoPE 直接读取 rope_parameters，不经过框架默认路径。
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

    // attention_k_eq_v 场景下全局层 KV 头数单独配置；缺失时退化为 num_key_value_heads。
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

    // dtype 解析顺序（对 HF 各版本保存出的 config 形态都成立）：
    //   1) text_config 自带非空 dtype 则保留，否则用根级 dtype 下沉；
    //   2) 根级 torch_dtype 缺失/null 时按 dtype → text_config.dtype 依次回落；
    //   3) vision/audio 的 dtype 以最终根级值为准下沉（tiny 的 vision_config 是 "dtype": null）。
    // 注：框架 ModelConfig::get_dtype 优先读 "dtype" 键——若该键为 null 会直接报类型错误，
    // 所以在最终化之前把根级的 null dtype 清掉，保证 torch_dtype 回落路径可用。
    inherit_dtype_from_root(root["text_config"], root);

    // 子文本配置走与独立文本模型一致的规范化/校验。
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

        // 最终 softcap（HF final_logit_softcapping；gemma4 为 30）。
        // 与 HF 一致的语义：字段缺失/null → 不做 softcap（softcap_<=0 表示关闭）。
        softcap_ = 0.0;
        if (text.contains("final_logit_softcapping") && !text["final_logit_softcapping"].is_null()) {
            softcap_ = text["final_logit_softcapping"].get<double>();
            if (!(softcap_ > 0.0)) {
                throw std::invalid_argument(
                    "gemma4_unified final_logit_softcapping must be positive when present");
            }
        }

        // S3 权重树：model.* 整个子树 + lm_head（tied；checkpoint 无该张量，
        // python 加载器在 tie_word_embeddings 时用 embed_tokens 填充——
        // 依赖 modeling_utils.py 的 tie 键名特例，见操作卡 Step 2）。
        //
        // softcap 精度说明（2026-12-02 bf16 判分实测）：
        // gemma4 恒有 final softcap（30·tanh(x/30)）。早期 C550 无 tanh 单算子时只能用
        // σ 组合式（2cap·σ(2x/cap)−cap），该组合式在 bf16 下存在灾难性抵消
        // （σ≈0.5 处 bf16 步长 2^-9，乘 2cap=60 后成 ~0.117 台阶，logits 被打平）。
        // 最终修复：为 InfiniOps 补充 metax Tanh 内核（R9；内部 fp32 计算、按 dtype 输出），
        // forward 末尾按 logits/cap → Tanh → ×cap 算子链执行（见 forward 内注释）。
        // （注：lm_head 的 bf16×bf16→f32 混精 GEMM 不被 mcblas 支持——实测报错
        //  "combination of the parameters Atype, Btype and Ctype is not supported"，
        //  故不用 prepare_lm_head_output_dtype 路线，lm_head 保持模型 dtype。）
        model_ = this->bind_child(
            "model",
            std::make_shared<Gemma4UnifiedModel>(runtime, model_config, rank, attention_backend, ep_config));
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, vocab_size, false, dtype));

        // packed prefill 末 token gather 用的 int32 位移常量（-1），与 TextCausalLM 相同做法。
        int32_t shift_value = -1;
        auto shift_host = Tensor::from_blob(&shift_value, {1}, infinilm::runtime::DataType::kInt32,
                                            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);
        // H2D 拷贝在设备异步完成；宿主 shift_value 离开作用域前必须完成传输。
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

    // packed prefill 末 token gather（与 TextCausalLM 一致；decode 步 seq=1 不 gather）。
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
        // HF final_logit_softcapping=None：不做 softcap（S3 token 判分的单调等价性验证用）。
        return {logits, hidden_states};
    }

    // 最终 softcap：cap·tanh(x/cap)，与 HF 的算子链（logits/cap → tanh → ×cap）逐算子对应。
    // Tanh 使用本队为 InfiniOps 补充的 metax 内核（R9 修复；对齐 torch.tanh 语义：
    // 内部 fp32 计算、按张量 dtype 输出）。此前的 σ 组合式在 bf16 下有 ~0.117 台阶的
    // 量化问题（R9 历史见施工图 §12.16），已被本算子链取代。
    const auto device_type = runtime.device().type();
    const auto fill_config = infini::ops::Fill::DefaultConfig(device_type);
    const auto mul_config = infini::ops::Mul::DefaultConfig(device_type);
    // P1-C：两个 softcap 缩放常量按形状缓存。decode（含 gather 后的 prefill 末 token 路径）
    // 形状固定 [1, num_requests, vocab] → 只 Fill 一次，之后每步只发 Mul；数值位级不变。
    if (!softcap_scale_inv_ || softcap_scale_inv_->shape() != logits->shape()
        || softcap_scale_inv_->dtype() != logits->dtype()) {
        softcap_scale_inv_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
        softcap_scale_ = Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, fill_config, softcap_scale_inv_, 1.0 / softcap_, softcap_scale_inv_);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, fill_config, softcap_scale_, softcap_, softcap_scale_);
    }
    auto scaled = Tensor::empty(runtime, logits->shape(), logits->dtype());
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, logits, softcap_scale_inv_, scaled);
    INFINILM_TRACE_OP(Mul, scaled);

    auto tanh_out = Tensor::empty(runtime, scaled->shape(), scaled->dtype());
    infinilm::execution::submit<infini::ops::Tanh>(
        runtime, infini::ops::Tanh::DefaultConfig(device_type), scaled, tanh_out);
    INFINILM_TRACE_OP(Tanh, tanh_out);

    auto capped = Tensor::empty(runtime, tanh_out->shape(), tanh_out->dtype());
    infinilm::execution::submit<infini::ops::Mul>(runtime, mul_config, tanh_out, softcap_scale_, capped);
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

    // 逐层异构 KV：滑窗层 (head_dim, num_key_value_heads)；
    //              全局层 (global_head_dim, num_global_key_value_heads)。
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

// 子配置（text）的 config-only 处理器（与 qwen3_vl 的 qwen3_vl_text 模式一致）。
const bool g_gemma4_unified_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_unified_text",
        infinilm::models::gemma4_unified::create_gemma4_unified_text_model_config);
    return true;
}();
} // namespace
