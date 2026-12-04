#include "gemma4_unified_model.hpp"

#include <cstdint>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../global_state/forward_context.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_embedding_projection.hpp"
#include "gemma4_unified_text.hpp"
#include "gemma4_unified_vision_embedder.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

// ---------- 宿主侧元数据读取（S5 音频占位符定位）----------
// 仅用于读取索引/计数类元数据（token id、有效帧掩码），不涉及任何张量数值计算，
// 不构成 operator-level CPU fallback。框架既有先例：
//   * csrc/engine/infer_engine.cpp `max_length_from_offsets` / `first_sequence_length`：
//     每个 prefill 在宿主读 offsets/lengths 的整数来算序列长度；
//   * csrc/models/ernie4_5_vl/ernie4_5_model.cpp `apply_image_embeddings`：模型 forward 内把
//     image_bound / input_offsets 拷回宿主扫描，并在模型内构造 visual_token_ranges。
infinilm::runtime::Tensor to_host_contiguous(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &tensor,
                                             const char *what) {
    auto host = tensor->device().type() == infinilm::runtime::Device::Type::kCpu
                  ? tensor
                  : tensor->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    if (!host->is_contiguous()) {
        throw std::invalid_argument(std::string("gemma4_unified: ") + what + " must be contiguous");
    }
    return host;
}

std::vector<int64_t> read_int64_metadata(infinilm::runtime::Runtime &runtime,
                                         const infinilm::runtime::Tensor &tensor,
                                         const char *what) {
    auto host = to_host_contiguous(runtime, tensor, what);
    const size_t n = host->numel();
    std::vector<int64_t> out(n);
    if (host->dtype() == infinilm::runtime::DataType::kInt64) {
        const auto *p = reinterpret_cast<const int64_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = p[i];
        }
    } else if (host->dtype() == infinilm::runtime::DataType::kInt32) {
        const auto *p = reinterpret_cast<const int32_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            out[i] = static_cast<int64_t>(p[i]);
        }
    } else {
        throw std::invalid_argument(std::string("gemma4_unified: ") + what + " must be int32/int64");
    }
    return out;
}

// 统计有效帧数（input_features_mask 校验用）。pybind 侧无 BOOL dtype，
// 约定 uint8/int8/int32/int64，值非 0 即有效（True）。
size_t count_mask_true(infinilm::runtime::Runtime &runtime,
                       const infinilm::runtime::Tensor &tensor,
                       const char *what) {
    auto host = to_host_contiguous(runtime, tensor, what);
    const size_t n = host->numel();
    size_t count = 0;
    if (host->dtype() == infinilm::runtime::DataType::kUInt8) {
        const auto *p = reinterpret_cast<const uint8_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            count += (p[i] != 0) ? 1 : 0;
        }
    } else if (host->dtype() == infinilm::runtime::DataType::kInt8) {
        const auto *p = reinterpret_cast<const int8_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            count += (p[i] != 0) ? 1 : 0;
        }
    } else if (host->dtype() == infinilm::runtime::DataType::kInt32) {
        const auto *p = reinterpret_cast<const int32_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            count += (p[i] != 0) ? 1 : 0;
        }
    } else if (host->dtype() == infinilm::runtime::DataType::kInt64) {
        const auto *p = reinterpret_cast<const int64_t *>(host->data());
        for (size_t i = 0; i < n; ++i) {
            count += (p[i] != 0) ? 1 : 0;
        }
    } else {
        throw std::invalid_argument(std::string("gemma4_unified: ") + what + " has unsupported dtype");
    }
    return count;
}

// S5：音频占位符 run 定位。
// 语义与 HF Gemma4UnifiedModel.get_placeholder_mask 同源：音频占位位置 = input_ids ==
// audio_token_id，音频特征按序列顺序散射（HF masked_scatter）。这里在宿主侧扫描连续 run 的
// [start, end) 边界，仅作设备端 narrow/copy_from 的循环控制（非张量计算）。
// 多模态 prefill 为 batch=1（台账 L2），input_ids 按 [1, S] 行主序扫描。
std::vector<std::pair<size_t, size_t>> find_audio_placeholder_runs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids,
    int64_t audio_token_id) {
    const std::vector<int64_t> ids = read_int64_metadata(runtime, input_ids, "input_ids (audio placeholder scan)");
    std::vector<std::pair<size_t, size_t>> runs;
    bool in_run = false;
    size_t run_start = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool is_audio = ids[i] == audio_token_id;
        if (is_audio && !in_run) {
            run_start = i;
            in_run = true;
        } else if (!is_audio && in_run) {
            runs.emplace_back(run_start, i);
            in_run = false;
        }
    }
    if (in_run) {
        runs.emplace_back(run_start, ids.size());
    }
    return runs;
}

} // namespace

Gemma4UnifiedModel::Gemma4UnifiedModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        auto &root = model_config->get_config_json();
        if (!root.contains("text_config") || !root["text_config"].is_object()) {
            throw std::invalid_argument("gemma4_unified model requires a text_config object");
        }
        // S5：音频占位符 token id（HF Gemma4UnifiedConfig.audio_token_id，v5.10.0 dataclass
        // 默认 258881；config.json 未序列化该键或为 null 时按 HF 默认值执行——
        // configuration_gemma4_unified.py: audio_token_id: int | None = 258_881）。
        if (root.contains("audio_token_id") && !root["audio_token_id"].is_null()) {
            audio_token_id_ = root["audio_token_id"].get<int64_t>();
        }
        if (audio_token_id_ < 0) {
            throw std::invalid_argument("gemma4_unified audio_token_id must be non-negative");
        }
        auto text_config = std::make_shared<infinilm::config::ModelConfig>(root["text_config"]);
        const auto &dtype{model_config->get_dtype()};
        const size_t text_hidden = text_config->get<size_t>("hidden_size");

        language_model_ = this->bind_child(
            "language_model",
            std::make_shared<Gemma4TextModel>(runtime, text_config, rank, attention_backend, ep_config));

        // 多模态 embedder 只在第一 PP 阶段构造（与 embed_tokens 同侧）。
        // checkpoint 的父名事实（E1 实测）：
        //   model.vision_embedder.*（patch 塔）
        //   model.embed_vision.embedding_projection.weight（投影，仅 vision）
        //   model.embed_audio.embedding_projection.weight（投影，仅 audio；tiny 无 audio_config → 不绑定）
        if (rank.pp_stage == 0) {
            if (root.contains("vision_config") && root["vision_config"].is_object()) {
                auto vision_config = std::make_shared<infinilm::config::ModelConfig>(root["vision_config"]);
                vision_embedder_ = this->bind_child(
                    "vision_embedder",
                    std::make_shared<Gemma4VisionPatchTower>(runtime, vision_config, rank));
                const size_t proj_in = vision_config->get_or<size_t>(
                    "output_proj_dims", vision_config->get<size_t>("mm_embed_dim"));
                const double vision_norm_eps = vision_config->get<double>("rms_norm_eps");
                embed_vision_ = this->bind_child(
                    "embed_vision",
                    std::make_shared<Gemma4EmbeddingProjection>(
                        runtime, proj_in, text_hidden, vision_norm_eps, dtype));
            }
            if (root.contains("audio_config") && root["audio_config"].is_object()) {
                auto audio_config = std::make_shared<infinilm::config::ModelConfig>(root["audio_config"]);
                // audio_config 里 output_proj_dims 是 HF 的属性（=audio_embed_dim），不一定序列化。
                const size_t proj_in = audio_config->get_or<size_t>(
                    "output_proj_dims", audio_config->get<size_t>("audio_embed_dim"));
                const double audio_norm_eps = audio_config->get<double>("rms_norm_eps");
                embed_audio_ = this->bind_child(
                    "embed_audio",
                    std::make_shared<Gemma4EmbeddingProjection>(
                        runtime, proj_in, text_hidden, audio_norm_eps, dtype));
            }
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    const bool has_vision = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audio = input.input_features.has_value() && !input.input_features->empty();
    if (!has_vision && !has_audio) {
        // 纯文本链路（S3 语义，未变）。
        return language_model_->forward(input, forward_context);
    }
    if (runtime.isGraphRecording()) {
        // 与 minicpmv 等既有先例一致：动态多模态元数据不参与图记录。
        throw std::invalid_argument(
            "gemma4_unified multimodal forward is not recording-qualified; use an eager Runtime");
    }
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("gemma4_unified multimodal forward requires input_ids and position_ids");
    }

    // ---- 输入契约预检：视觉（S4-2，逻辑未变）----
    if (has_vision) {
        if (!vision_embedder_ || !embed_vision_) {
            throw std::logic_error(
                "gemma4_unified vision path requires model.vision_embedder / model.embed_vision");
        }
        if (!input.image_position_ids.has_value() || !input.visual_token_ranges.has_value()) {
            throw std::invalid_argument(
                "gemma4_unified vision forward requires image_position_ids and visual_token_ranges");
        }
        const auto &pixels = input.pixel_values.value();
        const auto &positions = input.image_position_ids.value();
        const auto &ranges = input.visual_token_ranges.value();
        if (pixels.size() != positions.size() || ranges.size() != 2 * pixels.size()) {
            throw std::invalid_argument(
                "gemma4_unified vision forward requires one image_position_ids entry and one [start,end) "
                "range pair per pixel_values entry");
        }
    }

    // ---- 输入契约预检：音频（S5）----
    // 约定（S5 施工方案 D-2/D-4）：每条 input_features 为**已按 mask 剥离**的有效帧 [rows, 640]
    // （剔除 padding 帧属输入预处理；RMSNorm/Linear 逐帧运算，先剥离后投影与 HF 先投影后剥离
    // 对有效帧逐位等价）。input_features_mask 可选，提供时校验有效帧数与行数一致。
    if (has_audio) {
        if (!embed_audio_) {
            throw std::logic_error(
                "gemma4_unified audio path requires model.embed_audio (checkpoint lacks audio_config)");
        }
        const auto &features = input.input_features.value();
        if (input.input_features_mask.has_value()
            && input.input_features_mask->size() != features.size()) {
            throw std::invalid_argument(
                "gemma4_unified input_features_mask count must match input_features count");
        }
        for (const auto &feature : features) {
            if (feature->ndim() != 2 || feature->size(1) != embed_audio_->in_dim()) {
                throw std::invalid_argument(
                    "gemma4_unified input_features entries must be [frames, in_dim] "
                    "(pre-stripped valid frames only)");
            }
        }
    }

    // ×√hidden 在散射之前完成（HF：ScaledEmbedding → masked_scatter，多模态特征本身不乘 embed_scale）。
    auto hidden = language_model_->embed_scaled(input.input_ids.value(), runtime); // [1, S, H]
    const size_t seq_len = hidden->size(1);
    auto embeds_2d = hidden->squeeze(0); // [S, H]

    // ---- 视觉特征散射（S4-2，逻辑未变；先图后音，与 HF merge 顺序一致）----
    if (has_vision) {
        const auto &pixels = input.pixel_values.value();
        const auto &positions = input.image_position_ids.value();
        const auto &ranges = input.visual_token_ranges.value();
        for (size_t i = 0; i < pixels.size(); ++i) {
            const size_t start = ranges[2 * i];
            const size_t end = ranges[2 * i + 1];
            if (end < start || end > seq_len) {
                throw std::invalid_argument(
                    "gemma4_unified visual_token_ranges lie outside the query sequence");
            }
            const size_t span = end - start;
            if (span == 0) {
                continue;
            }
            auto features = vision_embedder_->forward(runtime, pixels[i], positions[i]); // [n, Dmm]
            auto projected = embed_vision_->forward(runtime, features);                  // [n, H]
            if (projected->size(0) < span) {
                throw std::runtime_error(
                    "gemma4_unified vision features are shorter than the placeholder span "
                    "(check processor expansion / visual_token_ranges)");
            }
            // HF masked_scatter 等价：把该图前 span 行特征写入 [start, end) 的占位 token 位
            // （padding patch 行位于末尾，直接裁掉）。
            auto destination = embeds_2d->narrow({{0, start, span}});
            destination->copy_from(runtime, projected->narrow({{0, 0, span}}));
        }
    }

    // ---- 音频特征散射（S5）----
    // 注意（防模板照抄型错误，S4-1 教训）：这里**不能**照视觉的"取前 span 行、余量静默裁掉"写法。
    // 视觉的 padding patch 行在末尾、裁剪是语义的一部分；音频没有"尾部多余行"，
    // 占位符跨度与特征行数必须严格相等（HF torch_compilable_check 等价）。
    if (has_audio) {
        if (input.input_ids.value()->numel() != seq_len) {
            throw std::invalid_argument(
                "gemma4_unified audio scatter requires input_ids numel == query seq_len "
                "(batch=1 prefill)");
        }
        const std::vector<std::pair<size_t, size_t>> audio_runs = find_audio_placeholder_runs(runtime, input.input_ids.value(), audio_token_id_);
        const auto &features = input.input_features.value();
        if (audio_runs.size() != features.size()) {
            throw std::invalid_argument(
                "gemma4_unified: audio placeholder run count (" + std::to_string(audio_runs.size())
                + ") != input_features count (" + std::to_string(features.size()) + ")");
        }
        for (size_t i = 0; i < features.size(); ++i) {
            const size_t start = audio_runs[i].first;
            const size_t end = audio_runs[i].second;
            const size_t span = end - start;
            if (span == 0 || end > seq_len) {
                throw std::invalid_argument(
                    "gemma4_unified audio placeholder span lies outside the query sequence");
            }
            if (features[i]->size(0) != span) {
                throw std::invalid_argument(
                    "gemma4_unified: audio feature rows (" + std::to_string(features[i]->size(0))
                    + ") != placeholder span (" + std::to_string(span)
                    + ") for audio " + std::to_string(i)
                    + " (pass pre-stripped valid frames only)");
            }
            if (input.input_features_mask.has_value()) {
                const size_t valid_frames = count_mask_true(
                    runtime, input.input_features_mask.value()[i], "input_features_mask");
                if (valid_frames != span) {
                    throw std::invalid_argument(
                        "gemma4_unified: input_features_mask valid frames ("
                        + std::to_string(valid_frames) + ") != placeholder span ("
                        + std::to_string(span) + ") for audio " + std::to_string(i));
                }
            }
            auto projected = embed_audio_->forward(runtime, features[i]); // [span, H]
            auto destination = embeds_2d->narrow({{0, start, span}});
            destination->copy_from(runtime, projected);
        }
    } else {
        // 防"占位符无特征"的静默错配：多模态分支里 input_ids 出现音频占位符却没有
        // input_features → 显式报错（HF 会把占位 id 换成 pad 嵌入而静默通过，我们不静默）。
        const std::vector<std::pair<size_t, size_t>> stray_runs = find_audio_placeholder_runs(runtime, input.input_ids.value(), audio_token_id_);
        if (!stray_runs.empty()) {
            throw std::invalid_argument(
                "gemma4_unified: input_ids contain audio placeholders but input_features is missing");
        }
    }

    return language_model_->forward_embeds(hidden, input.position_ids.value(), forward_context);
}

} // namespace infinilm::models::gemma4_unified
