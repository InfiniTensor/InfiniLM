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

// ---------- host-side metadata reads (S5 audio placeholder location) ----------
// Only index/count metadata is read (token ids, valid-frame masks); no tensor
// numerics are computed here, so this does not constitute an operator-level
// CPU fallback. Existing framework precedents:
//   * csrc/engine/infer_engine.cpp `max_length_from_offsets` /
//     `first_sequence_length`: every prefill reads integer offsets/lengths on
//     the host to compute sequence lengths;
//   * csrc/models/ernie4_5_vl/ernie4_5_model.cpp `apply_image_embeddings`:
//     the model forward copies image_bound / input_offsets back to the host
//     for scanning and builds visual_token_ranges inside the model.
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

// Count valid frames (used to validate input_features_mask). The pybind layer
// has no BOOL dtype, so the convention is uint8/int8/int32/int64 with any
// nonzero value meaning valid (True).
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

// S5: audio placeholder run location.
// Semantics match HF Gemma4UnifiedModel.get_placeholder_mask: audio
// placeholder positions are input_ids == audio_token_id, and the audio
// features are scattered in sequence order (HF masked_scatter). The
// contiguous [start, end) run boundaries are scanned on the host purely as
// loop control for device-side narrow/copy_from (not tensor computation).
// Multimodal prefill is batch=1 (ledger L2), and input_ids are scanned in
// [1, S] row-major order.
std::vector<std::pair<size_t, size_t>> find_placeholder_runs(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_ids,
    int64_t token_id,
    const char *what) {
    const std::vector<int64_t> ids = read_int64_metadata(runtime, input_ids, what);
    std::vector<std::pair<size_t, size_t>> runs;
    bool in_run = false;
    size_t run_start = 0;
    for (size_t i = 0; i < ids.size(); ++i) {
        const bool is_audio = ids[i] == token_id;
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
        // S5: audio placeholder token id (HF Gemma4UnifiedConfig.audio_token_id,
        // default 258881 in the v5.10.0 dataclass; when config.json does not
        // serialize the key or it is null, the HF default applies -
        // configuration_gemma4_unified.py: audio_token_id: int | None = 258_881).
        if (root.contains("audio_token_id") && !root["audio_token_id"].is_null()) {
            audio_token_id_ = root["audio_token_id"].get<int64_t>();
        }
        if (audio_token_id_ < 0) {
            throw std::invalid_argument("gemma4_unified audio_token_id must be non-negative");
        }
        // Image placeholder token id (HF Gemma4UnifiedConfig.image_token_id,
        // default 258880); used only by the stray-placeholder guards.
        if (root.contains("image_token_id") && !root["image_token_id"].is_null()) {
            image_token_id_ = root["image_token_id"].get<int64_t>();
        }
        if (image_token_id_ < 0) {
            throw std::invalid_argument("gemma4_unified image_token_id must be non-negative");
        }
        auto text_config = std::make_shared<infinilm::config::ModelConfig>(root["text_config"]);
        const auto &dtype{model_config->get_dtype()};
        const size_t text_hidden = text_config->get<size_t>("hidden_size");

        language_model_ = this->bind_child(
            "language_model",
            std::make_shared<Gemma4TextModel>(runtime, text_config, rank, attention_backend, ep_config));

        // Multimodal embedders are constructed only on PP stage 0 (the same
        // side as embed_tokens). Checkpoint parent-name facts (measured in
        // E1):
        //   model.vision_embedder.* (patch tower)
        //   model.embed_vision.embedding_projection.weight (projection,
        //     vision only)
        //   model.embed_audio.embedding_projection.weight (projection, audio
        //     only; tiny has no audio_config, so it is not bound)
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
                // In audio_config, output_proj_dims is an HF attribute
                // (= audio_embed_dim) and is not necessarily serialized.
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
        // Pure text path. Adversarial-review hardening (2026-12-13): explicit
        // failure when the ids carry media placeholders but the corresponding
        // tensors are absent (HF substitutes pad embeddings here; this model
        // refuses to silently diverge from the requested input).
        // Decode steps feed the single sampled token: a sampled media id is a
        // legal vocabulary token there and must decode normally (the guard is
        // a prefill input-contract check).
        if (input.input_ids.has_value() && input.input_ids.value()->numel() > 1) {
            const auto image_runs = find_placeholder_runs(
                runtime, input.input_ids.value(), image_token_id_,
                "input_ids (image placeholder scan)");
            if (!image_runs.empty()) {
                throw std::invalid_argument(
                    "gemma4_unified: input_ids contain image placeholders but pixel_values is missing");
            }
            const auto audio_runs = find_placeholder_runs(
                runtime, input.input_ids.value(), audio_token_id_,
                "input_ids (audio placeholder scan)");
            if (!audio_runs.empty()) {
                throw std::invalid_argument(
                    "gemma4_unified: input_ids contain audio placeholders but input_features is missing");
            }
        }
        return language_model_->forward(input, forward_context);
    }
    if (runtime.isGraphRecording()) {
        // Same as the existing minicpmv precedent: dynamic multimodal
        // metadata does not participate in graph recording.
        throw std::invalid_argument(
            "gemma4_unified multimodal forward is not recording-qualified; use an eager Runtime");
    }
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("gemma4_unified multimodal forward requires input_ids and position_ids");
    }

    // ---- input contract pre-checks: vision (S4-2, logic unchanged) ----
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

    // ---- input contract pre-checks: audio (S5) ----
    // Contract (S5 design D-2/D-4): each input_features entry carries the
    // valid frames [rows, 640] already stripped by the mask (removing padding
    // frames is input preprocessing; RMSNorm/Linear operate per frame, so
    // stripping before projection is bit-identical to the HF project-then-
    // strip path for the valid frames). input_features_mask is optional; when
    // provided, the valid-frame count is checked against the row count.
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

    // The sqrt(hidden) scale is applied before scattering (HF:
    // ScaledEmbedding -> masked_scatter; the multimodal features themselves
    // are not multiplied by embed_scale).
    auto hidden = language_model_->embed_scaled(input.input_ids.value(), runtime); // [1, S, H]
    const size_t seq_len = hidden->size(1);
    auto embeds_2d = hidden->squeeze(0); // [S, H]

    // ---- vision feature scatter (S4-2, logic unchanged; images before
    // audio, matching the HF merge order) ----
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
            // HF masked_scatter equivalent: write the first span rows of this
            // image's features into the [start, end) placeholder slots (the
            // padding patch rows sit at the tail and are simply cropped).
            auto destination = embeds_2d->narrow({{0, start, span}});
            destination->copy_from(runtime, projected->narrow({{0, 0, span}}));
        }
    }

    // ---- audio feature scatter (S5) ----
    // Note (guard against template-copy mistakes, S4-1 lesson): this must NOT
    // copy the vision style of "take the first span rows and silently crop
    // the rest". Vision padding patches sit at the tail, so cropping is part
    // of the semantics; audio has no "trailing extra rows", so the
    // placeholder span and the feature row count must match exactly (the HF
    // torch_compilable_check equivalent).
    if (has_audio) {
        if (input.input_ids.value()->numel() != seq_len) {
            throw std::invalid_argument(
                "gemma4_unified audio scatter requires input_ids numel == query seq_len "
                "(batch=1 prefill)");
        }
        const std::vector<std::pair<size_t, size_t>> audio_runs = find_placeholder_runs(
            runtime, input.input_ids.value(), audio_token_id_,
            "input_ids (audio placeholder scan)");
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
        // Guard against the silent mismatch of "placeholders without
        // features": in the multimodal branch, input_ids containing audio
        // placeholders while input_features is absent fails explicitly (HF
        // silently substitutes pad embeddings for the placeholder ids; we do
        // not stay silent).
        const std::vector<std::pair<size_t, size_t>> stray_runs = find_placeholder_runs(
            runtime, input.input_ids.value(), audio_token_id_,
            "input_ids (audio placeholder scan)");
        if (!stray_runs.empty()) {
            throw std::invalid_argument(
                "gemma4_unified: input_ids contain audio placeholders but input_features is missing");
        }
    }

    // Mirror guard for the image side: audio-only requests that still carry
    // image placeholders fail explicitly.
    if (!has_vision) {
        const auto image_stray_runs = find_placeholder_runs(
            runtime, input.input_ids.value(), image_token_id_,
            "input_ids (image placeholder scan)");
        if (!image_stray_runs.empty()) {
            throw std::invalid_argument(
                "gemma4_unified: input_ids contain image placeholders but pixel_values is missing");
        }
    }

    return language_model_->forward_embeds(hidden, input.position_ids.value(), forward_context);
}

} // namespace infinilm::models::gemma4_unified
