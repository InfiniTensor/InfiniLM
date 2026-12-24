#include "gemma4_for_causal_lm.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_moe.hpp"
#include "gemma4_vision.hpp"

#include "../../layers/embedding/embedding.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../models_registry.hpp"
#include "engine/distributed/communication_group.hpp"
#include "execution/submit.hpp"

#include <algorithm>
#include <array>
#include <base/tanh.h>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace infinilm::models::gemma4 {
namespace {

using layers::RMSNorm;
using layers::linear::ColumnParallelLinear;
using layers::linear::ReplicatedLinear;
using layers::linear::RowParallelLinear;
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;

template <class Operator, class... Args>
void run(Runtime &runtime, const Args &...args) {
    execution::submit<Operator>(runtime, device_only,
                                Operator::DefaultConfig(runtime.device().type()), args...);
}

Tensor add(Runtime &runtime, const Tensor &left, const Tensor &right) {
    auto output = Tensor::empty(runtime, left->shape(), left->dtype());
    run<infini::ops::Add>(runtime, left, right, output);
    return output;
}

Tensor multiply(Runtime &runtime, const Tensor &left, const Tensor &right) {
    auto output = Tensor::empty(runtime, left->shape(), left->dtype());
    run<infini::ops::Mul>(runtime, left, right, output);
    return output;
}

Tensor device_scalar(Runtime &runtime, DataType dtype, double factor) {
    auto scalar = Tensor::empty_parameter(runtime, {1}, dtype);
    run<infini::ops::Fill>(runtime, scalar, factor, scalar);
    return scalar;
}

Tensor gelu(Runtime &runtime, const Tensor &input) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    run<infini::ops::Gelu>(runtime, input, std::string{"tanh"}, output);
    return output;
}

template <class Op, class = void>
struct HasOperatorFactory : std::false_type {};

template <class Op>
struct HasOperatorFactory<Op, std::void_t<decltype(sizeof(infini::ops::detail::OperatorFactory<Op>))>>
    : std::true_type {};

template <class Op>
Tensor tanh_on_device(Runtime &runtime, const Tensor &input) {
    if constexpr (HasOperatorFactory<Op>::value) {
        auto output = Tensor::empty(runtime, input->shape(), input->dtype());
        run<Op>(runtime, input, output);
        return output;
    } else {
        throw std::runtime_error("Gemma 4 logit softcap requires the InfiniOps device Tanh provider");
    }
}

class FeedForward : public weights::ModelWeights {
public:
    FeedForward(Runtime &runtime, size_t hidden, size_t intermediate, DataType dtype,
                const engine::distributed::RankInfo &rank)
        : gate_(bind_child("gate_proj", std::make_shared<ColumnParallelLinear>(
                                            runtime, hidden, intermediate, false, dtype, rank.tp_rank, rank.tp_size))),
          up_(bind_child("up_proj", std::make_shared<ColumnParallelLinear>(
                                        runtime, hidden, intermediate, false, dtype, rank.tp_rank, rank.tp_size))),
          down_(bind_child("down_proj", std::make_shared<RowParallelLinear>(
                                            runtime, intermediate, hidden, false, dtype, rank.tp_rank, rank.tp_size, rank.comm))) {}

    Tensor forward(Runtime &runtime, Tensor input) const {
        auto gate = gelu(runtime, gate_->forward(runtime, input));
        auto up = up_->forward(runtime, input);
        auto activated = multiply(runtime, gate, up);
        return down_->forward(runtime, activated);
    }

private:
    std::shared_ptr<ColumnParallelLinear> gate_, up_;
    std::shared_ptr<RowParallelLinear> down_;
};

Tensor prepare_media_ids(Runtime &runtime, const Tensor &ids, size_t hidden, DataType dtype, size_t pad_id,
                         const std::vector<ProjectedMediaBlock> &blocks) {
    if (blocks.empty()) {
        return ids;
    }
    const size_t rows = ids->size(0);
    const size_t tokens = ids->size(1);
    std::vector<size_t> end_by_row(rows, 0);
    for (const auto &block : blocks) {
        if (!block.features || block.features->ndim() != 2 || block.features->size(1) != hidden
            || block.features->dtype() != dtype || !block.features->size(0)) {
            throw std::invalid_argument("Gemma 4 projected media must match dtype and non-empty [tokens, hidden] shape");
        }
        if (block.features->device() != runtime.device()) {
            throw std::invalid_argument("Gemma 4 projected media must be on the same device as the model");
        }
        if (block.row >= rows || block.start >= tokens || block.features->size(0) > tokens - block.start) {
            throw std::invalid_argument("Gemma 4 projected media lies outside the current input");
        }
        if (block.start < end_by_row[block.row]) {
            throw std::invalid_argument("Gemma 4 projected media blocks must not overlap");
        }
        end_by_row[block.row] = block.start + block.features->size(0);
    }
    auto adjusted = Tensor::empty(runtime, ids->shape(), ids->dtype());
    run<infini::ops::Copy>(runtime, ids, false, adjusted);
    for (const auto &block : blocks) {
        auto positions = adjusted->narrow({{0, block.row, 1}, {1, block.start, block.features->size(0)}});
        run<infini::ops::Fill>(runtime, positions, static_cast<double>(pad_id), positions);
    }
    return adjusted;
}

void inject_media(Runtime &runtime, const Tensor &embeddings, const std::vector<ProjectedMediaBlock> &blocks) {
    for (const auto &block : blocks) {
        auto destination = embeddings->narrow({{0, block.row, 1}, {1, block.start, block.features->size(0)}})->squeeze(0);
        destination->copy_from(runtime, block.features);
    }
}

} // namespace

class Gemma4TextModel::DecoderLayer : public weights::ModelWeights {
public:
    DecoderLayer(Runtime &runtime, const TextConfig &config, const LayerConfig &layer,
                 const Gemma4AttentionSpec &spec, DataType dtype, std::shared_ptr<const Gemma4AttentionRope> rope,
                 const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep_config)
        : hidden_size_(config.hidden_size) {
        const auto norm = [&](const char *name) {
            return bind_child(name, std::make_shared<RMSNorm>(runtime, config.hidden_size, config.rms_norm_eps, dtype));
        };
        input_norm_ = norm("input_layernorm");
        post_attention_norm_ = norm("post_attention_layernorm");
        pre_ffn_norm_ = norm("pre_feedforward_layernorm");
        post_ffn_norm_ = norm("post_feedforward_layernorm");
        attention_ = bind_child("self_attn", std::make_shared<Gemma4Attention>(runtime, spec, dtype, std::move(rope), rank));
        ffn_ = bind_child("mlp", std::make_shared<FeedForward>(runtime, config.hidden_size, layer.intermediate_size, dtype, rank));
        layer_scalar_ = bind_weight("layer_scalar", weights::Weight(runtime, {1}, dtype));
        if (config.moe) {
            router_ = bind_child("router", std::make_shared<Gemma4Router>(
                                               runtime, config.hidden_size, *config.moe, config.rms_norm_eps, dtype));
            experts_ = bind_child("experts", std::make_shared<Gemma4Experts>(
                                                 runtime, config.hidden_size, *config.moe, dtype, rank, ep_config));
            pre_ffn_norm_2_ = norm("pre_feedforward_layernorm_2");
            post_ffn_norm_1_ = norm("post_feedforward_layernorm_1");
            post_ffn_norm_2_ = norm("post_feedforward_layernorm_2");
        }
        if (config.ple_size) {
            ple_gate_ = bind_child("per_layer_input_gate",
                                   std::make_shared<ReplicatedLinear>(runtime, config.hidden_size, config.ple_size, false, dtype));
            ple_projection_ = bind_child("per_layer_projection",
                                         std::make_shared<ReplicatedLinear>(runtime, config.ple_size, config.hidden_size, false, dtype));
            ple_norm_ = norm("post_per_layer_input_norm");
        }
    }

    Tensor forward(const Tensor &input, const Tensor &positions, const Tensor &ple,
                   const Gemma4VisionMask &vision_mask,
                   global_state::ForwardContext &context) const {
        auto &runtime = context.require_runtime();
        auto attention = attention_->forward(input_norm_->forward(runtime, input), positions, context, vision_mask);
        auto hidden = add(runtime, input, post_attention_norm_->forward(runtime, attention));
        auto ffn = ffn_->forward(runtime, pre_ffn_norm_->forward(runtime, hidden));
        if (experts_) {
            if (context.attn_metadata.static_decode_recordable) {
                *context.attn_metadata.static_decode_recordable = false;
            }
            auto dense_out = post_ffn_norm_1_->forward(runtime, ffn);
            auto flat = hidden->view({hidden->size(0) * hidden->size(1), hidden_size_});
            auto [topk_weights, topk_ids] = router_->forward(runtime, flat);
            auto moe_in = pre_ffn_norm_2_->forward(runtime, flat);
            auto moe_out = experts_->forward(runtime, moe_in, topk_weights, topk_ids)->view(hidden->shape());
            ffn = add(runtime, dense_out, post_ffn_norm_2_->forward(runtime, moe_out));
        }
        hidden = add(runtime, hidden, post_ffn_norm_->forward(runtime, ffn));
        if (ple_gate_) {
            auto gate = gelu(runtime, ple_gate_->forward(runtime, hidden));
            auto gated = multiply(runtime, gate, ple);
            auto projection = ple_projection_->forward(runtime, gated);
            hidden = add(runtime, hidden, ple_norm_->forward(runtime, projection));
        }
        return multiply(runtime, hidden, layer_scalar_);
    }

private:
    size_t hidden_size_;
    Tensor layer_scalar_;
    std::shared_ptr<RMSNorm> input_norm_, post_attention_norm_, pre_ffn_norm_, post_ffn_norm_, ple_norm_;
    std::shared_ptr<RMSNorm> pre_ffn_norm_2_, post_ffn_norm_1_, post_ffn_norm_2_;
    std::shared_ptr<Gemma4Attention> attention_;
    std::shared_ptr<FeedForward> ffn_;
    std::shared_ptr<Gemma4Router> router_;
    std::shared_ptr<Gemma4Experts> experts_;
    std::shared_ptr<ReplicatedLinear> ple_gate_, ple_projection_;
};

Gemma4TextModel::Gemma4TextModel(Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                                 const layers::moe::EPConfig &ep_config)
    : config_(read_text_config(model_config->get_config_json())) {
    if (rank.tp_size <= 0 || rank.pp_size != 1 || backend != backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument("Gemma 4 text requires static cache and PP=1");
    }
    if (!config_.moe && ep_config.backend != layers::moe::EPBackend::Disabled) {
        throw std::invalid_argument("Gemma 4 dense text does not support expert parallelism");
    }
    const auto tp_size = static_cast<size_t>(rank.tp_size);
    if (config_.moe && config_.moe->num_experts % tp_size != 0) {
        throw std::invalid_argument("Gemma 4 MoE num_experts must be divisible by TP size");
    }
    for (const auto &layer : config_.layers) {
        if (config_.query_heads % tp_size || layer.kv_heads % tp_size || layer.intermediate_size % tp_size) {
            throw std::invalid_argument("Gemma 4 TP must evenly divide query heads, KV heads and MLP widths");
        }
    }
    const auto dtype = model_config->get_dtype();
    if (const auto vision = read_vision_config(model_config->get_config_json())) {
        vision_tower_ = bind_child("vision_tower", std::make_shared<Gemma4VisionModel>(runtime, *vision, dtype));
        embed_vision_ = bind_child("embed_vision", std::make_shared<Gemma4MultimodalEmbedder>(
                                                       runtime, *vision, config_.hidden_size, dtype));
    }
    if (const auto audio = read_audio_config(model_config->get_config_json())) {
        audio_tower_ = bind_child("audio_tower", std::make_shared<Gemma4AudioModel>(runtime, *audio, dtype));
        embed_audio_ = bind_child("embed_audio", std::make_shared<Gemma4MultimodalEmbedder>(
                                                     runtime, audio->output_proj_dims, audio->rms_norm_eps, config_.hidden_size, dtype));
    }
    embed_tokens_ = bind_child("embed_tokens", std::make_shared<layers::Embedding>(
                                                   runtime, config_.vocab_size, config_.hidden_size, config_.pad_token_id, dtype));
    norm_ = bind_child("norm", std::make_shared<RMSNorm>(runtime, config_.hidden_size, config_.rms_norm_eps, dtype));
    if (config_.ple_size) {
        const size_t packed_size = checked_product(config_.layers.size(), config_.ple_size);
        embed_tokens_per_layer_ = bind_child("embed_tokens_per_layer", std::make_shared<layers::Embedding>(
                                                                           runtime, config_.ple_vocab_size, packed_size, config_.pad_token_id, dtype));
        per_layer_model_projection_ = bind_child("per_layer_model_projection", std::make_shared<ReplicatedLinear>(
                                                                                   runtime, config_.hidden_size, packed_size, false, dtype));
        per_layer_projection_norm_ = bind_child("per_layer_projection_norm", std::make_shared<RMSNorm>(
                                                                                 runtime, config_.ple_size, config_.rms_norm_eps, dtype));
    }
    using RopeKey = std::tuple<size_t, double, double, double>;
    std::vector<std::pair<RopeKey, std::shared_ptr<const Gemma4AttentionRope>>> ropes;
    for (size_t index = 0; index < config_.layers.size(); ++index) {
        const auto &layer = config_.layers[index];
        const RopeKey key{layer.head_dim, layer.rope_theta, layer.rotary_factor, layer.rope_factor};
        std::shared_ptr<const Gemma4AttentionRope> rope;
        for (const auto &[existing_key, existing_rope] : ropes) {
            if (existing_key == key) {
                rope = existing_rope;
                break;
            }
        }
        if (!rope) {
            rope = std::make_shared<Gemma4AttentionRope>(runtime, config_.max_positions, layer.head_dim,
                                                         layer.rope_theta, layer.rotary_factor, layer.rope_factor, dtype);
            ropes.emplace_back(key, rope);
        }
        specs_.push_back({index, layer.kv_owner, config_.hidden_size, config_.query_heads, layer.kv_heads,
                          layer.head_dim, layer.window, layer.rope_theta, layer.rotary_factor,
                          layer.rope_factor, config_.rms_norm_eps, layer.key_equals_value, config_.attention_bias});
        layers_.push_back(bind_child("layers." + std::to_string(index),
                                     std::make_shared<DecoderLayer>(runtime, config_, layer, specs_.back(), dtype, rope, rank, ep_config)));
    }
    embedding_scale_ = device_scalar(runtime, dtype, std::sqrt(config_.hidden_size));
    if (config_.ple_size) {
        ple_embedding_scale_ = device_scalar(runtime, dtype, std::sqrt(config_.ple_size));
        ple_projection_scale_ = device_scalar(runtime, dtype, 1.0 / std::sqrt(config_.hidden_size));
        ple_sum_scale_ = device_scalar(runtime, dtype, 1.0 / std::sqrt(2.0));
    }
}

Tensor Gemma4TextModel::forward(const InfinilmModel::Input &input, global_state::ForwardContext &context) const {
    std::vector<ProjectedMediaBlock> blocks;
    if ((input.audio_features || input.audio_positions) && !audio_tower_) {
        throw std::invalid_argument("Gemma 4 checkpoint has no audio_config and cannot process audio");
    }
    if (input.pixel_values || input.image_bound || input.tgt_sizes || input.image_req_ids) {
        if (!vision_tower_ || !input.pixel_values || !input.image_bound || !input.tgt_sizes || !input.image_req_ids
            || !input.input_ids || !*input.input_ids || (*input.input_ids)->ndim() != 2) {
            throw std::invalid_argument("Gemma 4 images require vision weights, patch coordinates, token bounds and request rows");
        }
        const auto count = input.pixel_values->size();
        if (!count || input.image_bound->size() != count || input.tgt_sizes->size() != count
            || input.image_req_ids->size() != count) {
            throw std::invalid_argument("Gemma 4 image input lists must have matching nonzero lengths");
        }
        auto &runtime = context.require_runtime();
        const auto &ids = *input.input_ids;
        blocks.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            const auto row = input.image_req_ids->at(i);
            const auto &bound = input.image_bound->at(i);
            if (row >= ids->size(0) || !bound || bound->device() != runtime.device()
                || bound->dtype() != DataType::kInt64
                || (bound->shape() != runtime::Shape{2} && bound->shape() != runtime::Shape{1, 2})) {
                throw std::invalid_argument("Gemma 4 image bounds require an int64 [start, end] for each image");
            }
            std::array<int64_t, 2> range;
            const auto contiguous = bound->contiguous(runtime);
            runtime.memcpyD2H(range.data(), contiguous->data(), contiguous->nbytes());
            const auto [start, end] = range;
            if (start < 0 || end <= start || static_cast<uint64_t>(end) > ids->size(1)) {
                throw std::invalid_argument("Gemma 4 image token span lies outside the current input");
            }
            const auto features = vision_tower_->forward(runtime, input.pixel_values->at(i),
                                                         input.tgt_sizes->at(i), static_cast<size_t>(end - start));
            blocks.push_back({row, static_cast<size_t>(start), embed_vision_->forward(runtime, features)});
        }
    }
    if (input.audio_features || input.audio_positions) {
        if (!input.audio_features || !input.audio_positions || input.audio_features->empty()
            || input.audio_features->size() != input.audio_positions->size()
            || !input.input_ids || !*input.input_ids || (*input.input_ids)->ndim() != 2) {
            throw std::invalid_argument("Gemma 4 audio requires one (row, start, end) span per clip");
        }
        auto &runtime = context.require_runtime();
        const auto &ids = *input.input_ids;
        for (size_t i = 0; i < input.audio_features->size(); ++i) {
            const auto [row, start, end] = input.audio_positions->at(i);
            if (row < 0 || static_cast<uint64_t>(row) >= ids->size(0)
                || start < 0 || end <= start || static_cast<uint64_t>(end) > ids->size(1)) {
                throw std::invalid_argument("Gemma 4 audio token span lies outside the current input");
            }
            const auto features = audio_tower_->forward(runtime, input.audio_features->at(i),
                                                        static_cast<size_t>(end - start));
            blocks.push_back({static_cast<size_t>(row), static_cast<size_t>(start),
                              embed_audio_->forward(runtime, features), false});
        }
    }
    if (input.projected_media_features) {
        if (!input.projected_media_positions
            || input.projected_media_positions->size() != input.projected_media_features->size()) {
            throw std::invalid_argument("Gemma 4 requires one position for every projected media block");
        }
        for (size_t i = 0; i < input.projected_media_features->size(); ++i) {
            const auto [row, start] = input.projected_media_positions->at(i);
            if (row < 0 || start < 0) {
                throw std::invalid_argument("Gemma 4 projected media positions must be nonnegative");
            }
            blocks.push_back({static_cast<size_t>(row), static_cast<size_t>(start),
                              input.projected_media_features->at(i)});
        }
    } else if (input.projected_media_positions || input.visual_token_ranges) {
        throw std::invalid_argument("Gemma 4 media positions require projected features");
    }
    return forward_projected(input, context, std::move(blocks));
}

Tensor Gemma4TextModel::forward_projected(const InfinilmModel::Input &input, global_state::ForwardContext &context,
                                          std::vector<ProjectedMediaBlock> blocks) const {
    auto &runtime = context.require_runtime();
    if (!input.input_ids || !input.position_ids || input.input_ids.value()->ndim() != 2) {
        throw std::invalid_argument("Gemma 4 requires input IDs and positions");
    }
    std::sort(blocks.begin(), blocks.end(), [](const auto &left, const auto &right) {
        return std::tie(left.row, left.start) < std::tie(right.row, right.start);
    });
    const auto ids = prepare_media_ids(runtime, *input.input_ids, config_.hidden_size,
                                       embed_tokens_->dtype(), config_.pad_token_id, blocks);
    Gemma4VisionMask vision_mask;
    const auto &prefill = context.attn_metadata.static_prefill_host;
    const auto length = ids->size(1);
    if (config_.bidirectional_vision && !blocks.empty() && length > 1 && prefill) {
        const auto sliding = std::find_if(specs_.begin(), specs_.end(), [](const auto &spec) {
            return spec.sliding_window != 0;
        });
        if (sliding != specs_.end()) {
            vision_mask.reserve(ids->size(0));
            std::vector<size_t> vision_blocks(ids->numel());
            for (size_t i = 0; i < blocks.size(); ++i) {
                const auto &block = blocks[i];
                if (!block.vision) {
                    continue;
                }
                const auto offset = block.row * length + block.start;
                const auto previous = block.start ? vision_blocks[offset - 1] : 0;
                std::fill_n(vision_blocks.begin() + offset, block.features->size(0), previous ? previous : i + 1);
            }
            for (size_t row = 0; row < ids->size(0); ++row) {
                const auto begin = vision_blocks.begin() + row * length;
                vision_mask.push_back(gemma4_vision_attention_bias(
                    runtime, std::vector<size_t>(begin, begin + length),
                    prefill->total, sliding->sliding_window, embed_tokens_->dtype()));
            }
        }
    }
    auto hidden = multiply(runtime, embed_tokens_->forward(runtime, ids), embedding_scale_);
    inject_media(runtime, hidden, blocks);

    Tensor ple;
    if (embed_tokens_per_layer_) {
        const auto shape = runtime::Shape{ids->size(0), ids->size(1), layers_.size(), config_.ple_size};
        const auto token = multiply(runtime, embed_tokens_per_layer_->forward(runtime, ids), ple_embedding_scale_);
        const auto projection = multiply(runtime, per_layer_model_projection_->forward(runtime, hidden), ple_projection_scale_);
        const auto flat_shape = runtime::Shape{checked_product(ids->numel(), layers_.size()), config_.ple_size};
        auto normalized = per_layer_projection_norm_->forward(runtime, projection->view(flat_shape));
        ple = multiply(runtime, add(runtime, normalized->view(shape), token->view(shape)), ple_sum_scale_);
    }
    for (size_t index = 0; index < layers_.size(); ++index) {
        Tensor layer_input;
        if (ple) {
            layer_input = ple->narrow({{2, index, 1}})->squeeze(2);
        }
        hidden = layers_[index]->forward(hidden, *input.position_ids, layer_input, vision_mask, context);
    }
    return norm_->forward(runtime, hidden);
}

Gemma4ForCausalLM::Gemma4ForCausalLM(Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                     const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                                     const layers::moe::EPConfig &ep_config)
    : TextCausalLM(runtime, std::move(model_config), rank, backend, ep_config) {
    if (const auto softcap = model_->text_config().final_softcap) {
        const auto dtype = lm_head_->output_dtype();
        softcap_ = device_scalar(runtime, dtype, softcap);
        inv_softcap_ = device_scalar(runtime, dtype, 1.0 / softcap);
    }
}

InfinilmModel::Output Gemma4ForCausalLM::forward(const Input &input, global_state::ForwardContext &context) const {
    auto output = TextCausalLM::forward(input, context);
    if (softcap_ && output.logits) {
        auto &runtime = context.require_runtime();
        auto scaled = multiply(runtime, output.logits, inv_softcap_);
        auto bounded = tanh_on_device<infini::ops::Tanh>(runtime, scaled);
        output.logits = multiply(runtime, bounded, softcap_);
    }
    return output;
}

void Gemma4ForCausalLM::reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                                    backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(config, backend);
    if (!config) {
        InfinilmModel::reset_cache(nullptr, context, backend, rank);
        return;
    }
    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(config);
    if (!static_config) {
        throw std::invalid_argument("Gemma 4 requires a static KV cache");
    }
    auto &runtime = context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    auto options = config->unique_copy();
    auto tensors = allocate_gemma4_static_kv_cache(runtime, model_->attention_specs(), *static_config,
                                                   model_->text_config().max_positions, model_config_->get_kv_cache_dtype(), rank);
    context.kv_cache_vec = std::move(tensors);
    cache_config_ = std::move(options);
}

std::shared_ptr<config::ModelConfig> create_gemma4_model_config(std::shared_ptr<config::ModelConfig> config) {
    if (!config) {
        throw std::invalid_argument("Gemma 4 configuration is required");
    }
    auto &root = config->get_config_json();
    (void)read_text_config(root);
    (void)read_vision_config(root);
    (void)read_audio_config(root);
    if (root.contains("text_config")) {
        const auto text = text_config_json(root);
        for (const auto *key : {"hidden_size", "vocab_size", "num_hidden_layers", "head_dim",
                                "global_head_dim", "num_attention_heads", "num_key_value_heads",
                                "intermediate_size", "max_position_embeddings", "rms_norm_eps",
                                "tie_word_embeddings", "dtype", "torch_dtype"}) {
            if (text.contains(key)) {
                root[key] = text.at(key);
            }
        }
    }
    return config;
}

} // namespace infinilm::models::gemma4

namespace {
using namespace infinilm::models::gemma4;
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4, Gemma4ForCausalLM, create_gemma4_model_config);
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(gemma4_text, Gemma4ForCausalLM, create_gemma4_model_config);
} // namespace
