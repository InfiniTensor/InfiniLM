#include "qwen4_moe_for_causal_lm.hpp"
#include <cstdio>

#include "../../execution/submit.hpp"
#include "../models_registry.hpp"
#include "../qwen3_5/qwen3_5_for_causal_lm.hpp"
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <tuple>

namespace infinilm::models::qwen4_moe {

namespace {

bool qwen4_moe_debug_enabled() {
    return std::getenv("INFINILM_QWEN4_DEBUG") != nullptr;
}

// INFINILM_QWEN4_TRACE=1 prints one line per forward and rank: the raw decode
// metadata plus a checksum of the hidden state after every layer. The line is
// emitted with a single write so the two TP workers cannot interleave it.
uint64_t qwen4_trace_bytes(const void *data, size_t bytes) {
    const auto *p = static_cast<const unsigned char *>(data);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string qwen4_trace_tensor(const infinilm::runtime::Tensor &t,
                               infinilm::runtime::Runtime &runtime) {
    if (!t) {
        return "-";
    }
    auto host = t->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%016llx",
                  static_cast<unsigned long long>(qwen4_trace_bytes(host->data(), host->nbytes())));
    return buffer;
}

std::string qwen4_trace_ints(const infinilm::runtime::Tensor &t,
                             infinilm::runtime::Runtime &runtime, size_t limit = 8) {
    if (!t) {
        return "-";
    }
    auto host = t->contiguous(runtime)->to(
        runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    const bool wide = host->dtype() == infinilm::runtime::DataType::kInt64;
    const auto *base = static_cast<const void *>(host->data());
    const auto *values32 = static_cast<const int32_t *>(base);
    const auto *values64 = static_cast<const int64_t *>(base);
    std::string out = "[";
    const size_t count = std::min(host->numel(), limit);
    for (size_t i = 0; i < count; ++i) {
        if (i) {
            out += ",";
        }
        out += std::to_string(wide ? values64[i] : values32[i]);
    }
    return out + (host->numel() > limit ? ",...]" : "]");
}

std::vector<int32_t> tensor_to_i32_vector(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &tensor) {
    if (!tensor || !tensor->is_contiguous()) {
        throw std::invalid_argument("Qwen4Moe: visual metadata must be contiguous");
    }
    const auto cpu = infinilm::runtime::Device{
        infinilm::runtime::Device::Type::kCpu};
    std::vector<int32_t> values(tensor->numel());
    if (tensor->dtype() == infinilm::runtime::DataType::kInt32) {
        if (tensor->device() == cpu) {
            std::memcpy(values.data(), tensor->data(), tensor->nbytes());
        } else {
            runtime.memcpyD2H(values.data(), tensor->data(), tensor->nbytes());
            runtime.syncStream();
        }
        return values;
    }
    if (tensor->dtype() != infinilm::runtime::DataType::kInt64) {
        throw std::invalid_argument("Qwen4Moe: visual metadata must be int32 or int64");
    }
    std::vector<int64_t> wide(tensor->numel());
    if (tensor->device() == cpu) {
        std::memcpy(wide.data(), tensor->data(), tensor->nbytes());
    } else {
        runtime.memcpyD2H(wide.data(), tensor->data(), tensor->nbytes());
        runtime.syncStream();
    }
    for (size_t i = 0; i < wide.size(); ++i) {
        if (wide[i] < std::numeric_limits<int32_t>::min()
            || wide[i] > std::numeric_limits<int32_t>::max()) {
            throw std::out_of_range("Qwen4Moe: visual metadata exceeds int32");
        }
        values[i] = static_cast<int32_t>(wide[i]);
    }
    return values;
}

} // namespace

Qwen4MoeTextModel::Qwen4MoeTextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    model_config_ = model_config;
    try {
        const auto &dtype = model_config->get_dtype();
        hidden_size_ = model_config->get<size_t>("hidden_size");
        hc_count_ = model_config->get_config_json().value("hc_count", 4);
        hc_lowrank_ = model_config->get_config_json().value("hc_lowrank", 256);
        hc_hidden_size_ = hc_count_ * hidden_size_;
        num_hidden_layers_ = model_config->get<size_t>("num_hidden_layers");
        size_t vocab_size = model_config->get<size_t>("vocab_size");
        double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        embed_tokens_ = this->bind_child(
            "embed_tokens",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, vocab_size, hidden_size_, std::nullopt, dtype));

        const auto &config_json = model_config->get_config_json();
        if (config_json.contains("vision_config")
            && !config_json["vision_config"].is_null()) {
            visual_ = this->bind_child(
                "visual",
                std::make_shared<qwen3_5::Qwen35VisionModel>(
                    runtime, config_json["vision_config"], dtype));
        }

        layers_.reserve(num_hidden_layers_);
        for (size_t i = 0; i < num_hidden_layers_; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Qwen4MoeDecoderLayer>(
                    runtime, model_config, i, rank_info, attention_backend, ep_config)));
        }

        // Final hyper-connection mixer (use_combine=false, only mix)
        for (size_t g = 0; g < hc_count_; ++g) {
            mixer_norm_[g] = this->bind_child(
                "hyper_connection_mixer.hc_norm_" + std::to_string(g),
                std::make_shared<infinilm::layers::RMSNorm>(
                    runtime, hidden_size_, rms_norm_eps, dtype));
        }
        mixer_down_ = this->bind_child(
            "hyper_connection_mixer.input_mix_weight_down",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hc_hidden_size_, hc_lowrank_, false, dtype));
        mixer_up_ = this->bind_child(
            "hyper_connection_mixer.input_mix_weight_up",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hc_lowrank_, hc_hidden_size_, false, dtype));

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Qwen4MoeTextModel::tile_embeddings(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &embeddings) {
    // vLLM-style: broadcast Mul to tile embedding
    // emb: [B,S,H] -> view [total, 1, H]
    // ones: [1, HC, 1]
    // out: [total, HC, H] via broadcast -> reshape [B,S,4H]
    const auto &shape = embeddings->shape();
    const size_t total = embeddings->numel() / hidden_size_;

    auto emb_3d = embeddings->view({total, 1, hidden_size_});
    auto ones = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{1, hc_count_, 1},
        embeddings->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        ones, 1.0, ones);

    auto out_3d = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{total, hc_count_, hidden_size_},
        embeddings->dtype());
    // Broadcast: [total,1,H] x [1,HC,1] -> [total,HC,H]
    // out_3d[i,h,j] = emb[i,j] * 1.0 = emb[i,j]
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        emb_3d, ones, out_3d);

    return out_3d->view({shape[0], shape[1], hc_hidden_size_});
}

void Qwen4MoeTextModel::replace_image_embeddings(
    infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("Qwen4Moe: visual inputs are not graph-recording qualified");
    }
    if (!input.pixel_values.has_value() || input.pixel_values->empty()) {
        return;
    }
    if (!visual_ || !input.image_grid_thw.has_value()
        || !input.image_bound.has_value() || !input.input_offsets.has_value()
        || !input.image_req_ids.has_value()) {
        throw std::runtime_error(
            "Qwen4Moe: pixel_values require visual and complete image metadata");
    }
    const auto &pixel_values = input.pixel_values.value();
    const auto &image_grid_thw = input.image_grid_thw.value();
    const auto &image_bound = input.image_bound.value();
    const auto &image_req_ids = input.image_req_ids.value();
    if (pixel_values.size() != image_grid_thw.size()
        || pixel_values.size() != image_bound.size()
        || pixel_values.size() != image_req_ids.size()) {
        throw std::runtime_error("Qwen4Moe: visual metadata size mismatch");
    }
    const auto offsets = tensor_to_i32_vector(runtime, input.input_offsets.value());
    for (size_t image_idx = 0; image_idx < pixel_values.size(); ++image_idx) {
        const size_t req_id = image_req_ids[image_idx];
        if (req_id + 1 >= offsets.size()) {
            throw std::runtime_error("Qwen4Moe: image request id is out of range");
        }
        const auto bound = tensor_to_i32_vector(runtime, image_bound[image_idx]);
        if (bound.size() < 2 || bound[0] < 0 || bound[1] < bound[0]) {
            throw std::runtime_error("Qwen4Moe: invalid image_bound");
        }
        auto vision_hidden = visual_->forward(
            runtime, pixel_values[image_idx], image_grid_thw[image_idx]);
        const size_t req_start = static_cast<size_t>(offsets[req_id]);
        const size_t req_len = static_cast<size_t>(
            offsets[req_id + 1] - offsets[req_id]);
        const size_t local_start = static_cast<size_t>(bound[0]);
        const size_t local_end = static_cast<size_t>(bound[1]);
        if (local_end > req_len || local_end - local_start != vision_hidden->size(0)) {
            throw std::runtime_error("Qwen4Moe: image token span does not match visual output");
        }
        inputs_embeds->narrow({{1, req_start + local_start, local_end - local_start}})
            ->copy_from(runtime, vision_hidden->unsqueeze(0));
    }
}

std::vector<infinilm::runtime::Tensor> Qwen4MoeTextModel::graph_prepare_state_views(
    size_t warmup_row) const {
    std::vector<infinilm::runtime::Tensor> views;
    for (const auto &layer : layers_) {
        if (layer->ple()) {
            auto layer_views = layer->ple()->graph_prepare_views(warmup_row);
            views.insert(views.end(), layer_views.begin(), layer_views.end());
        }
    }
    return views;
}

infinilm::runtime::Tensor Qwen4MoeTextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) {
    if (forward_context.runtime == nullptr) {
        throw std::invalid_argument("Qwen4MoeTextModel::forward requires explicit Runtime");
    }
    auto &runtime = *forward_context.runtime;
    auto positions = input.position_ids.value();
    auto input_ids = input.input_ids.value();

    static thread_local size_t trace_forward_count = 0;
    const bool trace = std::getenv("INFINILM_QWEN4_TRACE") != nullptr && !runtime.isGraphRecording();
    std::string trace_line;
    if (trace) {
        auto ints = [&](const std::optional<infinilm::runtime::Tensor> &t) {
            return t ? qwen4_trace_ints(*t, runtime) : std::string("-");
        };
        trace_line = "[Qwen4Trace] rank=" + std::to_string(runtime.device().index())
                   + " fwd=" + std::to_string(trace_forward_count)
                   + " ids=" + ints(input_ids)
                   + " pos=" + ints(positions)
                   + " len=" + ints(input.total_sequence_lengths)
                   + " bt=" + ints(input.block_tables)
                   + " slot=" + ints(input.slot_mapping)
                   + " mi=" + ints(input.mamba_init_state_indices)
                   + " mf=" + ints(input.mamba_final_state_indices);
    }

    // 1. Embed
    if (qwen4_moe_debug_enabled()) {
        std::cerr << "[Qwen4Moe] forward: embedding start" << std::endl;
    }
    auto embeddings = embed_tokens_->forward(runtime, input_ids);
    if (input.pixel_values.has_value() && !input.pixel_values->empty()) {
        replace_image_embeddings(embeddings, input, forward_context);
    }
    if (qwen4_moe_debug_enabled()) {
        std::cerr << "[Qwen4Moe] forward: embedding done, shape=";
    }
    for (auto d : embeddings->shape()) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << d << ",";
        }
    }
    if (qwen4_moe_debug_enabled()) {
        std::cerr << std::endl;
    }

    // 2. Tile to hyper-connection streams
    if (qwen4_moe_debug_enabled()) {
        std::cerr << "[Qwen4Moe] forward: tiling start" << std::endl;
    }
    auto hyper_states = tile_embeddings(runtime, embeddings);
    if (qwen4_moe_debug_enabled()) {
        std::cerr << "[Qwen4Moe] forward: tiling done, shape=";
    }
    for (auto d : hyper_states->shape()) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << d << ",";
        }
    }
    if (qwen4_moe_debug_enabled()) {
        std::cerr << std::endl;
    }
    {
        auto tiled_slice0 = hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 8}});
        auto tiled_slice3 = hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 3 * hidden_size_, 8}});
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4Moe][debug] tiled stream0 first8: " << tiled_slice0
                      << " stream3: " << tiled_slice3 << std::endl;
        }
    }

    // 3. Run decoder layers
    infinilm::runtime::Tensor block_output;
    infinilm::runtime::Tensor injection;
    static size_t debug_forward_count = 0;
    const bool debug_layer_states = debug_forward_count == 0;
    for (size_t li = 0; li < layers_.size(); ++li) {
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4Moe] forward: layer " << li << " start" << std::endl;
        }
        std::tie(hyper_states, block_output, injection) = layers_[li]->forward(
            positions,
            input_ids,
            hyper_states,
            block_output,
            injection,
            forward_context);
        if (qwen4_moe_debug_enabled()) {
            std::cerr << "[Qwen4Moe] forward: layer " << li << " done" << std::endl;
        }
        if (debug_layer_states && runtime.device().index() == 0) {
            auto debug_slice = hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 0, 8}});
            auto debug_slice3 = hyper_states->narrow({{0, 0, 1}, {1, 0, 1}, {2, 6144, 8}});
            if (qwen4_moe_debug_enabled()) {
                std::cerr << "[Qwen4Moe][debug] layer " << li << " hidden first8: " << debug_slice << " stream3: " << debug_slice3 << std::endl;
            }
        }
        // Chunk the captured decode graph: the driver submits a graph's
        // nodes at launch, so later chunks overlap the execution of earlier
        // ones instead of stalling the GPU for the whole graph's submission.
        if (runtime.isGraphRecording() && (li + 1) % 10 == 0 && li + 1 < layers_.size()) {
            runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
                [] {}, false));
        }
        if (trace) {
            trace_line += " L" + std::to_string(li) + "=" + qwen4_trace_tensor(hyper_states, runtime);
        }
    }
    ++debug_forward_count;
    ++trace_forward_count;
    if (trace) {
        trace_line.push_back('\n');
        std::fwrite(trace_line.data(), 1, trace_line.size(), stderr);
        std::fflush(stderr);
    }

    if (block_output) {
        hyper_states = layers_.back()->hc_combine(
            runtime, hyper_states, block_output, injection);
    }
    // 4. Final mixer: reduce [B,S,4H] -> [B,S,H]
    // RMSNorm on full hyper-connection states
    const auto &shape = hyper_states->shape();
    const size_t leading = hyper_states->numel() / hc_hidden_size_;
    // Grouped RMSNorm for the final mixer
    auto input_view = hyper_states->view({leading, hc_count_, hidden_size_});
    auto normed = infinilm::runtime::Tensor::empty(runtime, shape, hyper_states->dtype());
    auto normed_flat = normed->view({leading, hc_hidden_size_});
    for (size_t g = 0; g < hc_count_; ++g) {
        auto in_g = input_view->narrow({{1, g, 1}})->view({leading, hidden_size_});
        auto out_g = mixer_norm_[g]->forward(runtime, in_g);
        auto out_slice = normed_flat->narrow({{1, g * hidden_size_, hidden_size_}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            out_g, false, out_slice);
    }

    // Down -> scale -> SiLU -> Up -> Sigmoid -> gated mean
    auto down = mixer_down_->forward(runtime, normed);
    {
        auto inv_hc = infinilm::runtime::Tensor::empty(
            runtime, down->shape(), down->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            inv_hc, 1.0 / static_cast<double>(hc_count_), inv_hc);
        auto scaled = infinilm::runtime::Tensor::empty(
            runtime, down->shape(), down->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            down, inv_hc, scaled);
        auto activated = infinilm::runtime::Tensor::empty(
            runtime, down->shape(), down->dtype());
        infinilm::execution::submit<infini::ops::Silu>(
            runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()),
            scaled, activated);
        down = activated;
    }
    auto up = mixer_up_->forward(runtime, down);
    auto gate = infinilm::runtime::Tensor::empty(
        runtime, up->shape(), up->dtype());
    infinilm::execution::submit<infini::ops::Sigmoid>(
        runtime, infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
        up, gate);

    // Gated mean: (gate * normed).view(N, HC, H).mean(dim=1)
    {
        auto gate_view = gate->view({leading, hc_count_, hidden_size_});
        auto normed_view = normed->view({leading, hc_count_, hidden_size_});
        auto output = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{leading, hidden_size_},
            normed->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            output, 0.0, output);
        for (size_t h = 0; h < hc_count_; ++h) {
            auto g = gate_view->narrow({{1, h, 1}});
            auto n = normed_view->narrow({{1, h, 1}});
            auto prod = infinilm::runtime::Tensor::empty(
                runtime, g->shape(), g->dtype());
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
                g, n, prod);
            auto prod_2d = prod->view({leading, hidden_size_});
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                output, prod_2d, output);
        }
        // Scale output by 1/hc_count to get mean
        {
            auto inv_hc = infinilm::runtime::Tensor::empty(
                runtime, output->shape(), output->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
                inv_hc, 1.0 / static_cast<double>(hc_count_), inv_hc);
            infinilm::execution::submit<infini::ops::Mul>(
                runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
                output, inv_hc, output);
        }

        // Reshape to [B, S, H] for the LM head
        std::vector<size_t> out_shape(shape.begin(), shape.end() - 1);
        out_shape.push_back(hidden_size_);
        return output->view(out_shape);
    }
}

void Qwen4MoeTextModel::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (layers_[i]->ple()) {
            layers_[i]->ple()->reset_state();
        }
    }

    if (cache_config != nullptr) {
        cache::validate_cache_runtime(forward_context.require_runtime(), rank_info);
    }
    forward_context.kv_cache_vec.clear();
    forward_context.conv_state_vec.clear();
    forward_context.ssm_state_vec.clear();
    if (nullptr == cache_config) {
        return;
    }
    auto cache_vectors = qwen3_next::qwen3_next_allocate_cache_tensors(
        forward_context.require_runtime(), rank_info, cache_config,
        model_config_, attention_backend);
    forward_context.kv_cache_vec = std::move(cache_vectors.kv_cache_tensors);
    forward_context.conv_state_vec = std::move(cache_vectors.conv_state_tensors);
    forward_context.ssm_state_vec = std::move(cache_vectors.ssm_state_tensors);
    // PLE state shares the recurrent pool depth, so its pools must exist
    // before a graph warmup can touch them.
    for (size_t i = 0; i < layers_.size(); ++i) {
        if (layers_[i]->ple()) {
            layers_[i]->ple()->ensure_state_pools(
                forward_context.require_runtime(), forward_context,
                model_config_->get_dtype());
        }
    }
}

std::shared_ptr<infinilm::config::ModelConfig> create_qwen4_moe_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("qwen4_moe" != model_type) {
        throw std::runtime_error(
            "create_qwen4_moe_model_config: model_type is not qwen4_moe");
    }

    model_config = qwen3_5::prepare_qwen3_5_model_config(model_config);
    auto &config_json = model_config->get_config_json();
    if (!config_json.contains("norm_topk_prob")) {
        config_json["norm_topk_prob"] = true;
    }
    // The shared expert is an always-selected routed expert: one MoE and one
    // all-reduce per block instead of two.
    config_json["fuse_shared_expert_into_routed"] = true;
    // Decode MoE runs as two fused kernels instead of alignment, grouped GEMMs
    // and the shuffle (hidden 2048 and the local intermediate size are
    // multiples of 256).
    config_json["moe_fused_decode"] = true;
    config_json["tp_parallel_lm_head"] = true;
    // Ensure hyper-connection defaults
    if (!config_json.contains("hc_count")) {
        config_json["hc_count"] = 4;
    }
    if (!config_json.contains("hc_lowrank")) {
        config_json["hc_lowrank"] = 256;
    }
    return model_config;
}

} // namespace infinilm::models::qwen4_moe

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    qwen4_moe,
    infinilm::models::qwen4_moe::Qwen4MoeForCausalLM,
    infinilm::models::qwen4_moe::create_qwen4_moe_model_config);
} // namespace
