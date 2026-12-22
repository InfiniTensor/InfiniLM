#include "deepseek_v4_for_causal_lm.hpp"
#include "../../engine/compiler/graph_compiler.hpp"
#include "../../engine/compiler/prepare_state_guard.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../models_registry.hpp"
#include "deepseek_v4_decoder.hpp"
#include "deepseek_v4_ops.hpp"
#include "model_factory.hpp"
#include <base/fp8_gemm.h>
#include <base/mhc_post.h>
#include <infini/ops.h>

#include <unordered_set>

namespace infinilm::models::deepseek_v4::fp8 {
namespace {
Tensor make_rope(Runtime &runtime, const config::ModelConfig &config, bool compressed) {
    const auto length = config.get<size_t>("max_position_embeddings");
    const double theta = config.get<double>(compressed ? "compress_rope_theta" : "rope_theta");
    std::shared_ptr<layers::RopeScalingConfig> scaling;
    if (compressed) {
        const auto &s = config.get_config_json().at("rope_scaling");
        scaling = std::make_shared<layers::YarnRopeScalingConfig>(s.at("factor"), s.at("original_max_position_embeddings"),
                                                                  64, theta, s.at("beta_fast"), s.at("beta_slow"), 0.0f, 0.0f);
    }
    layers::RoPE rope(runtime, 64, 64, length, theta, layers::RoPE::Algo::GPT_J,
                      DataType::kFloat32, runtime.device(), scaling);
    auto table = Tensor::empty(runtime, {length, 64}, DataType::kFloat32);
    copy(runtime, rope.cos_cache(), table->narrow({{1, 0, 32}}));
    copy(runtime, rope.sin_cache(), table->narrow({{1, 32, 32}}));
    return table;
}
} // namespace

std::shared_ptr<config::ModelConfig> create_deepseek_v4_model_config(std::shared_ptr<config::ModelConfig> config) {
    const auto scheme = config->get_quant_scheme();
    if (scheme != quantization::QuantScheme::BLOCK_FP8) {
        throw std::invalid_argument("DeepSeek V4 requires block FP8 weights");
    }
    if (config->get_or<std::string>("expert_dtype", "fp8") != "fp8") {
        throw std::invalid_argument("DeepSeek V4 requires FP8 expert weights");
    }
    const auto ratios = config->get<std::vector<size_t>>("compress_ratios");
    const auto heads = config->get<size_t>("num_attention_heads"), groups = config->get<size_t>("o_groups");
    if (ratios.size() != config->get<size_t>("num_hidden_layers") + config->get<size_t>("num_nextn_predict_layers")
        || std::any_of(ratios.begin(), ratios.end(), [](size_t r) { return r != 0 && r != 4 && r != 128; })) {
        throw std::invalid_argument("DeepSeek V4 requires one valid compression ratio per backbone and checkpoint MTP layer");
    }
    if (config->get_or<bool>("enable_mtp", false)
        && (config->get<size_t>("num_nextn_predict_layers") != 1 || ratios.back() != 0)) {
        throw std::invalid_argument("DeepSeek V4 MTP requires one SWA-only prediction layer");
    }
    for (const auto key : {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "o_groups", "o_lora_rank",
                           "q_lora_rank", "moe_intermediate_size", "n_routed_experts", "num_experts_per_tok", "max_position_embeddings", "index_n_heads"}) {
        if (config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument("DeepSeek V4 dimensions must be positive");
        }
    }
    if (config->get_dtype() != DataType::kBFloat16 || config->get<size_t>("head_dim") != 512
        || config->get<size_t>("qk_rope_head_dim") != 64 || config->get<size_t>("index_head_dim") != 128
        || heads > 64 || heads % groups || config->get<size_t>("hc_mult") != 4
        || config->get<size_t>("sliding_window") != 128 || config->get<size_t>("n_shared_experts") != 1
        || config->get<size_t>("num_experts_per_tok") > config->get<size_t>("n_routed_experts")
        || config->get<size_t>("index_topk") > 512) {
        throw std::invalid_argument("DeepSeek V4 configuration does not match the supported operator geometry");
    }
    return config;
}

DeepseekV4ForCausalLM::DeepseekV4ForCausalLM(Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                                             const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                                             const layers::moe::EPConfig &ep, bool use_mla)
    : rank_(rank) {
    models::validate_runtime_construction(config, runtime, rank);
    if (rank.pp_size != 1 || backend != backends::AttentionBackend::STATIC_ATTN
        || use_mla) {
        throw std::invalid_argument("DeepSeek V4 requires PP=1, static attention and use_mla=false");
    }
    if (config->get<size_t>("o_groups") % rank.tp_size || config->get<size_t>("num_attention_heads") % rank.tp_size
        || config->get<size_t>("n_routed_experts") < static_cast<size_t>(rank.tp_size)
        || (rank.tp_size > 1 && ep.backend != layers::moe::EPBackend::Disabled
            && (ep.backend != layers::moe::EPBackend::LocalAllReduce || ep.ep_size != static_cast<size_t>(rank.tp_size)))) {
        throw std::invalid_argument("DeepSeek V4 TP must divide attention heads/O groups; EP requires local_allreduce matching TP");
    }
    using PeerSelect = infini::ops::PeerVocabSelectInfinilm;
    if (rank.atomic_peer_group && !PeerSelect::active_implementation_indices(runtime.device().type()).empty()) {
        selection_signals_ = Tensor::empty(runtime, {PeerSelect::kSignalWords}, DataType::kInt32);
        const std::vector<int32_t> zero(PeerSelect::kSignalWords);
        runtime.memcpyH2D(selection_signals_->data(), zero.data(), selection_signals_->nbytes(), false);
    }
    model_config_ = config;
    const auto hidden = config->get<size_t>("hidden_size"), vocab = config->get<size_t>("vocab_size");
    embed_ = bind_weight("embed.weight", weights::Weight(runtime, {vocab, hidden}, DataType::kBFloat16));
    head_ = bind_weight("head.weight", weights::Weight(runtime, {vocab, hidden}, DataType::kBFloat16,
                                                       0, rank.tp_rank, rank.tp_size));
    norm_ = bind_weight("norm.weight", weights::Weight(runtime, {hidden}, DataType::kBFloat16));
    hc_fn_ = bind_weight("hc_head_fn", weights::Weight(runtime, {4, 4 * hidden}, DataType::kFloat32));
    hc_scale_ = bind_weight("hc_head_scale", weights::Weight(runtime, {1}, DataType::kFloat32));
    hc_base_ = bind_weight("hc_head_base", weights::Weight(runtime, {4}, DataType::kFloat32));
    window_rope_ = make_rope(runtime, *config, false);
    compress_rope_ = make_rope(runtime, *config, true);
    for (size_t i = 0; i < config->get<size_t>("num_hidden_layers"); ++i) {
        layers_.push_back(bind_child("layers." + std::to_string(i), std::make_shared<DeepseekV4DecoderLayer>(runtime, *config, i, rank, ep)));
    }
    if (config->get_or<bool>("enable_mtp", false)) {
        mtp_ = bind_child("mtp.0", std::make_shared<DeepseekV4MTP>(runtime, *config, embed_, head_, rank, ep));
    }
}

cache::DeepseekV4CacheBatch &DeepseekV4ForCausalLM::cache_state(global_state::ForwardContext &context) {
    if (!context.model_cache) {
        throw std::logic_error("DeepSeek V4 requires a configured cache");
    }
    return static_cast<cache::DeepseekV4CacheBatch &>(*context.model_cache);
}

InfinilmModel::Output DeepseekV4ForCausalLM::forward(const Input &input, global_state::ForwardContext &context) const {
    if (input.speculative_round) {
        return forward_speculative(input, context);
    }
    if (input.greedy_tokens_only && !mtp_ && !decode_plans_.empty()) {
        auto output = forward_impl(input, context, nullptr, OutputMode::Greedy);
        auto ids = output.output_ids->view({output.output_ids->numel()});
        output.output_ids = ids->to(context.require_runtime(), {runtime::Device::Type::kCpu});
        return output;
    }
    return forward_impl(input, context, nullptr, OutputMode::Logits);
}

std::vector<size_t> DeepseekV4ForCausalLM::validate_static_input(const Input &input, const global_state::ForwardContext &context,
                                                                 const cache::DeepseekV4CacheBatch &cache) const {
    const auto &ids = input.input_ids;
    const auto &states = cache.rows;
    const auto &host_inputs = context.attn_metadata.static_host_inputs;
    if (context.require_runtime().isGraphRecording() || !ids || (*ids)->ndim() != 2
        || !(*ids)->size(0) || !(*ids)->size(1) || (*ids)->size(0) > states.size()
        || !host_inputs) {
        throw std::invalid_argument("DeepSeek V4 requires eager static request metadata and one cache row per request");
    }
    const auto batch = (*ids)->size(0), tokens = (*ids)->size(1);
    const auto &host = *host_inputs;
    if (!host.position_ids || !host.past_sequence_lengths || !host.total_sequence_lengths) {
        throw std::invalid_argument("DeepSeek V4 requires positions and one past/total length per request");
    }
    for (const auto &lengths : {*host.past_sequence_lengths, *host.total_sequence_lengths}) {
        if (lengths->device().type() != runtime::Device::Type::kCpu || lengths->dtype() != DataType::kInt32
            || lengths->shape() != runtime::Shape{batch} || !lengths->is_contiguous()) {
            throw std::invalid_argument("DeepSeek V4 requires CPU I32 request lengths");
        }
    }
    const auto positions = *host.position_ids;
    if (positions->device().type() != runtime::Device::Type::kCpu || positions->dtype() != DataType::kInt64
        || !positions->is_contiguous() || positions->numel() != (*ids)->numel()) {
        throw std::invalid_argument("DeepSeek V4 requires one CPU I64 position per token");
    }
    if (host.block_tables && ((*host.block_tables)->device().type() != runtime::Device::Type::kCpu || (*host.block_tables)->dtype() != DataType::kInt32 || (*host.block_tables)->shape() != runtime::Shape{batch, 1} || !(*host.block_tables)->is_contiguous())) {
        throw std::invalid_argument("DeepSeek V4 static rows require CPU I32[batch,1]");
    }
    const bool draft = input.target_hidden_states.has_value();
    if (draft && !mtp_) {
        throw std::invalid_argument("DeepSeek V4 target_hidden_states requires enable_mtp=true");
    }
    const auto capacity = static_cast<const cache::StaticKVCacheConfig *>(cache_config_.get())->max_cache_len();
    const auto *past = reinterpret_cast<const int32_t *>((*host.past_sequence_lengths)->data());
    const auto *total = reinterpret_cast<const int32_t *>((*host.total_sequence_lengths)->data());
    const auto *position_values = reinterpret_cast<const int64_t *>(positions->data());
    const auto *rows = host.block_tables ? reinterpret_cast<const int32_t *>((*host.block_tables)->data()) : nullptr;
    std::vector<size_t> request_rows(batch);
    std::unordered_set<size_t> used_rows;
    for (size_t i = 0; i < batch; ++i) {
        const auto row = rows ? static_cast<size_t>(rows[i]) : i;
        if (row >= states.size() || !used_rows.insert(row).second || past[i] < 0 || total[i] < 0
            || static_cast<size_t>(total[i]) != static_cast<size_t>(past[i]) + tokens
            || static_cast<size_t>(total[i]) > capacity) {
            throw std::invalid_argument("DeepSeek V4 invalid cache row, continuation or capacity");
        }
        const auto &state = states[row];
        if (past[i] && (!state || static_cast<size_t>(past[i]) != (draft ? state->mtp_next_position : state->next_position))) {
            throw std::invalid_argument("DeepSeek V4 continuation must match its request's cache position");
        }
        for (size_t t = 0; t < tokens; ++t) {
            if (position_values[i * tokens + t] != static_cast<int64_t>(past[i]) + static_cast<int64_t>(t)) {
                throw std::invalid_argument("DeepSeek V4 positions must continue from each request's past length");
            }
        }
        request_rows[i] = row;
    }
    return request_rows;
}

InfinilmModel::Output DeepseekV4ForCausalLM::forward_impl(const Input &input, global_state::ForwardContext &context,
                                                          DecodeStaging *staging, OutputMode mode) const {
    const bool return_all_hidden_states = mode == OutputMode::GreedyAllHidden;
    auto &runtime = context.require_runtime();
    auto &cache_batch = cache_state(context);
    const auto request_rows = validate_static_input(input, context, cache_batch);
    const auto &ids = *input.input_ids;
    const auto batch = ids->size(0), tokens = ids->size(1);
    const auto draft = input.target_hidden_states.has_value();
    const auto &host = *context.attn_metadata.static_host_inputs;
    const auto *past = reinterpret_cast<const int32_t *>((*host.past_sequence_lengths)->data());
    const auto *total = reinterpret_cast<const int32_t *>((*host.total_sequence_lengths)->data());
    std::vector<cache::DeepseekV4Cache *> batch_states;
    std::vector<size_t> starts;
    auto &storage = cache_batch.storage;
    if (!storage) {
        const auto capacity = static_cast<const cache::StaticKVCacheConfig *>(cache_config_.get())->max_cache_len();
        storage = std::make_shared<cache::DeepseekV4CacheStorage>(runtime, *model_config_, capacity, cache_batch.rows.size());
    }
    for (size_t i = 0; i < batch; ++i) {
        auto &state = cache_batch.rows[request_rows[i]];
        if (!state) {
            state = std::make_shared<cache::DeepseekV4Cache>(storage);
        }
        if (!past[i] && !draft) {
            state->mtp_next_position = 0;
        }
        batch_states.push_back(state.get());
        starts.push_back(past[i]);
    }
    const auto role = draft ? (tokens == 1 ? DecodeGraphRole::Draft : DecodeGraphRole::Commit) : DecodeGraphRole::TargetVerify;
    const auto topk = model_config_->get<size_t>("index_topk");
    const bool learned = !draft && std::any_of(starts.begin(), starts.end(), [&](size_t start) {
        return (start + tokens) / 4 > topk;
    });
    auto found = decode_plans_.end();
    const auto buckets = decode_graph_batches_.find(tokens);
    if (buckets != decode_graph_batches_.end()) {
        const auto bucket = std::lower_bound(buckets->second.begin(), buckets->second.end(), batch);
        if (bucket != buckets->second.end()) {
            found = decode_plans_.find({role, *bucket, tokens, learned});
        }
    }
    Output output;
    // Non-MTP graphs retain local logits for raw and non-greedy calls.
    if (found != decode_plans_.end()
        && (!mtp_ || mode != OutputMode::Logits || !found->second.output.output_ids)
        && std::all_of(starts.begin(), starts.end(), [](size_t position) { return position != 0; })) {
        auto &plan = found->second;
        plan.prepare(runtime, input, host, batch_states, staging);
        output = forward_decode_graph(runtime, plan, batch_states);
        output.logits = output.logits->narrow({{0, 0, batch}});
        output.hidden_states = output.hidden_states->narrow({{0, 0, batch}});
        if (output.output_ids) {
            output.output_ids = output.output_ids->narrow({{0, 0, batch}});
        }
        if (!input.sample_all_positions) {
            if (output.output_ids) {
                output.output_ids = output.output_ids->narrow({{1, tokens - 1, 1}})->contiguous(runtime);
            }
            output.logits = output.logits->narrow({{1, tokens - 1, 1}})->contiguous(runtime);
            if (!return_all_hidden_states) {
                output.hidden_states = output.hidden_states->narrow({{1, tokens - 1, 1}})->contiguous(runtime);
            }
        }
    } else {
        const auto &positions = *host.position_ids;
        auto query_positions = Tensor::empty(runtime, {batch * tokens}, DataType::kInt64);
        if (staging) {
            staging->copy_to_device(runtime, query_positions, {positions});
        } else {
            query_positions->copy_from(runtime, positions->view({batch * tokens}));
        }
        output = forward_prepared(input, runtime, starts, batch_states, query_positions, return_all_hidden_states);
    }
    if (mode == OutputMode::Logits) {
        output.output_ids = {};
        output.logits = gather_logits(runtime, output.logits, rank_);
    } else if (!output.output_ids) {
        output.output_ids = greedy_tokens(runtime, output.logits, rank_, selection_signals_);
    }
    for (size_t i = 0; i < batch; ++i) {
        (draft ? batch_states[i]->mtp_next_position : batch_states[i]->next_position) = total[i];
    }
    return output;
}

InfinilmModel::Output DeepseekV4ForCausalLM::forward_prepared(const Input &input, Runtime &runtime,
                                                              const std::vector<size_t> &starts,
                                                              const std::vector<cache::DeepseekV4Cache *> &batch_states,
                                                              const Tensor &query_positions, bool return_all_hidden_states, DecodeGraphPlan *plan) const {
    MlaSchedules schedules;
    const auto ids = *input.input_ids;
    const auto batch = ids->size(0), tokens = ids->size(1);
    if (input.target_hidden_states) {
        auto output = mtp_->forward(runtime, ids, *input.target_hidden_states, starts, batch_states,
                                    query_positions, window_rope_, input.sample_all_positions, return_all_hidden_states, schedules, plan);
        if (plan) {
            output.output_ids = greedy_tokens(runtime, output.logits, rank_, selection_signals_);
        }
        return output;
    }
    std::vector<Tensor> batch_positions;
    for (const auto *state : batch_states) {
        batch_positions.push_back(state->positions);
    }
    const auto hidden = model_config_->get<size_t>("hidden_size");
    auto embedded = Tensor::empty(runtime, {batch * tokens, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::Embedding>(runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                                              ids->view({batch * tokens}), embed_, embedded);
    auto x = Tensor::empty(runtime, {batch * tokens, 4, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                                         embedded->view({batch * tokens, 1, hidden}), true, x);
    x = forward_decoder_layers(x, layers_.size(), [&](size_t layer, const Tensor &input_states) {
        std::vector<cache::DeepseekV4LayerState *> layer_states;
        for (auto state : batch_states) {
            layer_states.push_back(&state->layers[layer]);
        }
        return layers_[layer]->forward(runtime, input_states, ids->view({batch * tokens}), starts, layer_states,
                                       batch_positions, query_positions, layers_[layer]->ratio() ? compress_rope_ : window_rope_, schedules, plan, layer);
    });
    auto hidden_states = x->view({batch, tokens, 4, hidden});
    const auto count = input.sample_all_positions ? tokens : 1;
    if (!input.sample_all_positions) {
        x = hidden_states->narrow({{1, tokens - 1, 1}})->contiguous(runtime)->view({batch, 4, hidden});
    }
    if (!input.sample_all_positions && !return_all_hidden_states) {
        hidden_states = x->view({batch, 1, 4, hidden});
    }
    auto merged = Tensor::empty(runtime, {batch * count, hidden}, DataType::kBFloat16);
    execution::submit<infini::ops::MhcHead>(runtime, infini::ops::MhcHead::DefaultConfig(runtime.device().type()),
                                            x, hc_fn_, hc_scale_, hc_base_, model_config_->get<double>("rms_norm_eps"),
                                            model_config_->get<double>("hc_eps"), merged);
    auto normalized = norm(runtime, merged, norm_, model_config_->get<double>("rms_norm_eps"));
    auto local = project(runtime, normalized, head_)->view({batch, count, head_->size(0)});
    // Reduce two values per rank for greedy decode. Raw callers gather
    // the local logits explicitly after replay.
    if (plan && (!mtp_ || tokens > 1)) {
        return {local, hidden_states, greedy_tokens(runtime, local, rank_, selection_signals_)};
    }
    return {local, hidden_states};
}

void DeepseekV4ForCausalLM::capture_decode_graph(const Input &input,
                                                 global_state::ForwardContext &context, DecodeGraphPlan &plan,
                                                 const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4Cache *> &states) const {
    auto &runtime = context.require_runtime();
    const auto count = plan.tokens->size(1);
    const bool target = plan.role == DecodeGraphRole::TargetVerify;
    const char *role = target ? "target" : (plan.role == DecodeGraphRole::Draft ? "draft" : "commit");
    std::vector<Tensor> writes;
    const auto add_rows = [&](const Tensor &pages, size_t page_size, size_t first, size_t length) {
        for (size_t i = 0; i < length; ++i) {
            const auto row = first + i, page = row / page_size, offset = row % page_size;
            writes.push_back(pages->narrow({{0, page, 1}, {1, offset * 576, 576}}));
            writes.push_back(pages->narrow({{0, page, 1}, {1, page_size * 576 + offset * 8, 8}}));
        }
    };
    for (size_t b = 0; b < states.size(); ++b) {
        const auto &state = *states[b];
        if (!target) {
            for (size_t t = 0; t < count; ++t) {
                add_rows(state.mtp.raw_kv, 256, (starts[b] + t) % plan.storage->raw_capacity, 1);
            }
            continue;
        }
        if (plan.storage->pool) {
            writes.push_back(plan.storage->pool->narrow({{0, state.slot, 1}}));
        }
        for (size_t l = 0; l < state.layers.size(); ++l) {
            const auto &cache = state.layers[l];
            for (size_t t = 0; t < count; ++t) {
                add_rows(cache.raw_kv, 256, (starts[b] + t) % plan.storage->raw_capacity, 1);
            }
            const auto ratio = plan.storage->ratios[l];
            if (!ratio) {
                continue;
            }
            const auto first = starts[b] / ratio, added = (starts[b] + count) / ratio - first;
            add_rows(cache.compressed_kv, cache.compressed_page_size, first, added);
            if (ratio == 4 && added) {
                writes.push_back(cache.index_keys->narrow({{0, first, added}}));
                writes.push_back(cache.index_scales->narrow({{0, first, added}}));
            }
        }
    }
    engine::PrepareStateGuard guard(runtime, context, std::move(writes));
    forward_prepared(input, runtime, starts, states, plan.query_positions, true, &plan);
    runtime.syncStream();
    engine::GraphRecordingGuard recording(runtime, true);
    plan.output = forward_prepared(input, runtime, starts, states, plan.query_positions, true, &plan);
    plan.output.logits = execution::graph::GraphTensor(runtime, plan.output.logits);
    plan.output.hidden_states = execution::graph::GraphTensor(runtime, plan.output.hidden_states);
    if (plan.output.output_ids) {
        plan.output.output_ids = execution::graph::GraphTensor(runtime, plan.output.output_ids);
    }
    for (auto &layer : plan.projections) {
        for (auto &p : layer) {
            if (p.values) {
                p.values = execution::graph::GraphTensor(runtime, p.values);
            }
        }
    }
    auto graph = recording.finish({}, true);
    plan.output.logits = plan.output.logits->resume_from_blob_(runtime);
    plan.output.hidden_states = plan.output.hidden_states->resume_from_blob_(runtime);
    if (plan.output.output_ids) {
        plan.output.output_ids = plan.output.output_ids->resume_from_blob_(runtime);
    }
    for (auto &layer : plan.projections) {
        for (auto &p : layer) {
            if (p.values) {
                p.values = p.values->resume_from_blob_(runtime);
                // Graph replay updates the same projection buffers in place.
                const auto width = p.values->size(1) / 2;
                p.rows.reserve(states.size());
                for (size_t b = 0; b < states.size(); ++b) {
                    auto row = p.values->narrow({{0, b * count, count}});
                    p.rows.emplace_back(row->narrow({{1, 0, width}}), row->narrow({{1, width, width}}));
                }
            }
        }
    }
    const auto report = graph->execution_report();
    if (report.device_graph_segments != 1 || report.host_segments != 0) {
        throw std::runtime_error("DeepSeek V4 decode requires one device graph and zero host segments");
    }
    guard.restore();
    plan.graph = std::move(graph);
    if (runtime.device().index() == 0) {
        spdlog::info("DeepSeek V4 {} full graph: batch={}, q={}, context={}, learned_indexer={}, layers={}, device_segments={}, host_segments={}",
                     role, states.size(), count, plan.storage->capacity, bool(plan.mqa_scores), target ? layers_.size() : 1, report.device_graph_segments, report.host_segments);
    }
}

InfinilmModel::Output DeepseekV4ForCausalLM::forward_decode_graph(Runtime &runtime,
                                                                  DecodeGraphPlan &plan, const std::vector<cache::DeepseekV4Cache *> &states) const {
    // A checkpoint may span several calls to the same plan. Preserve previous
    // projections before replay overwrites their graph-owned storage.
    for (size_t l = 0; l < plan.projections.size(); ++l) {
        for (auto *state : states) {
            for (size_t i = 0; i < 2; ++i) {
                auto &pool = i ? state->layers[l].index_compressor : state->layers[l].compressor;
                const auto &values = plan.projections[l][i].values;
                if (!values) {
                    continue;
                }
                const auto first = reinterpret_cast<uintptr_t>(values->data());
                const auto span = ((values->size(0) - 1) * values->stride(0) + values->size(1)) * values->element_size();
                for (auto &[kv, scores] : pool.checkpoint_inputs) {
                    const auto address = reinterpret_cast<uintptr_t>(kv->data());
                    if (address < first || address >= first + span) {
                        continue;
                    }
                    for (auto *tensor : {&kv, &scores}) {
                        auto saved = Tensor::empty(runtime, (*tensor)->shape(), (*tensor)->dtype());
                        copy(runtime, *tensor, saved);
                        *tensor = saved;
                    }
                }
            }
        }
    }
    plan.graph->run();
    plan.publish(states);
    auto output = plan.output;
    output.graph_execution = plan.graph->execution_report();
    return output;
}

bool DeepseekV4ForCausalLM::prepare_graphs(global_state::ForwardContext &context) {
    if (!decode_plans_.empty()) {
        return true;
    }
    auto &runtime = context.require_runtime();
    auto &cache = cache_state(context);
    const auto *config = static_cast<const cache::StaticKVCacheConfig *>(cache_config_.get());
    const auto query = model_config_->get_or<size_t>("num_speculative_tokens", 0) + 1;
    const auto compilation = model_config_->get_or<nlohmann::json>("compilation_config", nlohmann::json::object());
    const auto configured_max = compilation.value("max_cudagraph_capture_size", int64_t(std::min<size_t>(512, config->max_batch_size() * query)));
    if (configured_max <= 0 || query == 0 || query > 128 || query >= config->max_cache_len()) {
        throw std::invalid_argument("decode graph requires a positive capture limit and a query length within cache capacity and 128");
    }
    const auto maximum = std::min<size_t>(configured_max, config->max_batch_size() * query);
    std::vector<int64_t> sizes;
    if (compilation.contains("cudagraph_capture_sizes")) {
        sizes = compilation.at("cudagraph_capture_sizes").get<std::vector<int64_t>>();
    } else {
        // A smaller budget can still capture shorter queries.
        for (size_t tokens = std::min(query, maximum); tokens <= maximum; tokens += query) {
            sizes.push_back(tokens);
        }
    }
    decode_graph_batches_.clear();
    for (auto tokens : sizes) {
        if (tokens <= 0) {
            throw std::invalid_argument("cudagraph_capture_sizes must contain positive query-token counts");
        }
    }
    size_t maximum_batch = 0;
    for (size_t count = 1; count <= std::min(query, maximum); ++count) {
        std::vector<size_t> batches;
        for (auto tokens : sizes) {
            if (static_cast<size_t>(tokens) > maximum) {
                continue;
            }
            batches.push_back(std::min({(static_cast<size_t>(tokens) + count - 1) / count,
                                        config->max_batch_size(), maximum / count}));
        }
        if (batches.empty()) {
            continue;
        }
        std::sort(batches.begin(), batches.end());
        batches.erase(std::unique(batches.begin(), batches.end()), batches.end());
        maximum_batch = std::max(maximum_batch, batches.back());
        decode_graph_batches_.emplace(count, std::move(batches));
    }
    if (decode_graph_batches_.empty()) {
        throw std::invalid_argument("no decode graph capture sizes fit the configured limit");
    }
    if (!cache.storage) {
        cache.storage = std::make_shared<cache::DeepseekV4CacheStorage>(runtime, *model_config_, config->max_cache_len(), cache.rows.size());
        for (const auto &layer : cache.storage->layers) {
            for (auto tensor : {layer.raw, layer.compressed, layer.index_keys, layer.index_scales}) {
                if (tensor) {
                    runtime.setDeviceMemory(tensor->data(), 0, tensor->nbytes());
                }
            }
        }
        for (auto tensor : {cache.storage->pool, cache.storage->mtp.raw}) {
            if (tensor) {
                runtime.setDeviceMemory(tensor->data(), 0, tensor->nbytes());
            }
        }
    }
    std::vector<std::shared_ptr<cache::DeepseekV4Cache>> owners;
    std::vector<cache::DeepseekV4Cache *> states;
    for (size_t b = 0; b < maximum_batch; ++b) {
        owners.push_back(cache.rows[b] ? cache.rows[b] : std::make_shared<cache::DeepseekV4Cache>(cache.storage));
        states.push_back(owners.back().get());
    }
    for (auto queries = decode_graph_batches_.rbegin(); queries != decode_graph_batches_.rend(); ++queries) {
        const auto count = queries->first;
        for (auto it = queries->second.rbegin(); it != queries->second.rend(); ++it) {
            const auto batch = *it;
            const std::vector<cache::DeepseekV4Cache *> prefix(states.begin(), states.begin() + batch);
            const std::vector<size_t> starts(batch, 1);
            for (const auto role : {DecodeGraphRole::TargetVerify, DecodeGraphRole::Draft, DecodeGraphRole::Commit}) {
                for (const bool learned : {false, true}) {
                    if (learned && (role != DecodeGraphRole::TargetVerify || config->max_cache_len() / 4 <= model_config_->get<size_t>("index_topk"))) {
                        continue;
                    }
                    if (role != DecodeGraphRole::TargetVerify
                        && (!mtp_ || query == 1 || (role == DecodeGraphRole::Draft ? count != 1 : count == 1))) {
                        continue;
                    }
                    const DecodeGraphKey key{role, batch, count, learned};
                    auto &plan = decode_plans_.try_emplace(key, runtime, cache.storage, key,
                                                           model_config_->get<size_t>("hidden_size"), model_config_->get<size_t>("index_topk"))
                                     .first->second;
                    Input input;
                    input.input_ids = plan.tokens;
                    input.sample_all_positions = true;
                    runtime.setDeviceMemory(plan.tokens->data(), 0, plan.tokens->nbytes());
                    if (plan.hidden) {
                        input.target_hidden_states = plan.hidden;
                        runtime.setDeviceMemory(plan.hidden->data(), 0, plan.hidden->nbytes());
                    }
                    std::vector<int32_t> past(batch, 1);
                    std::vector<int64_t> positions(batch * count);
                    for (size_t b = 0; b < batch; ++b) {
                        for (size_t t = 0; t < count; ++t) {
                            positions[b * count + t] = 1 + t;
                        }
                    }
                    global_state::StaticHostInputs host;
                    host.position_ids = Tensor::from_blob(positions.data(), {batch, count}, DataType::kInt64, {runtime::Device::Type::kCpu, 0});
                    host.past_sequence_lengths = Tensor::from_blob(past.data(), {batch}, DataType::kInt32, {runtime::Device::Type::kCpu, 0});
                    plan.prepare(runtime, input, host, prefix, nullptr);
                    capture_decode_graph(input, context, plan, starts, prefix);
                }
            }
        }
    }
    if (runtime.device().index() == 0) {
        spdlog::info("DeepSeek V4 graph preparation finished: max_query={}, query_sizes={}, plans={}, capacity={}",
                     query, decode_graph_batches_.size(), decode_plans_.size(), config->max_cache_len());
    }
    return true;
}

void DeepseekV4ForCausalLM::process_weights_after_loading(Runtime &runtime, bool pre_transpose) {
    if (!decode_plans_.empty()) {
        runtime.syncStream();
        decode_plans_.clear();
    }
    InfinilmModel::process_weights_after_loading(runtime, pre_transpose);
}

void DeepseekV4ForCausalLM::reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                                        backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) {
    auto &runtime = context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    runtime.syncStream();
    decode_plans_.clear();
    decode_graph_batches_.clear();
    decode_staging_ = {};
    context.model_cache.reset();
    context.kv_cache_vec.clear();
    cache_config_ = config ? config->unique_copy() : nullptr;
    if (!config) {
        return;
    }
    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(config);
    if (!static_config || !static_config->max_batch_size() || !static_config->max_cache_len()
        || static_config->max_cache_len() > model_config_->get<size_t>("max_position_embeddings")) {
        throw std::invalid_argument("DeepSeek V4 requires a static cache bounded by max_position_embeddings");
    }
    context.model_cache = std::make_shared<cache::DeepseekV4CacheBatch>(static_config->max_batch_size());
}
} // namespace infinilm::models::deepseek_v4::fp8

#include "deepseek_v4_cache.hpp"
#include "deepseek_v4_for_causal_lm.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/quantization/compressed_tensors.hpp"
#include "../../layers/quantization/none_quantization.hpp"
#include "../../models/models_registry.hpp"

#include <cstdio>
#include <cstdlib>
#include <string_view>

namespace {
bool v4_fused_w13_enabled() {
    const char *disabled = std::getenv("INFINILM_DISABLE_FUSED_W13");
    return !(disabled && disabled[0] == '1' && disabled[1] == '\0');
}

infinilm::runtime::Tensor v4_cat_alloc(infinilm::runtime::Runtime &runtime,
                                       const std::vector<infinilm::runtime::Tensor> &inputs,
                                       size_t axis, const infinilm::runtime::Shape &shape) {
    auto output = infinilm::runtime::Tensor::empty(runtime, shape, inputs.front()->dtype());
    if (output->numel()) {
        infinilm::execution::submit<infini::ops::Cat>(
            runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()),
            inputs, static_cast<int64_t>(axis), output);
    }
    return output;
}

infinilm::runtime::Tensor v4_broadcast_materialized(infinilm::runtime::Runtime &runtime,
                                                    const infinilm::runtime::Tensor &input,
                                                    const std::vector<int64_t> &shape) {
    infinilm::runtime::Shape unsigned_shape;
    unsigned_shape.reserve(shape.size());
    for (auto dim : shape) {
        if (dim < 0) {
            throw std::invalid_argument("V4 broadcast shape must be nonnegative");
        }
        unsigned_shape.push_back(static_cast<size_t>(dim));
    }
    auto output = infinilm::runtime::Tensor::empty(runtime, unsigned_shape, input->dtype());
    if (output->numel()) {
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), input, false, output);
    }
    return output;
}
} // namespace
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../layers/rotary_embedding/rotary_embedding_factory.hpp"
#include "runtime/runtime.hpp"
#include <infini/ops.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

namespace infinilm::models::deepseek_v4::w8a8 {
namespace {
using NoneQuant = infinilm::quantization::NoneQuantization;

std::shared_ptr<infinilm::quantization::BaseQuantization> dense_quant() {
    return std::make_shared<NoneQuant>(nullptr);
}

std::shared_ptr<infinilm::quantization::BaseQuantization> w8a8_quant(
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    return config->get_quantization_method();
}

struct QliRowSchedule {
    int64_t cost{0};
    int64_t last_block_cost{0};
};

int64_t qli_block_cost(size_t query_rows, size_t key_rows) {
    const size_t aligned_key_rows = key_rows <= 1024
                                      ? (1536 + key_rows) / 2
                                      : (2560 + key_rows) / 2;
    return static_cast<int64_t>(query_rows * aligned_key_rows);
}

std::array<int32_t, 1024> make_qli_metadata_host(
    size_t query_length, size_t key_length, size_t requests = 1) {
    constexpr size_t kGroupSize = 64;
    constexpr size_t kQueryBlock = 256;
    constexpr size_t kKeyBlock = 2048;
    constexpr size_t kCompressRatio = 4;
    constexpr size_t kAicCoreCount = 20; // Ascend 910C
    constexpr size_t kLiMetadataSize = 8;

    if (query_length == 0 || key_length == 0) {
        throw std::invalid_argument("DeepseekV4 QLI metadata requires nonzero lengths");
    }
    // Packed decode: one query token per request. The vendor metadata kernel
    // emits a single enabled core with bn2_end equal to the request count;
    // per-request key ranges come from the length tensors, not the schedule.
    if (query_length == requests) {
        std::array<int32_t, 1024> decode_metadata{};
        decode_metadata[0] = 1;
        decode_metadata[4] = static_cast<int32_t>(requests);
        return decode_metadata;
    }

    std::array<int32_t, 1024> metadata{};
    const size_t query_blocks = (query_length * kGroupSize + kQueryBlock - 1) / kQueryBlock;
    std::vector<QliRowSchedule> rows;
    rows.reserve(query_blocks);
    int64_t total_cost = 0;
    int64_t max_row_cost = 0;
    int64_t last_block_cost = 0;

    for (size_t row = 0; row < query_blocks; ++row) {
        const size_t query_tail = (query_length * kGroupSize) % kQueryBlock;
        const size_t query_width = row + 1 == query_blocks && query_tail != 0
                                     ? query_tail
                                     : kQueryBlock;
        const size_t first_query_token = row * kQueryBlock / kGroupSize;
        const size_t last_query_token = (std::min((row + 1) * kQueryBlock, query_length * kGroupSize) - 1)
                                      / kGroupSize;
        const int64_t causal_key_end = std::clamp<int64_t>(
            static_cast<int64_t>(last_query_token)
                + static_cast<int64_t>(key_length)
                - static_cast<int64_t>(query_length),
            0, static_cast<int64_t>(key_length - 1));
        (void)first_query_token;
        const size_t compressed_key_length = static_cast<size_t>(causal_key_end + 1) / kCompressRatio;
        const size_t key_blocks = compressed_key_length == 0
                                    ? 0
                                    : (compressed_key_length + kKeyBlock - 1) / kKeyBlock;
        const size_t key_tail = compressed_key_length % kKeyBlock;
        const size_t normal_blocks = key_blocks - (key_tail != 0 ? 1 : 0);
        const size_t query_rows = query_width / kGroupSize;
        const int64_t normal_cost = qli_block_cost(query_rows, kKeyBlock);
        const int64_t tail_cost = key_tail == 0
                                    ? 0
                                    : qli_block_cost(query_rows, key_tail);
        const int64_t row_cost = static_cast<int64_t>(normal_blocks) * normal_cost + tail_cost;
        const int64_t row_last_cost = key_blocks == 0
                                        ? 0
                                        : (key_tail == 0 ? normal_cost : tail_cost);
        rows.push_back({row_cost, row_last_cost});
        total_cost += row_cost;
        max_row_cost = std::max(max_row_cost, row_cost);
        if (key_blocks != 0) {
            last_block_cost = row_last_cost;
        }
    }

    // The vendor metadata kernel emits one enabled empty core for an all-empty
    // compressed causal range. QLI uses this to advance the single batch.
    if (total_cost == 0) {
        metadata[0] = 1;
        metadata[4] = 1;
        return metadata;
    }

    size_t row_cursor = 0;
    int64_t remaining_cost = total_cost;
    int32_t previous_batch_end = 0;
    int32_t previous_row_end = 0;
    for (size_t core = 0; core < kAicCoreCount && remaining_cost > 0; ++core) {
        const int64_t cost_limit = std::max(
            remaining_cost / static_cast<int64_t>(kAicCoreCount - core),
            max_row_cost);
        int64_t core_cost = 0;
        int64_t batch_remaining_cost = 0;
        for (size_t row = row_cursor; row < rows.size(); ++row) {
            batch_remaining_cost += rows[row].cost;
        }

        int32_t batch_end = 0;
        int32_t row_end = 0;
        if (cost_limit + last_block_cost / 2 >= batch_remaining_cost) {
            core_cost = batch_remaining_cost;
            row_cursor = rows.size();
            batch_end = 1;
        } else {
            while (row_cursor < rows.size()
                   && cost_limit + rows[row_cursor].last_block_cost / 2
                          >= core_cost + rows[row_cursor].cost) {
                core_cost += rows[row_cursor].cost;
                ++row_cursor;
            }
            if (row_cursor == rows.size()) {
                batch_end = 1;
            } else {
                row_end = static_cast<int32_t>(row_cursor);
            }
        }
        if (core_cost <= 0) {
            throw std::logic_error("DeepseekV4 QLI host scheduler made no progress");
        }
        remaining_cost -= core_cost;

        const size_t offset = core * kLiMetadataSize;
        metadata[offset] = 1;
        metadata[offset + 1] = previous_batch_end;
        metadata[offset + 2] = previous_row_end;
        metadata[offset + 4] = batch_end;
        metadata[offset + 5] = row_end;
        previous_batch_end = batch_end;
        previous_row_end = row_end;
    }
    if (remaining_cost != 0) {
        throw std::logic_error("DeepseekV4 QLI metadata exceeds Ascend 910C core capacity");
    }
    metadata[19 * kLiMetadataSize] = static_cast<int32_t>(requests);
    return metadata;
}

std::array<int32_t, 1024> make_ragged_prefill_qli_metadata(
    const int32_t *offsets, const int32_t *key_lengths, size_t requests) {
    // Ascend 910C QLI tiles four query tokens on each row for 64 heads.
    // Keep each row on one core so the kernel needs no split-K merge.
    constexpr size_t query_tile = 4;
    constexpr size_t compressed_key_tile = 2048;
    constexpr size_t core_count = 20;
    constexpr size_t entry_size = 8;
    struct Row {
        int32_t end_request;
        int32_t end_row;
        int64_t cost;
    };
    std::vector<Row> rows;
    int64_t remaining_cost = 0;
    int64_t maximum_row_cost = 0;
    for (size_t request = 0; request < requests; ++request) {
        const auto query_count = offsets[request + 1] - offsets[request];
        const auto key_count = key_lengths[request];
        if (query_count <= 0 || key_count < query_count) {
            throw std::invalid_argument("DeepSeek V4 ragged prefill needs valid causal lengths");
        }
        const size_t rows_in_request = (query_count + query_tile - 1) / query_tile;
        for (size_t row = 0; row < rows_in_request; ++row) {
            const auto query_end = std::min(static_cast<size_t>(query_count), (row + 1) * query_tile);
            const auto compressed_keys = (key_count - query_count + query_end) / 4;
            const auto query_rows = query_end - row * query_tile;
            const auto whole_blocks = compressed_keys / compressed_key_tile;
            const auto tail = compressed_keys % compressed_key_tile;
            const int64_t cost = std::max<int64_t>(1,
                                                   whole_blocks * qli_block_cost(query_rows, compressed_key_tile)
                                                       + (tail ? qli_block_cost(query_rows, tail) : 0));
            const bool last = row + 1 == rows_in_request;
            rows.push_back({
                static_cast<int32_t>(request + last),
                last ? 0 : static_cast<int32_t>(row + 1),
                cost,
            });
            remaining_cost += cost;
            maximum_row_cost = std::max(maximum_row_cost, cost);
        }
    }
    std::array<int32_t, 1024> metadata{};
    size_t cursor = 0;
    int32_t start_request = 0;
    int32_t start_row = 0;
    for (size_t core = 0; core < core_count && cursor < rows.size(); ++core) {
        const auto cores_left = static_cast<int64_t>(core_count - core);
        const auto budget = std::max(maximum_row_cost, (remaining_cost + cores_left - 1) / cores_left);
        int64_t used = 0;
        do {
            used += rows[cursor++].cost;
        } while (cursor < rows.size()
                 && (cores_left == 1 || used + rows[cursor].cost <= budget));
        const auto &end = rows[cursor - 1];
        auto *entry = metadata.data() + core * entry_size;
        entry[0] = 1;
        entry[1] = start_request;
        entry[2] = start_row;
        entry[4] = end.end_request;
        entry[5] = end.end_row;
        start_request = end.end_request;
        start_row = end.end_row;
        remaining_cost -= used;
    }
    return metadata;
}

void refresh_qli_metadata(infinilm::runtime::Runtime &runtime,
                          infinilm::runtime::Tensor destination,
                          size_t query_length,
                          size_t key_length,
                          size_t requests = 1) {
    const auto metadata = make_qli_metadata_host(query_length, key_length, requests);
    runtime.memcpyH2DBatch({
        {destination->data(), metadata.data(), destination->nbytes()},
    });
}

infinilm::runtime::Tensor make_qli_metadata(
    infinilm::runtime::Runtime &runtime,
    size_t query_length,
    size_t key_length,
    size_t requests = 1) {
    auto device_tensor = infinilm::runtime::Tensor::empty(
        runtime, {size_t{1024}}, infinilm::runtime::DataType::kInt32);
    refresh_qli_metadata(
        runtime, device_tensor, query_length, key_length, requests);
    return device_tensor;
}

// The ordinary QLI map is keyed by the number of query tokens. A packed
// speculative batch has separate geometry even when that count equals a
// captured single-token batch size.
using infinilm::global_state::kDeepseekV4PackedVerifyQliKey;

// Give each active QLI core an independent request span. The causal
// boundaries come from the dynamic query offsets and key-length tensors.
constexpr size_t kQliPerRequestLimit = 20;
constexpr size_t kPackedDecodeQliKeyBase = kDeepseekV4PackedVerifyQliKey - kQliPerRequestLimit;
const std::array<int32_t, 1024> &per_request_qli_schedule(size_t requests) {
    constexpr size_t max_requests = kQliPerRequestLimit;
    static const auto schedules = [] {
        std::array<std::array<int32_t, 1024>, max_requests + 1> table{};
        for (size_t batch = 1; batch <= max_requests; ++batch) {
            for (size_t row = 0; row < batch; ++row) {
                const size_t offset = 8 * row;
                table[batch][offset] = 1;
                table[batch][offset + 1] = static_cast<int32_t>(row);
                table[batch][offset + 4] = static_cast<int32_t>(row + 1);
            }
        }
        return table;
    }();
    return schedules.at(requests);
}

void prepare_v4_qli_metadata_before_kernels(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context,
    const std::shared_ptr<infinilm::config::ModelConfig> &config) {
    auto &states = forward_context.deepseek_v4_qli_metadata;
    auto &metadata = forward_context.attn_metadata;
    if (!input.input_ids || !input.input_ids.value()
        || !metadata.input_offsets || !metadata.input_offsets.value()
        || !metadata.total_sequence_lengths
        || !metadata.total_sequence_lengths.value()) {
        return;
    }
    auto &runtime = forward_context.require_runtime();
    const size_t query_rows = input.input_ids.value()->numel();
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    if (metadata.packed_mtp_draft || query_rows == 0 || query_rows == requests) {
        states.erase(kDeepseekV4PackedVerifyQliKey);
        return; // Decode schedules were pre-uploaded with the cache.
    }

    const bool use_vendor_verify_metadata = std::getenv("INFINILM_DSV4_MTP_VENDOR_METADATA") != nullptr;
    const bool packed_host_metadata = std::getenv("INFINILM_DSV4_MTP_PACKED_VERIFY") != nullptr;
    const bool packed_verify = (use_vendor_verify_metadata || packed_host_metadata)
                            && input.sample_all_positions
                            && metadata.max_query_length == 2
                            && query_rows == 2 * requests
                            && metadata.first_past_sequence_length.value_or(0) > 0;
    if (packed_verify && !use_vendor_verify_metadata && runtime.isGraphRecording()) {
        if (states.count(kDeepseekV4PackedVerifyQliKey) == 0) {
            throw std::logic_error("packed verify graph requires prepared QLI metadata");
        }
        return;
    }
    states.erase(kDeepseekV4PackedVerifyQliKey);
    if (packed_verify) {
        auto state = std::make_shared<
            infinilm::global_state::DeepseekV4QliMetadataState>();
        if (!use_vendor_verify_metadata) {
            // Earlier graph captures may reuse scratch addresses across batch
            // sizes. Their replay must never overwrite a later graph's static
            // schedule. Keep this persistent input outside the scratch pool.
            state->tensor = infinilm::runtime::Tensor::empty_parameter(
                runtime, {size_t{1024}}, infinilm::runtime::DataType::kInt32);
            if (requests == 1) {
                auto host = std::make_shared<std::array<int32_t, 1024>>();
                state->refresh = [runtime_ptr = &runtime, tensor = state->tensor, host](
                                     size_t key_length) mutable {
                    *host = make_qli_metadata_host(2, key_length, 1);
                    runtime_ptr->memcpyH2D(tensor->data(), host->data(), tensor->nbytes());
                };
                state->refresh(metadata.max_sequence_length);
            } else {
                // The graph owns this buffer. Only query offsets and key lengths
                // change on replay. The per-request core assignment is constant.
                const auto &schedule = per_request_qli_schedule(requests);
                runtime.memcpyH2D(state->tensor->data(), schedule.data(), state->tensor->nbytes());
            }
        }
        states.emplace(kDeepseekV4PackedVerifyQliKey, std::move(state));
        return;
    }

    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    const auto offsets_cpu = metadata.host_input_offsets
                               ? metadata.host_input_offsets
                               : metadata.input_offsets.value()->to(runtime, cpu);
    const auto *offsets = reinterpret_cast<const int32_t *>(offsets_cpu->data());
    std::vector<int64_t> indices(requests);
    for (size_t row = 0; row < requests; ++row) {
        indices[row] = static_cast<int64_t>(offsets[row + 1] - 1);
    }
    auto indices_device = infinilm::runtime::Tensor::empty(
        runtime, {requests}, infinilm::runtime::DataType::kInt64);

    const size_t max_query = metadata.max_query_length != 0
                               ? metadata.max_query_length
                               : (query_rows + requests - 1) / requests;
    const size_t max_kv = metadata.max_sequence_length != 0
                            ? metadata.max_sequence_length
                            : max_query;
    // Compute the causal prefix once for all ratio-4 layers. A prompt
    // chunk can start at a nonzero position and rows can have unequal sizes.
    constexpr size_t topk = 512;
    if (!input.target_hidden_states && !input.sample_all_positions
        && runtime.device().type() == infinilm::runtime::Device::Type::kAscend
        && metadata.host_total_sequence_lengths && metadata.host_input_offsets
        && max_kv / 4 <= topk && config->get_or<size_t>("index_topk", 0) == topk
        && std::getenv("INFINILM_DSV4_EXHAUSTIVE_PREFILL")) {
        const auto *lengths = reinterpret_cast<const int32_t *>(metadata.host_total_sequence_lengths->data());
        std::vector<int32_t> rows(query_rows * topk, -1);
        for (size_t r = 0; r < requests; ++r) {
            const int32_t begin = offsets[r], end = offsets[r + 1];
            if (begin < 0 || end <= begin || static_cast<size_t>(end) > query_rows
                || lengths[r] < end - begin || static_cast<size_t>(lengths[r]) / 4 > topk) {
                throw std::invalid_argument("inconsistent DeepSeek V4 prefill lengths");
            }
            for (int32_t i = begin; i < end; ++i) {
                auto first = rows.begin() + static_cast<size_t>(i) * topk;
                std::iota(first, first + (lengths[r] - (end - i - 1)) / 4, 0);
            }
        }
        auto keys = infinilm::runtime::Tensor::empty(runtime, {query_rows, 1, topk}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2DBatch({
            {indices_device->data(), indices.data(), indices_device->nbytes()},
            {keys->data(), rows.data(), keys->nbytes()},
        });
        metadata.exhaustive_indices = std::move(keys);
        metadata.last_token_ids = std::move(indices_device);
        return;
    }
    auto state = std::make_shared<
        infinilm::global_state::DeepseekV4QliMetadataState>();
    // Vendor metadata for a packed B x q prefill matches the single-sequence
    // q-row schedule, with its final batch field replaced by B.
    const auto host_qli = [&] {
        if (requests > 1 && std::getenv("INFINILM_DSV4_BALANCED_PREFILL_QLI") != nullptr) {
            const auto totals_cpu = metadata.host_total_sequence_lengths
                                      ? metadata.host_total_sequence_lengths
                                      : metadata.total_sequence_lengths.value()->to(runtime, cpu);
            const auto *keys = reinterpret_cast<const int32_t *>(totals_cpu->data());
            return make_ragged_prefill_qli_metadata(offsets, keys, requests);
        }
        return make_qli_metadata_host(max_query, max_kv, requests);
    }();
    state->tensor = infinilm::runtime::Tensor::empty(
        runtime, {host_qli.size()}, infinilm::runtime::DataType::kInt32);
    // The prefill indices and QLI schedule share one completed upload.
    // Both source buffers remain in scope until the device has read them.
    runtime.memcpyH2DBatch({
        {indices_device->data(), indices.data(), indices_device->nbytes()},
        {state->tensor->data(), host_qli.data(), state->tensor->nbytes()},
    });
    metadata.last_token_ids = std::move(indices_device);
    state->query_length = query_rows;
    state->last_key_length = metadata.first_total_sequence_length.value_or(
        max_kv);
    state->pre_uploaded = true;
    states.insert_or_assign(query_rows, std::move(state));
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
rms_norm_dynamic_quant(infinilm::runtime::Runtime &runtime,
                       const infinilm::runtime::Tensor &input,
                       const infinilm::runtime::Tensor &gamma,
                       double epsilon) {
    if (!input || input->ndim() == 0 || !gamma || gamma->shape() != infinilm::runtime::Shape{input->shape().back()}) {
        throw std::invalid_argument(
            "DeepSeek V4 fused RMSNorm quantization geometry is invalid");
    }
    size_t rows = 1;
    for (size_t dim = 0; dim + 1 < input->ndim(); ++dim) {
        rows *= input->shape()[dim];
    }
    const size_t columns = input->shape().back();
    auto flat = input->view({rows, columns});
    auto packed = infinilm::runtime::Tensor::empty(
        runtime, flat->shape(), infinilm::runtime::DataType::kInt8);
    auto scale = infinilm::runtime::Tensor::empty(
        runtime, {rows}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::RmsNormDynamicQuant>(
        runtime,
        infini::ops::RmsNormDynamicQuant::DefaultConfig(runtime.device().type()),
        flat,
        gamma,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        epsilon,
        packed,
        scale);
    return {packed, scale->view({rows, 1})};
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
normalize_attention_input(infinilm::runtime::Runtime &runtime,
                          const infinilm::runtime::Tensor &input,
                          const infinilm::layers::RMSNorm &norm) {
    const size_t width = input->shape().back();
    const size_t rows = input->numel() / width;
    auto packed = infinilm::runtime::Tensor::empty(
        runtime, {rows, width}, infinilm::runtime::DataType::kInt8);
    auto scale = infinilm::runtime::Tensor::empty(
        runtime, {rows, 1}, infinilm::runtime::DataType::kFloat32);

    const auto device_type = runtime.device().type();
    const auto gamma = norm.weight();
    using FusedNorm = infini::ops::RmsNormTokenQuantI8;
    using infinilm::execution::detail::view;
    if (rows > 0 && rows <= 32 && input->is_contiguous()
        && !FusedNorm::active_implementation_indices(device_type).empty()) {
        const auto config = FusedNorm::DefaultConfig(device_type);
        auto normalized = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
        auto x = input->view({rows, width});
        auto out = normalized->view({rows, width});
        if (FusedNorm::CanMake(config, view(x), view(gamma), norm.eps(), view(out), view(packed), view(scale))) {
            infinilm::execution::submit<FusedNorm>(runtime, config, x, gamma, norm.eps(), out, packed, scale);
            return {normalized, packed, scale};
        }
    }

    // Preserve normalized activations for the BF16 compressor and indexer.
    auto normalized = norm.forward(runtime, input);
    infinilm::execution::submit<infini::ops::PerChannelQuantI8>(
        runtime, infini::ops::PerChannelQuantI8::DefaultConfig(device_type),
        normalized->view({rows, width}), packed, scale);
    return {normalized, packed, scale};
}

std::shared_ptr<infinilm::layers::RoPE> make_deepseek_v4_rope(
    infinilm::runtime::Runtime &runtime,
    const std::shared_ptr<infinilm::config::ModelConfig> &config,
    bool compressed) {
    const size_t head_dim = config->get<size_t>("head_dim");
    const size_t rotary_dim = config->get_or<size_t>("qk_rope_head_dim", 64);
    size_t max_pos = config->get_or<size_t>("max_position_embeddings", 4096);
    if (const char *override_value = std::getenv("INFINILM_V4_ROPE_CACHE_LEN")) {
        const auto requested = std::stoull(override_value);
        if (requested == 0 || requested > max_pos) {
            throw std::invalid_argument("INFINILM_V4_ROPE_CACHE_LEN is out of range");
        }
        max_pos = static_cast<size_t>(requested);
    }
    const double theta = compressed
                           ? config->get_or<double>("compress_rope_theta", 160000.0)
                           : config->get_or<double>("rope_theta", 10000.0);
    auto scaling = infinilm::layers::rotary_embedding::make_scaling_config(config);
    return std::make_shared<infinilm::layers::RoPE>(
        runtime, head_dim, rotary_dim, max_pos, theta,
        infinilm::layers::RoPE::Algo::GPT_J, config->get_dtype(),
        runtime.device(), std::move(scaling), std::nullopt, false, true);
}

void apply_v4_partial_rope(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const std::shared_ptr<infinilm::layers::RoPE> &rope,
    infinilm::global_state::ForwardContext &forward_context,
    size_t start_position,
    const infinilm::runtime::Tensor &positions,
    bool inverse) {
    if (!x || x->ndim() != 3 || !rope) {
        throw std::invalid_argument(
            "DeepseekV4 partial RoPE expects [tokens, heads, head_dim]");
    }
    const size_t tokens = x->size(0);
    const size_t head_dim = x->size(2);
    const size_t rotary_dim = rope->rotary_dim();
    if (rope->interleaved_cos_cache()->size(0) < tokens
        || rotary_dim > head_dim
        || start_position + tokens
               > rope->interleaved_cos_cache()->size(0)) {
        throw std::invalid_argument(
            "DeepseekV4 partial RoPE cache range is invalid");
    }
    // Graph replay cannot rebind the address of a cache narrow view, so route
    // RoPE tables through stable holders refreshed at the current position.
    auto &states = forward_context.deepseek_v4_rope;
    auto [state_it, inserted] = states.try_emplace(
        std::make_pair(reinterpret_cast<size_t>(rope.get()), tokens),
        std::make_shared<infinilm::global_state::DeepseekV4RopeState>());
    auto state = state_it->second;
    if (inserted || !state->cos || !state->sin || !state->inverse_sin) {
        state->cos = infinilm::runtime::Tensor::empty(
            runtime, {tokens, 1, 1, rotary_dim}, rope->dtype());
        state->sin = infinilm::runtime::Tensor::empty(
            runtime, state->cos->shape(), rope->dtype());
        state->inverse_sin = infinilm::runtime::Tensor::empty(
            runtime, state->cos->shape(), rope->dtype());
        state->refresh =
            [runtime_ptr = &runtime,
             rope,
             cos = state->cos,
             sin = state->sin,
             inverse_sin = state->inverse_sin,
             tokens](size_t start) mutable {
                const auto &cos_cache = rope->interleaved_cos_cache();
                const auto &sin_cache = rope->interleaved_sin_cache();
                const auto &inverse_sin_cache = rope->interleaved_inverse_sin_cache();
                if (!cos_cache || !sin_cache || !inverse_sin_cache
                    || start + tokens > cos_cache->size(0)) {
                    throw std::invalid_argument(
                        "DeepseekV4 RoPE replay cache range is invalid");
                }
                const size_t rotary_dim = rope->rotary_dim();
                if (std::getenv("INFINILM_LOG_ROPE") != nullptr) {
                    std::fprintf(stderr,
                                 "V4_ROPE_REFRESH rows=%zu start=%zu\n",
                                 tokens, start);
                }
                cos->copy_from(
                    *runtime_ptr,
                    cos_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
                sin->copy_from(
                    *runtime_ptr,
                    sin_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
                inverse_sin->copy_from(
                    *runtime_ptr,
                    inverse_sin_cache->narrow({{0, start, tokens}})
                        ->view({{tokens, 1, 1, rotary_dim}}));
            };
    }
    const bool gather_positions = positions
                               && positions->numel() == tokens && tokens > 1
                               && positions->dtype() == infinilm::runtime::DataType::kInt64
                               && std::getenv("INFINILM_DISABLE_ROPE_GATHER") == nullptr;
    state->device_gathered = gather_positions;
    if (gather_positions) {
        // Batch decode places each row at an independent sequence position;
        // gather once per rope type and reuse the rows across all layers.
        if (!state->gathered_this_forward) {
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                positions, rope->interleaved_cos_cache(),
                state->cos->view({tokens, rotary_dim}));
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                positions, rope->interleaved_sin_cache(),
                state->sin->view({tokens, rotary_dim}));
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                positions, rope->interleaved_inverse_sin_cache(),
                state->inverse_sin->view({tokens, rotary_dim}));
            state->gathered_this_forward = true;
        }
    } else if (runtime.graphCaptureState()
               == infinilm::execution::graph::GraphManager::CaptureState::
                   kInactive) {
        // EAGER: use cache views directly. Zero-copy, zero-H2D.
        // Concurrent H2D from multiple rank workers triggers ACL 507015.
        const auto &cache = inverse
                              ? rope->interleaved_inverse_sin_cache()
                              : rope->interleaved_sin_cache();
        auto eager_cos = rope->interleaved_cos_cache()
                             ->narrow({{0, start_position, tokens}})
                             ->view({tokens, 1, 1, rotary_dim});
        auto eager_sin = cache
                             ->narrow({{0, start_position, tokens}})
                             ->view({tokens, 1, 1, rotary_dim});
        auto eager_x4 = x->view({tokens, 1, x->size(1), head_dim});
        infinilm::execution::submit<infini::ops::InplacePartialRotaryMul>(
            runtime,
            infini::ops::InplacePartialRotaryMul::DefaultConfig(runtime.device().type()),
            eager_x4,
            eager_cos,
            eager_sin,
            int64_t{1},
            static_cast<int64_t>(head_dim - rotary_dim),
            static_cast<int64_t>(head_dim),
            false);
        return;
    }
    const auto &cos = state->cos;
    const auto &sin = inverse ? state->inverse_sin : state->sin;
    auto x4 = x->view({tokens, 1, x->size(1), head_dim});
    infinilm::execution::submit<infini::ops::InplacePartialRotaryMul>(
        runtime,
        infini::ops::InplacePartialRotaryMul::DefaultConfig(runtime.device().type()),
        x4,
        cos,
        sin,
        int64_t{1},
        static_cast<int64_t>(head_dim - rotary_dim),
        static_cast<int64_t>(head_dim),
        false);
}

infinilm::runtime::Tensor shared_kv_view(const infinilm::runtime::Tensor &cache) {
    return cache->ndim() == 4 ? cache : cache->narrow({{0, 0, 1}})->squeeze(0);
}

void update_shared_kv_cache(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &kv,
    infinilm::runtime::Tensor &cache,
    const infinilm::runtime::Tensor &slot_mapping,
    bool masked_slots = false) {
    if (!cache || (cache->ndim() != 4 && (cache->ndim() != 5 || cache->size(0) != 2))) {
        throw std::invalid_argument("DeepseekV4 sliding-window cache is invalid");
    }
    if (cache->ndim() == 4) {
        const size_t tokens = slot_mapping->size(0);
        if (tokens != 0) {
            const size_t heads = cache->size(2);
            const size_t head_dim = cache->size(3);
            using Scatter = infini::ops::ScatterNdUpdateV2;
            infinilm::execution::submit<Scatter>(
                runtime, Scatter::DefaultConfig(runtime.device().type()),
                cache->view({cache->size(0) * cache->size(1), heads, head_dim}),
                slot_mapping->view({tokens, 1}), kv->view({tokens, heads, head_dim}));
            INFINILM_TRACE_OP(PagedCaching, cache);
        }
        return;
    }
    auto k_cache = cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache = cache->narrow({{0, 1, 1}})->squeeze(0);
    auto config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache, v_cache, kv, kv, slot_mapping);
    if (!config) {
        return;
    }
    const infini::ops::Tensor scale{
        nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
    infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *config,
        kv, kv, slot_mapping, scale, scale,
        std::string{masked_slots && runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                        ? "auto_masked"
                        : "auto"},
        k_cache, v_cache);
    INFINILM_TRACE_OP(PagedCaching, k_cache);
}

infinilm::runtime::Tensor sparse_shared_kv_attention(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &kv,
    size_t layer_idx,
    size_t local_heads,
    size_t head_dim,
    const infinilm::runtime::Tensor &sinks,
    infinilm::global_state::ForwardContext &forward_context) {
    auto &metadata = forward_context.attn_metadata;
    if (!metadata.input_offsets || !metadata.cu_seqlens
        || !metadata.total_sequence_lengths || !metadata.block_tables
        || !metadata.slot_mapping) {
        throw std::invalid_argument(
            "DeepseekV4 sparse attention requires paged sequence metadata");
    }
    const size_t index = cache_index(layer_idx, CacheSlot::SlidingWindow);
    if (index >= forward_context.kv_cache_vec.size()
        || !forward_context.kv_cache_vec[index]) {
        throw std::invalid_argument("DeepseekV4 sliding-window cache is missing");
    }
    auto &cache = forward_context.kv_cache_vec[index];
    update_shared_kv_cache(runtime, kv, cache, *metadata.slot_mapping,
                           metadata.masked_kv_slots);
    auto ori_kv = shared_kv_view(cache);
    const size_t past = metadata.first_past_sequence_length.value_or(0);
    const size_t block_size = ori_kv->size(1);
    const size_t max_query = metadata.max_query_length != 0
                               ? metadata.max_query_length
                               : query->size(0);
    const size_t table_capacity = metadata.block_tables.value()->size(1) * block_size;
    const size_t max_kv = metadata.max_sequence_length != 0
                            ? metadata.max_sequence_length
                            : table_capacity;

    auto empty_i32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kInt32);
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    auto query_lengths = metadata.input_offsets.value()
                             ->narrow({{0, 1, requests}})
                             ->contiguous(runtime);
    const bool packed_decode = requests > 1 && query->size(0) == requests;
    const bool prefill_cu_seqlens = requests > 1 ? !packed_decode : past == 0;
    const bool packed_verify = forward_context.deepseek_v4_qli_metadata.count(kDeepseekV4PackedVerifyQliKey) != 0;
    const bool packed_decode_layout = metadata.packed_mtp_draft
                                   || (packed_verify
                                       && (std::getenv("INFINILM_DSV4_MTP_VENDOR_METADATA") != nullptr
                                           || std::getenv("INFINILM_DSV4_MTP_PACKED_SAS_DECODE") != nullptr));
    auto cu_seqlens_ori_kv = !packed_decode_layout && prefill_cu_seqlens
                               ? *metadata.input_offsets
                               : empty_i32;
    // The vendor decode contract derives query lengths from cu_seqlens_q and
    // requires seqused_q to stay empty; non-empty seqused_q marks varlen
    // prefill and rejects batched decode metadata.
    const auto &seqused_q = static_cast<const infinilm::runtime::Tensor &>(empty_i32);
    auto &sas_states = forward_context.deepseek_v4_sas_metadata;
    auto [sas_state_it, sas_inserted] = sas_states.try_emplace(
        size_t{1},
        std::make_shared<
            infinilm::global_state::DeepseekV4SasMetadataState>());
    auto sas_state = sas_state_it->second;
    if (sas_inserted || !sas_state->tensor) {
        sas_state->tensor = infinilm::runtime::Tensor::empty(
            runtime, {1024}, infinilm::runtime::DataType::kInt32);
    }
    if (!sas_state->ready) {
        infinilm::execution::submit<infini::ops::SparseAttnSharedkvMetadata>(
            runtime,
            infini::ops::SparseAttnSharedkvMetadata::DefaultConfig(runtime.device().type()),
            *metadata.input_offsets,
            cu_seqlens_ori_kv,
            empty_i32,
            seqused_q,
            *metadata.total_sequence_lengths,
            static_cast<int64_t>(local_heads),
            int64_t{1},
            static_cast<int64_t>(head_dim),
            static_cast<int64_t>(requests),
            static_cast<int64_t>(max_query),
            static_cast<int64_t>(max_kv),
            int64_t{0},
            int64_t{0},
            int64_t{1},
            int64_t{4},
            int64_t{3},
            int64_t{127},
            int64_t{0},
            std::string{"TND"},
            std::string{"PA_ND"},
            true,
            false,
            sas_state->tensor);
        sas_state->ready = true;
    }
    auto sas_metadata = sas_state->tensor;

    auto output = infinilm::runtime::Tensor::empty(
        runtime, query->shape(), query->dtype());
    infinilm::execution::submit<infini::ops::SparseAttnSharedkv>(
        runtime,
        infini::ops::SparseAttnSharedkv::DefaultConfig(runtime.device().type()),
        query,
        std::optional<infinilm::runtime::Tensor>{ori_kv},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{*metadata.block_tables},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{*metadata.input_offsets},
        std::optional<infinilm::runtime::Tensor>{cu_seqlens_ori_kv},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{*metadata.total_sequence_lengths},
        std::optional<infinilm::runtime::Tensor>{sinks},
        std::optional<infinilm::runtime::Tensor>{sas_metadata},
        1.0 / std::sqrt(static_cast<double>(head_dim)),
        int64_t{1},
        int64_t{4},
        int64_t{3},
        static_cast<int64_t>(ori_kv->stride(0)),
        int64_t{0},
        int64_t{127},
        int64_t{0},
        std::string{"TND"},
        std::string{"PA_ND"},
        false,
        output,
        std::optional<infinilm::runtime::Tensor>{});
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, output);
    return output;
}

infinilm::runtime::Tensor make_indexer_hadamard(
    infinilm::runtime::Runtime &runtime, size_t width) {
    if (width == 0 || (width & (width - 1)) != 0) {
        throw std::invalid_argument("DeepseekV4 indexer Hadamard width must be a power of two");
    }
    std::vector<uint16_t> entries(width * width);
    entries.front() = uint16_t{0x3f80};
    for (size_t dim = 1; dim < width; dim *= 2) {
        for (size_t row = 0; row < dim; ++row) {
            for (size_t column = 0; column < dim; ++column) {
                const auto value = entries[row * width + column];
                entries[row * width + dim + column] = value;
                entries[(dim + row) * width + column] = value;
                entries[(dim + row) * width + dim + column] = value ^ uint16_t{0x8000};
            }
        }
    }
    auto matrix = infinilm::runtime::Tensor::empty_parameter(
        runtime, {width, width}, infinilm::runtime::DataType::kBFloat16);
    runtime.memcpyH2DBatch({{matrix->data(), entries.data(), matrix->nbytes()}});
    return matrix;
}

infinilm::runtime::Tensor scale_indexer_input(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    double scale) {
    auto output = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    using Scale = infini::ops::Mul;
    infinilm::execution::submit<Scale>(
        runtime, Scale::DefaultConfig(runtime.device().type()), input, scale, output);
    return output;
}

infinilm::runtime::Tensor rotate_indexer_input(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &hadamard) {
    auto projected = infinilm::layers::linear::dense_projection(
        runtime, input, hadamard, std::nullopt);
    return scale_indexer_input(runtime, projected, 1.0 / std::sqrt(input->shape().back()));
}

void quantize_indexer_input(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &packed, const infinilm::runtime::Tensor &scale,
    bool vendor_quant) {
    const auto device = runtime.device().type();
    if (vendor_quant) {
        using DynamicQuant = infini::ops::DynamicQuantI8;
        infinilm::execution::submit<DynamicQuant>(
            runtime, DynamicQuant::DefaultConfig(device),
            input, packed, scale->view({input->size(0)}));
    } else {
        using TokenQuant = infini::ops::PerChannelQuantI8;
        infinilm::execution::submit<TokenQuant>(
            runtime, TokenQuant::DefaultConfig(device), input, packed, scale);
    }
}

using V4ProjectionTask = std::function<void()>;
using V4ParallelProjection = std::function<void(
    const V4ProjectionTask &, const V4ProjectionTask &, const V4ProjectionTask &)>;

template <class ProjectQuery, class ProjectWeights>
infinilm::runtime::Tensor compressed_sparse_shared_kv_attention(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &kv,
    const infinilm::runtime::Tensor &hidden_states,
    const ProjectQuery &project_query,
    const ProjectWeights &project_weights,
    const infinilm::runtime::Tensor &indexer_hadamard,
    size_t layer_idx,
    size_t local_heads,
    size_t head_dim,
    size_t compress_ratio,
    size_t indexer_heads,
    size_t indexer_head_dim,
    size_t index_topk,
    const infinilm::runtime::Tensor &sinks,
    const infinilm::runtime::Tensor &compressor_ape,
    const infinilm::runtime::Tensor &compressor_wkv,
    const infinilm::runtime::Tensor &compressor_wgate,
    const infinilm::runtime::Tensor &compressor_norm,
    const infinilm::runtime::Tensor &indexer_ape,
    const infinilm::runtime::Tensor &indexer_wkv,
    const infinilm::runtime::Tensor &indexer_wgate,
    const infinilm::runtime::Tensor &indexer_norm,
    const std::shared_ptr<infinilm::layers::RoPE> &rope,
    infinilm::global_state::ForwardContext &forward_context, bool shared_kv_written,
    const V4ParallelProjection &parallel_projection) {
    if (compress_ratio != 4 && compress_ratio != 128) {
        throw std::invalid_argument("DeepseekV4 compressed attention requires ratio 4 or 128");
    }
    auto &metadata = forward_context.attn_metadata;
    if (!metadata.input_offsets || !metadata.past_sequence_lengths
        || !metadata.total_sequence_lengths || !metadata.block_tables
        || !metadata.slot_mapping) {
        throw std::invalid_argument(
            "DeepseekV4 compressed attention requires paged sequence metadata");
    }
    const size_t requests = metadata.total_sequence_lengths.value()->size(0);
    const auto &compressed_block_table = compress_ratio == 4
                                           ? (metadata.ratio4_block_tables
                                                  ? *metadata.ratio4_block_tables
                                                  : metadata.block_tables.value())
                                           : (metadata.ratio128_block_tables
                                                  ? *metadata.ratio128_block_tables
                                                  : metadata.block_tables.value());
    const auto &state_block_table = compress_ratio == 4
                                      ? (metadata.state4_block_tables
                                             ? *metadata.state4_block_tables
                                             : metadata.block_tables.value())
                                      : (metadata.state128_block_tables
                                             ? *metadata.state128_block_tables
                                             : metadata.block_tables.value());

    auto &ori_cache_storage = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::SlidingWindow));
    auto &cmp_cache_storage = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::CompressedKv));
    auto &state_cache = forward_context.kv_cache_vec.at(
        cache_index(layer_idx, CacheSlot::CompressorState));
    if (!ori_cache_storage || !cmp_cache_storage || !state_cache) {
        throw std::invalid_argument("DeepseekV4 compressed attention cache is missing");
    }
    if (!shared_kv_written) {
        update_shared_kv_cache(runtime, kv, ori_cache_storage, *metadata.slot_mapping);
    }
    auto ori_kv = shared_kv_view(ori_cache_storage);
    auto cmp_kv = shared_kv_view(cmp_cache_storage);
    const size_t block_size = cmp_kv->size(1);
    const auto &exact_rows = compress_ratio == 4
                               ? metadata.compressed_rows_ratio4
                               : metadata.compressed_rows_ratio128;
    // The vendor op tiles from the input shape and needs this output capacity,
    // including steps that update state without finishing a compression group.
    const size_t tokens = parallel_projection ? hidden_states->size(1) : query->size(0);
    const size_t rows = std::max<size_t>(
        1, std::min(tokens, tokens / compress_ratio + requests));
    const bool skip_compressed_scatter = exact_rows.has_value() && exact_rows.value() == 0;
    if (!rope || !rope->interleaved_cos_cache()
        || !rope->interleaved_sin_cache()) {
        throw std::invalid_argument("DeepseekV4 compressor requires interleaved RoPE caches");
    }
    auto &compressor_states = forward_context.deepseek_v4_compressor_metadata;
    auto [compressor_state_it, compressor_inserted] = compressor_states.try_emplace(
        compress_ratio,
        std::make_shared<infinilm::global_state::
                             DeepseekV4CompressorMetadataState>());
    auto compressor_state = compressor_state_it->second;
    const bool compressor_shape_valid = compressor_state->cos
                                     && compressor_state->cos->shape()
                                            == infinilm::runtime::Shape{
                                                rows, 1, 1, rope->rotary_dim()}
                                     && compressor_state->sin && compressor_state->sin->shape() == compressor_state->cos->shape() && compressor_state->slots && compressor_state->slots->shape() == infinilm::runtime::Shape{rows, 2};
    if (compressor_inserted || !compressor_shape_valid) {
        compressor_state->cos = infinilm::runtime::Tensor::empty(
            runtime, {rows, 1, 1, rope->rotary_dim()}, rope->dtype());
        compressor_state->sin = infinilm::runtime::Tensor::empty(
            runtime, compressor_state->cos->shape(), rope->dtype());
        compressor_state->slots = infinilm::runtime::Tensor::empty(
            runtime, {rows, 2}, infinilm::runtime::DataType::kInt32);
    }
    const auto &compress_cos = compressor_state->cos;
    const auto &compress_sin = compressor_state->sin;
    const auto &compress_slots = compressor_state->slots;
    if (!compressor_state->ready) {
        infinilm::execution::submit<infini::ops::CompressorMetadata>(
            runtime,
            infini::ops::CompressorMetadata::DefaultConfig(runtime.device().type()),
            rope->interleaved_cos_cache(),
            rope->interleaved_sin_cache(),
            *metadata.input_offsets,
            *metadata.past_sequence_lengths,
            compressed_block_table,
            static_cast<int64_t>(block_size),
            int64_t{2},
            static_cast<int64_t>(compress_ratio),
            static_cast<int64_t>(requests),
            compress_cos,
            compress_sin,
            compress_slots);
        compressor_state->ready = true;
    }

    const size_t coff = compressor_wkv->size(0) / head_dim;
    if ((coff != 1 && coff != 2)
        || compressor_wkv->size(0) != compressor_wgate->size(0)) {
        throw std::invalid_argument("DeepseekV4 compressor projection shape is invalid");
    }
    const bool exhaustive = compress_ratio == 4 && metadata.exhaustive_indices;
    const bool pipeline_indexer = compress_ratio == 4 && shared_kv_written
                               && indexer_hadamard && (!skip_compressed_scatter || parallel_projection)
                               && std::getenv("INFINILM_DSV4_INDEXER_AUX_STREAM") != nullptr;
    infinilm::runtime::Tensor indexer_query, indexer_weights;
    auto compressed_kv = infinilm::runtime::Tensor::empty(
        runtime, {rows, head_dim}, parallel_projection ? hidden_states->dtype() : query->dtype());
    auto flat_hidden = hidden_states->view(
        {hidden_states->numel() / hidden_states->shape().back(),
         hidden_states->shape().back()});
    const auto compress_main = [&] {
        infinilm::execution::submit<infini::ops::Compressor>(
            runtime,
            infini::ops::Compressor::DefaultConfig(runtime.device().type()),
            flat_hidden,
            compressor_wkv,
            compressor_wgate,
            state_cache,
            compressor_ape,
            compressor_norm,
            compress_sin->view({rows, rope->rotary_dim()}),
            compress_cos->view({rows, rope->rotary_dim()}),
            state_block_table,
            *metadata.input_offsets,
            *metadata.past_sequence_lengths,
            static_cast<int64_t>(rope->rotary_dim()),
            static_cast<int64_t>(compress_ratio),
            static_cast<int64_t>(coff),
            1e-6,
            int64_t{2},
            int64_t{1},
            compressed_kv);
    };
    const auto scatter_main = [&] {
        if (!skip_compressed_scatter) {
            infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
                runtime, infini::ops::ScatterNdUpdateV2::DefaultConfig(runtime.device().type()),
                cmp_kv, compress_slots, compressed_kv);
        }
    };
    // In one-token decode, the index and attention compressors read the
    // same immutable input and update disjoint caches. Keep index writes
    // on the KV branch even when this step finishes a compression group.
    const bool joint = parallel_projection && pipeline_indexer && !exhaustive
                    && (skip_compressed_scatter || tokens == requests);
    if (parallel_projection && !joint) {
        // The compressor reads hidden states, not projected queries or sliding
        // KV. Both writes must finish before attention reads the two caches.
        parallel_projection([&] {
            compress_main();
            scatter_main();
        },
                            {}, {});
    } else if (!pipeline_indexer) {
        compress_main();
        scatter_main();
    }
    if (compress_ratio == 4 && !pipeline_indexer && !exhaustive) {
        indexer_query = project_query();
        indexer_weights = project_weights();
    }

    auto empty_i32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kInt32);
    auto empty_f32 = infinilm::runtime::Tensor::empty(
        runtime, {0}, infinilm::runtime::DataType::kFloat32);
    auto query_lengths = metadata.input_offsets.value()
                             ->narrow({{0, 1, requests}})
                             ->contiguous(runtime);
    const bool packed_decode = requests > 1 && tokens == requests;
    const bool prefill_cu_seqlens = requests > 1
                                      ? !packed_decode
                                      : metadata.first_past_sequence_length.value_or(0) == 0;
    const bool packed_verify = forward_context.deepseek_v4_qli_metadata.count(kDeepseekV4PackedVerifyQliKey) != 0;
    const bool packed_decode_layout = packed_verify
                                   && (std::getenv("INFINILM_DSV4_MTP_VENDOR_METADATA") != nullptr
                                       || std::getenv("INFINILM_DSV4_MTP_PACKED_SAS_DECODE") != nullptr);
    auto cu_seqlens_ori_kv = !packed_decode_layout && prefill_cu_seqlens
                               ? *metadata.input_offsets
                               : empty_i32;
    const auto &seqused_q = static_cast<const infinilm::runtime::Tensor &>(empty_i32);
    const size_t max_query = metadata.max_query_length != 0
                               ? metadata.max_query_length
                               : tokens;
    const size_t table_capacity = compressed_block_table->size(1) * block_size;
    const size_t max_kv = metadata.max_sequence_length != 0
                            ? metadata.max_sequence_length
                            : table_capacity;
    infinilm::runtime::Tensor compressed_sparse_indices = empty_i32;
    if (compress_ratio == 4) {
        auto &indexer_state_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerState));
        auto &indexer_key_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerKey));
        auto &indexer_scale_cache = forward_context.kv_cache_vec.at(
            cache_index(layer_idx, CacheSlot::IndexerScale));
        if (!indexer_state_cache
            || !indexer_key_cache || !indexer_scale_cache
            || !indexer_ape || !indexer_wkv || !indexer_wgate || !indexer_norm) {
            throw std::invalid_argument("DeepseekV4 ratio-4 indexer state is incomplete");
        }
        const size_t indexer_coff = indexer_wkv->size(0) / indexer_head_dim;
        if ((indexer_coff != 1 && indexer_coff != 2)
            || indexer_wkv->size(0) != indexer_wgate->size(0)) {
            throw std::invalid_argument("DeepseekV4 indexer compressor shape is invalid");
        }
        auto indexer_kv = infinilm::runtime::Tensor::empty(
            runtime, {rows, indexer_head_dim}, hidden_states->dtype());
        const auto device = runtime.device().type();
        const bool vendor_quant = static_cast<bool>(indexer_hadamard);
        auto indexer_query_i8_flat = infinilm::runtime::Tensor::empty(
            runtime, {tokens * indexer_heads, indexer_head_dim}, infinilm::runtime::DataType::kInt8);
        auto indexer_query_scale_f16 = infinilm::runtime::Tensor::empty(
            runtime, {tokens * indexer_heads, 1}, infinilm::runtime::DataType::kFloat16);
        infinilm::runtime::Tensor indexer_weight_input, query_input;

        auto indexer_key = indexer_kv;
        const auto prepare_keys = [&] {
            infinilm::execution::submit<infini::ops::Compressor>(
                runtime,
                infini::ops::Compressor::DefaultConfig(runtime.device().type()),
                flat_hidden,
                indexer_wkv,
                indexer_wgate,
                indexer_state_cache,
                indexer_ape,
                indexer_norm,
                compress_sin->view({rows, rope->rotary_dim()}),
                compress_cos->view({rows, rope->rotary_dim()}),
                state_block_table,
                *metadata.input_offsets,
                *metadata.past_sequence_lengths,
                static_cast<int64_t>(rope->rotary_dim()),
                static_cast<int64_t>(compress_ratio),
                static_cast<int64_t>(indexer_coff),
                1e-6,
                int64_t{2},
                int64_t{1},
                indexer_kv);

            if (vendor_quant && !skip_compressed_scatter) {
                indexer_key = rotate_indexer_input(runtime, indexer_kv, indexer_hadamard);
            }
        };
        if (!pipeline_indexer) {
            prepare_keys();
        }
        const auto rotate_queries = [&] {
            if (pipeline_indexer) {
                indexer_query = project_query();
            }
            if (!indexer_query || indexer_query->shape() != infinilm::runtime::Shape{query->size(0), indexer_heads, indexer_head_dim}) {
                throw std::invalid_argument("DeepseekV4 indexer query shape is invalid");
            }
            query_input = indexer_query->view({query->size(0) * indexer_heads, indexer_head_dim});
            if (vendor_quant) {
                query_input = rotate_indexer_input(runtime, query_input, indexer_hadamard);
            }
        };
        const auto process_weights = [&] {
            if (!indexer_weights || indexer_weights->shape() != infinilm::runtime::Shape{tokens, indexer_heads}) {
                throw std::invalid_argument("DeepseekV4 indexer weight shape is invalid");
            }
            indexer_weight_input = vendor_quant
                                     ? scale_indexer_input(runtime, indexer_weights, 1.0 / std::sqrt(static_cast<double>(indexer_heads * indexer_head_dim)))
                                     : indexer_weights;
        };
        const auto quantize_queries = [&] {
            auto scale = infinilm::runtime::Tensor::empty(
                runtime, indexer_query_scale_f16->shape(), infinilm::runtime::DataType::kFloat32);
            quantize_indexer_input(
                runtime, query_input, indexer_query_i8_flat, scale, vendor_quant);
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infini::ops::Cast::DefaultConfig(device),
                scale, indexer_query_scale_f16);
        };

        const auto update_keys = [&] {
            if (skip_compressed_scatter) {
                return;
            }
            auto key_i8 = infinilm::runtime::Tensor::empty(
                runtime, indexer_key->shape(), infinilm::runtime::DataType::kInt8);
            auto scale_f32 = infinilm::runtime::Tensor::empty(
                runtime, {rows, 1}, infinilm::runtime::DataType::kFloat32);
            auto scale_f16 = infinilm::runtime::Tensor::empty(
                runtime, scale_f32->shape(), infinilm::runtime::DataType::kFloat16);
            quantize_indexer_input(runtime, indexer_key, key_i8, scale_f32, vendor_quant);
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infini::ops::Cast::DefaultConfig(device), scale_f32, scale_f16);
            const auto scatter_config = infini::ops::ScatterNdUpdateV2::DefaultConfig(device);
            infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
                runtime, scatter_config, indexer_key_cache, compress_slots, key_i8);
            infinilm::execution::submit<infini::ops::ScatterNdUpdateV2>(
                runtime, scatter_config, indexer_scale_cache, compress_slots, scale_f16);
        };

        const auto write_index = [&] {
            prepare_keys();
            update_keys();
        };
        const auto write_compressed = [&] {
            compress_main();
            scatter_main();
        };
        if (exhaustive) {
            // Future steps can still need both caches after the top-k boundary.
            if (pipeline_indexer) {
                runtime.recordGraphParallelBranches(write_index, write_compressed);
            } else {
                update_keys();
            }
            compressed_sparse_indices = metadata.exhaustive_indices;
        } else {
            infinilm::runtime::Tensor indexer_weights_f16;
            const auto prepare_weights = [&] {
                if (pipeline_indexer) {
                    indexer_weights = project_weights();
                }
                process_weights();
                indexer_weights_f16 = infinilm::runtime::Tensor::empty(
                    runtime, indexer_weights->shape(), infinilm::runtime::DataType::kFloat16);
                infinilm::execution::submit<infini::ops::Cast>(
                    runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
                    indexer_weight_input, indexer_weights_f16);
            };
            const auto prepare_queries = [&] {
                rotate_queries();
                if (!joint) {
                    prepare_weights();
                }
                quantize_queries();
            };
            if (joint) {
                // The weights depend only on the input hidden states. Schedule
                // them on the compressor stream while the query branch waits
                // for its Q-latent. All three branches join before QLI.
                const auto compressed_and_weights = [&] {
                    write_compressed();
                    prepare_weights();
                };
                parallel_projection(compressed_and_weights, write_index, prepare_queries);
            } else if (pipeline_indexer) {
                // QLI needs the new index keys, but the query projection and
                // quantization can run before those writes finish.
                runtime.recordGraphParallelBranches(write_index, prepare_queries);
            } else if (vendor_quant && runtime.isGraphRecording() && !skip_compressed_scatter
                       && std::getenv("INFINILM_DSV4_INDEXER_AUX_STREAM") != nullptr) {
                runtime.recordGraphParallelBranches(update_keys, prepare_queries);
            } else {
                prepare_queries();
                update_keys();
            }

            auto vendor_qli = [&] {
                auto result = infinilm::runtime::Tensor::empty(
                    runtime, {size_t{1024}}, infinilm::runtime::DataType::kInt32);
                infinilm::execution::submit<
                    infini::ops::QuantLightningIndexerMetadataInfinilm>(
                    runtime,
                    infini::ops::QuantLightningIndexerMetadataInfinilm::DefaultConfig(
                        runtime.device().type()),
                    query_lengths,
                    *metadata.total_sequence_lengths,
                    static_cast<int64_t>(indexer_heads),
                    int64_t{1},
                    static_cast<int64_t>(indexer_head_dim),
                    int64_t{0},
                    int64_t{0},
                    static_cast<int64_t>(requests),
                    static_cast<int64_t>(packed_decode ? 1 : max_query),
                    static_cast<int64_t>(max_kv),
                    std::string{"TND"},
                    std::string{"PA_BSND"},
                    static_cast<int64_t>(index_topk),
                    int64_t{3},
                    std::numeric_limits<int64_t>::max(),
                    std::numeric_limits<int64_t>::max(),
                    int64_t{4},
                    result);
                return result;
            };
            infinilm::runtime::Tensor qli_metadata;
            if (packed_verify) {
                // Same cumulative Q offsets, actual key lengths and shared QLI
                // schedule as vLLM Ascend decode.
                auto &state = forward_context.deepseek_v4_qli_metadata.at(kDeepseekV4PackedVerifyQliKey);
                if (!state->tensor) {
                    state->tensor = vendor_qli();
                }
                qli_metadata = state->tensor;
            } else if (packed_decode && requests <= kQliPerRequestLimit
                       && std::getenv("INFINILM_DSV4_PER_REQUEST_DECODE_QLI")) {
                // Each packed decode row belongs to a different request.
                // Retain a schedule distinct from single-request prefill with
                // the same total number of query tokens.
                auto &states = forward_context.deepseek_v4_qli_metadata;
                auto [entry, created] = states.try_emplace(
                    kPackedDecodeQliKeyBase + requests - 1,
                    std::make_shared<infinilm::global_state::DeepseekV4QliMetadataState>());
                if (created) {
                    const auto &schedule = per_request_qli_schedule(requests);
                    // Keep static replay inputs out of the graph scratch pool.
                    entry->second->tensor = infinilm::runtime::Tensor::empty_parameter(
                        runtime, {schedule.size()}, infinilm::runtime::DataType::kInt32);
                    runtime.memcpyH2D(entry->second->tensor->data(), schedule.data(),
                                      entry->second->tensor->nbytes());
                }
                qli_metadata = entry->second->tensor;
            } else if (requests == 1) {
                const size_t qli_key_length = metadata.first_total_sequence_length.value_or(max_kv);
                auto &qli_states = forward_context.deepseek_v4_qli_metadata;
                // All ratio-4 layers share identical QLI scheduling geometry. A
                // single stable buffer also lets graph replay refresh it once pe
                // decode step.
                // Key the shared schedule by query rows: each captured decode
                // batch size needs its own host-side scheduling geometry.
                auto [qli_state_it, inserted] = qli_states.try_emplace(
                    query->size(0),
                    std::make_shared<
                        infinilm::global_state::DeepseekV4QliMetadataState>());
                auto qli_state = qli_state_it->second;
                qli_state->query_length = query->size(0);
                const size_t scheduled_query_length = std::getenv("INFINILM_QLI_QUERY1") != nullptr
                                                        ? 1
                                                        : qli_state->query_length;
                if (inserted) {
                    qli_state->tensor = make_qli_metadata(
                        runtime, scheduled_query_length, qli_key_length,
                        requests);
                    qli_state->refresh =
                        [runtime_ptr = &runtime,
                         tensor = qli_state->tensor,
                         query_length = scheduled_query_length,
                         requests](
                            size_t key_length) {
                            refresh_qli_metadata(
                                *runtime_ptr, tensor, query_length, key_length,
                                requests);
                        };
                } else if (!qli_state->pre_uploaded
                           && qli_state->last_key_length != qli_key_length
                           && runtime.graphCaptureState()
                                  == infinilm::execution::graph::GraphManager::
                                      CaptureState::kInactive) {
                    // Only refresh when geometry actually changes. Repeated H2D
                    // copies from concurrent rank workers trigger ACL 507015.
                    qli_state->refresh(qli_key_length);
                    qli_state->last_key_length = qli_key_length;
                }
                qli_metadata = qli_state->tensor;
            } else if (std::getenv("INFINILM_ENABLE_VENDOR_QLI") == nullptr) {
                // Batched prefill uses the host schedule; decode took the branch above.
                const size_t qli_key_length = metadata.first_total_sequence_length.value_or(max_kv);
                auto &qli_states = forward_context.deepseek_v4_qli_metadata;
                // Key the shared schedule by query rows: each captured decode
                // batch size needs its own host-side scheduling geometry.
                auto [qli_state_it, inserted] = qli_states.try_emplace(
                    query->size(0),
                    std::make_shared<
                        infinilm::global_state::DeepseekV4QliMetadataState>());
                auto qli_state = qli_state_it->second;
                qli_state->query_length = query->size(0);
                const size_t scheduled_query_length = std::getenv("INFINILM_QLI_QUERY1") != nullptr
                                                        ? 1
                                                        : qli_state->query_length;
                if (inserted) {
                    qli_state->tensor = make_qli_metadata(
                        runtime, scheduled_query_length, qli_key_length,
                        requests);
                    qli_state->refresh =
                        [runtime_ptr = &runtime,
                         tensor = qli_state->tensor,
                         query_length = scheduled_query_length,
                         requests](
                            size_t key_length) {
                            refresh_qli_metadata(
                                *runtime_ptr, tensor, query_length, key_length,
                                requests);
                        };
                }
                qli_metadata = qli_state->tensor;
            } else {
                qli_metadata = vendor_qli();
            }
            compressed_sparse_indices = infinilm::runtime::Tensor::empty(
                runtime, {query->size(0), 1, index_topk},
                infinilm::runtime::DataType::kInt32);
            const auto select_keys = [&] {
                infinilm::execution::submit<infini::ops::QuantLightningIndexerInfinilm>(
                    runtime,
                    infini::ops::QuantLightningIndexerInfinilm::DefaultConfig(runtime.device().type()),
                    indexer_query_i8_flat->view(
                        {query->size(0), indexer_heads, indexer_head_dim}),
                    indexer_key_cache,
                    indexer_weights_f16,
                    indexer_query_scale_f16->view({query->size(0), indexer_heads}),
                    indexer_scale_cache,
                    query_lengths,
                    *metadata.total_sequence_lengths,
                    compressed_block_table,
                    qli_metadata,
                    int64_t{0},
                    int64_t{0},
                    std::string{"TND"},
                    std::string{"PA_BSND"},
                    static_cast<int64_t>(index_topk),
                    int64_t{3},
                    std::numeric_limits<int64_t>::max(),
                    std::numeric_limits<int64_t>::max(),
                    int64_t{4},
                    false,
                    compressed_sparse_indices,
                    empty_f32);
            };
            if (pipeline_indexer && !parallel_projection) {
                // QLI reads the index cache only. Join the distinct main KV
                // write before attention reads the selected compressed rows.
                runtime.recordGraphParallelBranches(write_compressed, select_keys);
            } else {
                select_keys();
            }
        }
    }

    auto &sas_states = forward_context.deepseek_v4_sas_metadata;
    auto [sas_state_it, sas_inserted] = sas_states.try_emplace(
        compress_ratio,
        std::make_shared<
            infinilm::global_state::DeepseekV4SasMetadataState>());
    auto sas_state = sas_state_it->second;
    if (sas_inserted || !sas_state->tensor) {
        sas_state->tensor = infinilm::runtime::Tensor::empty(
            runtime, {1024}, infinilm::runtime::DataType::kInt32);
    }
    if (!sas_state->ready) {
        infinilm::execution::submit<infini::ops::SparseAttnSharedkvMetadata>(
            runtime,
            infini::ops::SparseAttnSharedkvMetadata::DefaultConfig(runtime.device().type()),
            *metadata.input_offsets,
            cu_seqlens_ori_kv,
            empty_i32,
            seqused_q,
            *metadata.total_sequence_lengths,
            static_cast<int64_t>(local_heads),
            int64_t{1},
            static_cast<int64_t>(head_dim),
            static_cast<int64_t>(requests),
            static_cast<int64_t>(max_query),
            static_cast<int64_t>(max_kv),
            int64_t{0},
            compress_ratio == 4 ? static_cast<int64_t>(index_topk) : int64_t{0},
            static_cast<int64_t>(compress_ratio),
            int64_t{4},
            int64_t{3},
            int64_t{127},
            int64_t{0},
            std::string{"TND"},
            std::string{"PA_ND"},
            true,
            true,
            sas_state->tensor);
        sas_state->ready = true;
    }
    auto sas_metadata = sas_state->tensor;

    auto output = infinilm::runtime::Tensor::empty(
        runtime, query->shape(), query->dtype());
    infinilm::execution::submit<infini::ops::SparseAttnSharedkv>(
        runtime,
        infini::ops::SparseAttnSharedkv::DefaultConfig(runtime.device().type()),
        query,
        std::optional<infinilm::runtime::Tensor>{ori_kv},
        std::optional<infinilm::runtime::Tensor>{cmp_kv},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{compressed_sparse_indices},
        std::optional<infinilm::runtime::Tensor>{*metadata.block_tables},
        std::optional<infinilm::runtime::Tensor>{compressed_block_table},
        std::optional<infinilm::runtime::Tensor>{*metadata.input_offsets},
        std::optional<infinilm::runtime::Tensor>{cu_seqlens_ori_kv},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{*metadata.total_sequence_lengths},
        std::optional<infinilm::runtime::Tensor>{sinks},
        std::optional<infinilm::runtime::Tensor>{sas_metadata},
        1.0 / std::sqrt(static_cast<double>(head_dim)),
        static_cast<int64_t>(compress_ratio),
        int64_t{4},
        int64_t{3},
        static_cast<int64_t>(ori_kv->stride(0)),
        static_cast<int64_t>(cmp_kv->stride(0)),
        int64_t{127},
        int64_t{0},
        std::string{"TND"},
        std::string{"PA_ND"},
        false,
        output,
        std::optional<infinilm::runtime::Tensor>{});
    INFINILM_TRACE_OP(MultiheadAttentionVarlen, output);
    return output;
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor, infinilm::runtime::Tensor>
hc_pre(infinilm::runtime::Runtime &runtime,
       const infinilm::runtime::Tensor &x,
       const infinilm::runtime::Tensor &hc_fn,
       const infinilm::runtime::Tensor &hc_scale,
       const infinilm::runtime::Tensor &hc_base,
       int64_t hc_mult, int64_t sinkhorn_iters, double norm_eps, double hc_eps) {
    if (!x || (x->ndim() != 3 && x->ndim() != 4)) {
        throw std::invalid_argument("DeepseekV4 HC input must be rank 3 or 4");
    }
    const auto shape = x->shape();
    const size_t d = shape.back();
    const bool stream_input = x->ndim() == 4;
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    infinilm::runtime::Tensor y, post, comb;
    if (stream_input) {
        if (shape[2] != static_cast<size_t>(hc_mult)) {
            throw std::invalid_argument("DeepseekV4 HC stream dimension mismatch");
        }
        y = infinilm::runtime::Tensor::empty(runtime, {batch, seq, d}, x->dtype());
    } else {
        y = infinilm::runtime::Tensor::empty(runtime, x->shape(), x->dtype());
    }
    post = infinilm::runtime::Tensor::empty(runtime, {batch, seq, static_cast<size_t>(hc_mult)}, infinilm::runtime::DataType::kFloat32);
    comb = infinilm::runtime::Tensor::empty(runtime, {batch, seq, static_cast<size_t>(hc_mult), static_cast<size_t>(hc_mult)}, infinilm::runtime::DataType::kFloat32);
    if (std::getenv("INFINILM_V4_HC_FALLBACK") != nullptr) {
        if (stream_input) {
            auto first_stream = x->narrow({{2, 0, 1}});
            first_stream = first_stream->squeeze(2);
            first_stream = first_stream->contiguous(runtime);
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                first_stream, false, y);
        } else if (x->numel()) {
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
                x, false, y);
        }
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            post, 0.0, post);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            comb, 0.0, comb);
        return {y, post, comb};
    }
    if (stream_input && std::getenv("INFINILM_DSV4_FLAT_HC_PRE") != nullptr) {
        // Match the vendor's token-major descriptor while retaining the caller's views.
        const size_t tokens = batch * seq;
        const size_t streams = static_cast<size_t>(hc_mult);
        infinilm::execution::submit<infini::ops::HcPre>(
            runtime,
            infini::ops::HcPre::DefaultConfig(runtime.device().type()),
            x->view({tokens, streams, d}),
            hc_fn,
            hc_scale,
            hc_base,
            hc_mult,
            sinkhorn_iters,
            norm_eps,
            hc_eps,
            y->view({tokens, d}),
            post->view({tokens, streams}),
            comb->view({tokens, streams, streams}));
        return {y, post, comb};
    }
    infinilm::execution::submit<infini::ops::HcPre>(
        runtime,
        infini::ops::HcPre::DefaultConfig(runtime.device().type()),
        x,
        hc_fn,
        hc_scale,
        hc_base,
        hc_mult,
        sinkhorn_iters,
        norm_eps,
        hc_eps,
        y,
        post,
        comb);
    return {y, post, comb};
}

infinilm::runtime::Tensor hc_post(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &x,
                                  const infinilm::runtime::Tensor &residual,
                                  const infinilm::runtime::Tensor &post,
                                  const infinilm::runtime::Tensor &comb) {
    auto out = infinilm::runtime::Tensor::empty(runtime, residual->shape(), residual->dtype());
    if (std::getenv("INFINILM_V4_HC_FALLBACK") != nullptr) {
        const auto &shape = residual->shape();
        auto broadcast = v4_broadcast_materialized(
            runtime, x->view({shape[0], shape[1], 1, shape[3]}), {static_cast<int64_t>(shape[0]), static_cast<int64_t>(shape[1]), 4, static_cast<int64_t>(shape[3])});
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            residual, broadcast, out);
        return out;
    }
    infinilm::execution::submit<infini::ops::HcPost>(
        runtime,
        infini::ops::HcPost::DefaultConfig(runtime.device().type()),
        x,
        residual,
        post,
        comb,
        out);
    return out;
}

infinilm::runtime::Tensor apply_hc_head(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &hc_fn,
    const infinilm::runtime::Tensor &hc_scale,
    const infinilm::runtime::Tensor &hc_base,
    const infinilm::runtime::Tensor &rms_weight,
    double eps) {
    if (!x || (x->ndim() != 3 && x->ndim() != 4)) {
        throw std::invalid_argument(
            "DeepseekV4 HC head input must be [tokens, streams, hidden] or "
            "[batch, seq, streams, hidden]");
    }
    const auto shape = x->shape();
    const size_t hidden = shape.back();
    const size_t streams = shape[shape.size() - 2];
    const size_t rows = x->numel() / (streams * hidden);
    auto flat = x->view({rows, streams, hidden});
    auto output = infinilm::runtime::Tensor::empty(
        runtime, {rows, hidden}, x->dtype());
    infinilm::execution::submit<infini::ops::HcHead>(
        runtime,
        infini::ops::HcHead::DefaultConfig(runtime.device().type()),
        flat,
        hc_fn,
        hc_scale,
        hc_base,
        rms_weight,
        eps,
        output);
    if (x->ndim() == 4) {
        return output->view({shape[0], shape[1], hidden});
    }
    return output;
}

} // namespace

DeepseekV4MLA::DeepseekV4MLA(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> config,
                             size_t layer_idx,
                             const engine::distributed::RankInfo &rank_info,
                             backends::AttentionBackend attention_backend,
                             const layers::moe::EPConfig &,
                             std::shared_ptr<infinilm::layers::RoPE> rope)
    : layer_idx_(layer_idx) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const auto dtype = config->get_dtype();
    const auto q = w8a8_quant(config);
    const size_t hidden = config->get<size_t>("hidden_size");
    const size_t q_lora = config->get<size_t>("q_lora_rank");
    const size_t heads = config->get<size_t>("num_attention_heads");
    const size_t head_dim = config->get<size_t>("head_dim");
    const size_t o_groups = config->get<size_t>("o_groups");
    const size_t o_lora = config->get<size_t>("o_lora_rank");
    if (rank_info.tp_size <= 0 || heads % static_cast<size_t>(rank_info.tp_size) != 0
        || o_groups % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("DeepseekV4 MLA heads and output groups must divide TP size");
    }
    const size_t local_heads = heads / static_cast<size_t>(rank_info.tp_size);
    const auto &config_json = config->get_config_json();
    if (config_json.contains("compress_ratios") && layer_idx < config_json["compress_ratios"].size()) {
        compress_ratio_ = config_json["compress_ratios"][layer_idx].get<size_t>();
    }
    wq_a_ = bind_child("wq_a", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, q_lora, q, false, dtype));
    q_norm_ = bind_child("q_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, q_lora, config->get<double>("rms_norm_eps"), dtype));
    wq_b_ = bind_child("wq_b", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                                   runtime, q_lora, heads * head_dim, q, false, dtype,
                                   rank_info.tp_rank, rank_info.tp_size, static_cast<int>(heads)));
    wkv_ = bind_child("wkv", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, head_dim, q, false, dtype));
    if (runtime.device().type() == infinilm::runtime::Device::Type::kAscend
        && std::getenv("INFINILM_DSV4_FUSED_QKV_A") != nullptr) {
        const auto rows = q_lora + head_dim;
        using infinilm::runtime::DataType;
        fused_qkv_weight_ = bind_derived_weight("fused_qkv_weight",
                                                infinilm::weights::Weight(runtime, {rows, hidden}, DataType::kInt8));
        fused_qkv_scale_ = bind_derived_weight("fused_qkv_scale",
                                               infinilm::weights::Weight(runtime, {rows, 1}, DataType::kFloat32));
    }
    kv_norm_ = bind_child("kv_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim, config->get<double>("rms_norm_eps"), infinilm::runtime::DataType::kFloat32));
    wo_a_ = bind_child("wo_a", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                                   runtime, local_heads * head_dim, o_groups * o_lora, dense_quant(), false, dtype,
                                   rank_info.tp_rank, rank_info.tp_size));
    wo_b_ = bind_child("wo_b", std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                                   runtime, o_groups * o_lora, hidden, dense_quant(), false, dtype,
                                   rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
    if (compress_ratio_ > 1) {
        // Ratio 4 retains the full latent rank and carries the sparse-attention indexer.
        // Ratio 128 uses the half-rank compressed stream and has no indexer tensors.
        const size_t compressed_rank = compress_ratio_ == 128 ? q_lora / 2 : q_lora;
        compressor_ape_ = infinilm::weights::Weight(runtime, {compress_ratio_, compressed_rank}, infinilm::runtime::DataType::kFloat32);
        compressor_wkv_ = infinilm::weights::Weight(runtime, {compressed_rank, hidden}, dtype);
        compressor_wgate_ = infinilm::weights::Weight(runtime, {compressed_rank, hidden}, dtype);
        compressor_norm_ = infinilm::weights::Weight(runtime, {head_dim}, dtype);
        bind_weight("compressor.ape", compressor_ape_);
        bind_weight("compressor.wkv.weight", compressor_wkv_);
        bind_weight("compressor.wgate.weight", compressor_wgate_);
        bind_weight("compressor.norm.weight", compressor_norm_);
        if (compress_ratio_ == 4) {
            indexer_heads_ = config->get_or<size_t>("index_n_heads", heads);
            indexer_head_dim_ = config->get_or<size_t>("index_head_dim", head_dim / 4);
            index_topk_ = config->get_or<size_t>("index_topk", 512);
            if (runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                && dtype == infinilm::runtime::DataType::kBFloat16
                && std::getenv("INFINILM_DSV4_VLLM_INDEXER") != nullptr) {
                indexer_hadamard_ = make_indexer_hadamard(runtime, indexer_head_dim_);
            }
            const size_t indexer_coff = head_dim / indexer_head_dim_;
            indexer_wq_b_ = bind_child("indexer.wq_b", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, q_lora, indexer_heads_ * indexer_head_dim_, q, false, dtype));
            indexer_weights_proj_ = bind_child("indexer.weights_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, indexer_heads_, dense_quant(), false, dtype));
            indexer_ape_ = infinilm::weights::Weight(runtime, {compress_ratio_, q_lora / indexer_coff}, infinilm::runtime::DataType::kFloat32);
            indexer_wkv_ = infinilm::weights::Weight(runtime, {q_lora / indexer_coff, hidden}, dtype);
            indexer_wgate_ = infinilm::weights::Weight(runtime, {q_lora / indexer_coff, hidden}, dtype);
            indexer_norm_ = infinilm::weights::Weight(runtime, {indexer_head_dim_}, dtype);
            bind_weight("indexer.compressor.ape", indexer_ape_);
            bind_weight("indexer.compressor.wkv.weight", indexer_wkv_);
            bind_weight("indexer.compressor.wgate.weight", indexer_wgate_);
            bind_weight("indexer.compressor.norm.weight", indexer_norm_);
        }
    }
    local_heads_ = local_heads;
    head_dim_ = head_dim;
    o_groups_ = o_groups;
    o_lora_ = o_lora;
    model_dtype_ = dtype;
    attention_backend_ = attention_backend;
    rope_ = std::move(rope);
    if (!rope_) {
        throw std::invalid_argument("DeepseekV4 MLA requires shared RoPE");
    }
    q_head_norm_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {head_dim}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        q_head_norm_weight_, 1.0, q_head_norm_weight_);
    attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
        local_heads, head_dim, 1.0f / std::sqrt(static_cast<float>(head_dim)), 1,
        cache_index(layer_idx, CacheSlot::SlidingWindow),
        infinilm::runtime::Tensor{}, infinilm::runtime::Tensor{}, attention_backend_,
        config->get_kv_quant_scheme(), std::vector<int64_t>{128, 0});
    attn_sink_ = infinilm::weights::Weight(
        runtime, {heads}, infinilm::runtime::DataType::kFloat32,
        0, rank_info.tp_rank, rank_info.tp_size);
    bind_weight("attn_sink", attn_sink_);
}

void DeepseekV4MLA::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    fused_qkv_ready_ = false;
    if (!fused_qkv_weight_ || pre_transpose) {
        return;
    }
    size_t offset = 0;
    for (const auto &projection : {wq_a_, wkv_}) {
        const auto weight = projection->weight();
        auto parameters = projection->state_dict();
        auto scale = static_cast<infinilm::runtime::Tensor>(parameters.at("weight_scale"));
        const auto rows = weight->size(0);
        fused_qkv_weight_->narrow({{0, offset, rows}})->copy_from(runtime, weight);
        fused_qkv_scale_->narrow({{0, offset, rows}})->copy_from(runtime, scale);
        offset += rows;
    }
    fused_qkv_ready_ = true;
}

infinilm::runtime::Tensor DeepseekV4MLA::forward(const infinilm::runtime::Tensor &positions,
                                                 const infinilm::runtime::Tensor &hidden_states,
                                                 infinilm::global_state::ForwardContext &forward_context,
                                                 const infinilm::runtime::Tensor &hidden_packed,
                                                 const infinilm::runtime::Tensor &hidden_scale) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden = hidden_states;
    const auto hshape = hidden->shape();
    if (hshape.size() != 3) {
        throw std::invalid_argument("DeepseekV4 MLA expects [batch, seq, hidden]");
    }
    const size_t batch = hshape[0];
    const size_t seq = hshape[1];
    auto hidden_flat = hidden->view({batch * seq, hshape[2]});
    const bool paged = attention_backend_ != backends::AttentionBackend::STATIC_ATTN;
    const size_t rope_dim = std::min<size_t>(64, head_dim_);
    auto pos = positions;
    if (paged && pos->ndim() == 2) {
        pos = pos->view({pos->numel()});
    }
    infinilm::runtime::Tensor rope_positions;
    const auto &rope_offsets = forward_context.attn_metadata.input_offsets;
    const bool packed_verify = forward_context.deepseek_v4_qli_metadata.count(kDeepseekV4PackedVerifyQliKey) != 0;
    if (packed_verify) {
        // A two-token verify and a two-row decode share RoPE holders.
        // Use explicit positions for both, so their replay contracts agree.
        rope_positions = pos;
    } else if (rope_offsets && rope_offsets.value()->size(0) > 2) {
        const bool one_token_per_request = pos->numel() + 1 == rope_offsets.value()->size(0);
        const bool ragged_prefill_rope = std::getenv("INFINILM_DSV4_RAGGED_PREFILL_ROPE") != nullptr;
        if (one_token_per_request || ragged_prefill_rope) {
            // Each request has its own absolute positions, including when
            // prefilling multiple prompt chunks with different lengths.
            rope_positions = pos;
        }
    }
    infinilm::runtime::Tensor q_rope;
    infinilm::runtime::Tensor k_rope;
    const bool ascend_partial_rope = paged && runtime.device().type() == infinilm::runtime::Device::Type::kAscend;
    const bool use_aux_stream = !fused_qkv_ready_ && hidden_packed
                             && runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                             && runtime.isGraphRecording()
                             && std::getenv("INFINILM_DSV4_MLA_AUX_STREAM") != nullptr;
    // A previous layer on the primary stream must have populated the
    // per-position tables before Q and KV can read them independently.
    const auto rope_state = forward_context.deepseek_v4_rope.find(
        {reinterpret_cast<size_t>(rope_.get()), seq});
    const bool packed_decode = rope_offsets && seq > 1 && rope_offsets.value()->numel() == seq + 1;
    const bool split_kv = use_aux_stream && paged && (packed_verify || packed_decode) && compress_ratio_ > 1
                       && batch == 1 && forward_context.attn_metadata.slot_mapping
                       && rope_state != forward_context.deepseek_v4_rope.end()
                       && rope_state->second && rope_state->second->gathered_this_forward
                       && std::getenv("INFINILM_DSV4_VERIFY_KV_STREAM") != nullptr;
    infinilm::runtime::Tensor q_a;
    infinilm::runtime::Tensor kv_a;
    if (fused_qkv_ready_ && hidden_packed) {
        const auto q_channels = wq_a_->out_features();
        const auto kv_channels = wkv_->out_features();
        auto projected = infinilm::runtime::Tensor::empty(
            runtime, {batch * seq, q_channels + kv_channels}, hidden->dtype());
        infinilm::execution::submit<infini::ops::I8Gemm>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::I8Gemm::DefaultConfig(runtime.device().type()),
            projected, hidden_packed, hidden_scale,
            fused_qkv_weight_->permute({1, 0}), fused_qkv_scale_,
            std::optional<infinilm::runtime::Tensor>{});
        q_a = projected->narrow({{1, 0, q_channels}})->contiguous(runtime);
        kv_a = projected->narrow({{1, q_channels, kv_channels}})->contiguous(runtime);
    } else if (!split_kv) {
        q_a = hidden_packed
                ? wq_a_->forward_quantized(runtime, hidden_packed, hidden_scale)
                : wq_a_->forward(runtime, hidden_flat);
    }
    infinilm::runtime::Tensor q_latent_packed, q_latent_scale, q_linear, kv_linear;
    const auto project_q = [&] {
        if (split_kv) {
            q_a = wq_a_->forward_quantized(runtime, hidden_packed, hidden_scale);
        }
        std::tie(q_latent_packed, q_latent_scale) = rms_norm_dynamic_quant(
            runtime, q_a, q_norm_->weight(), q_norm_->eps());
        q_linear = wq_b_->forward_quantized(runtime, q_latent_packed, q_latent_scale);
    };
    const auto project_kv = [&] {
        if (!kv_a) {
            kv_a = hidden_packed
                     ? wkv_->forward_quantized(runtime, hidden_packed, hidden_scale)
                     : wkv_->forward(runtime, hidden_flat);
        }
        kv_linear = kv_norm_->forward(runtime, kv_a);
    };
    const auto normalize_heads = [&] {
        auto q_norm_input = q_linear->view({batch * seq * local_heads_, head_dim_});
        auto q_norm_output = infinilm::runtime::Tensor::empty(
            runtime, q_norm_input->shape(), q_norm_input->dtype());
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            q_norm_input, q_head_norm_weight_,
            static_cast<float>(1e-6), q_norm_output);
        q_linear = q_norm_output->view({batch, seq, local_heads_ * head_dim_});
    };
    const bool parallel_compressor = split_kv
                                  && (compress_ratio_ == 128 || !forward_context.attn_metadata.exhaustive_indices)
                                  && std::getenv("INFINILM_DSV4_PARALLEL_COMPRESSOR") != nullptr;
    const auto project_split = [&](const std::function<void()> &compress,
                                   const std::function<void()> &index_keys,
                                   const std::function<void()> &index_queries) {
        const size_t start_position = forward_context.attn_metadata.first_past_sequence_length.value_or(0);
        // Match the Ascend decode schedule. Finish rotary and sliding KV
        // scatter on the second stream before compressed attention consumes it.
        runtime.recordGraphParallelBranches([&] {
            project_kv();
            k_rope = kv_linear->view({seq, 1, head_dim_})->contiguous(runtime);
            apply_v4_partial_rope(runtime, k_rope, rope_, forward_context, start_position, rope_positions, false);
            auto &storage = forward_context.kv_cache_vec.at(cache_index(layer_idx_, CacheSlot::SlidingWindow));
            update_shared_kv_cache(runtime, k_rope, storage, *forward_context.attn_metadata.slot_mapping);
            if (index_keys) { index_keys(); } }, [&] {
            project_q();
            normalize_heads();
            q_rope = q_linear->view({seq, local_heads_, head_dim_})->contiguous(runtime);
            apply_v4_partial_rope(runtime, q_rope, rope_, forward_context, start_position, rope_positions, false);
            if (index_queries) { index_queries(); } }, compress);
    };
    if (split_kv) {
        if (!parallel_compressor) {
            project_split({}, {}, {});
        }
    } else {
        if (use_aux_stream) {
            runtime.recordGraphParallelBranches(project_kv, project_q);
        } else {
            project_q();
            project_kv();
        }
        normalize_heads();
    }
    infinilm::runtime::Tensor q, k, v;
    if (paged && !split_kv) {
        q = q_linear->view({seq, local_heads_, head_dim_});
        k = kv_linear->view({seq, 1, head_dim_});
        v = kv_linear->view({seq, 1, head_dim_});
    } else if (!paged) {
        q = q_linear->view({batch, seq, local_heads_, head_dim_});
        k = kv_linear->view({batch, seq, 1, head_dim_});
        v = kv_linear->view({batch, seq, 1, head_dim_});
    }
    if (ascend_partial_rope && !split_kv) {
        const size_t start_position = forward_context.attn_metadata
                                          .first_past_sequence_length.value_or(0);
        q_rope = q->contiguous(runtime);
        k_rope = k->contiguous(runtime);
        apply_v4_partial_rope(
            runtime, q_rope, rope_, forward_context, start_position, rope_positions, false);
        apply_v4_partial_rope(
            runtime, k_rope, rope_, forward_context, start_position, rope_positions, false);
    } else if (!split_kv) {
        auto q_rot = q->narrow({{q->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        auto k_rot = k->narrow({{k->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        q_rot = rope_->forward(runtime, q_rot, pos, true);
        k_rot = rope_->forward(runtime, k_rot, pos, true);
        auto q_main = q->narrow({{q->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        auto k_main = k->narrow({{k->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        q_rope = v4_cat_alloc(
            runtime, {q_main, q_rot}, q->ndim() - 1, q->shape());
        k_rope = v4_cat_alloc(
            runtime, {k_main, k_rot}, k->ndim() - 1, k->shape());
    }
    infinilm::runtime::Tensor attn_out;
    if (attention_backend_ != backends::AttentionBackend::STATIC_ATTN) {
        infinilm::runtime::Tensor sinks = attn_sink_;
        if (compress_ratio_ <= 1) {
            attn_out = sparse_shared_kv_attention(
                runtime, q_rope, k_rope, layer_idx_, local_heads_, head_dim_,
                sinks, forward_context);
        } else {
            const auto project_query = [&] {
                infinilm::runtime::Tensor indexer_query;
                auto indexer_q = indexer_wq_b_->forward_quantized(
                                                  runtime, q_latent_packed, q_latent_scale)
                                     ->view({seq, indexer_heads_, indexer_head_dim_});
                const size_t indexer_rope_dim = std::min<size_t>(
                    rope_->rotary_dim(), indexer_head_dim_);
                if (ascend_partial_rope) {
                    indexer_query = indexer_q->contiguous(runtime);
                    const size_t start_position = forward_context.attn_metadata
                                                      .first_past_sequence_length.value_or(0);
                    apply_v4_partial_rope(
                        runtime, indexer_query, rope_, forward_context, start_position, rope_positions, false);
                } else {
                    auto indexer_q_rot = indexer_q->narrow({{indexer_q->ndim() - 1,
                                                             indexer_head_dim_ - indexer_rope_dim,
                                                             indexer_rope_dim}})
                                             ->contiguous(runtime);
                    indexer_q_rot = rope_->forward(
                        runtime, indexer_q_rot, pos, true);
                    auto indexer_q_main = indexer_q->narrow({{indexer_q->ndim() - 1, 0,
                                                              indexer_head_dim_ - indexer_rope_dim}})
                                              ->contiguous(runtime);
                    indexer_query = v4_cat_alloc(
                        runtime, {indexer_q_main, indexer_q_rot},
                        indexer_q->ndim() - 1, indexer_q->shape());
                }
                return indexer_query;
            };
            const auto project_weights = [&] {
                return indexer_weights_proj_->forward(runtime, hidden_flat)->view({seq, indexer_heads_});
            };
            V4ParallelProjection parallel_projection;
            if (parallel_compressor) {
                parallel_projection = project_split;
            }
            attn_out = compressed_sparse_shared_kv_attention(
                runtime, q_rope, k_rope, hidden, project_query,
                project_weights, indexer_hadamard_, layer_idx_, local_heads_, head_dim_,
                compress_ratio_, indexer_heads_, indexer_head_dim_,
                index_topk_, sinks,
                static_cast<infinilm::runtime::Tensor>(compressor_ape_),
                static_cast<infinilm::runtime::Tensor>(compressor_wkv_),
                static_cast<infinilm::runtime::Tensor>(compressor_wgate_),
                static_cast<infinilm::runtime::Tensor>(compressor_norm_),
                static_cast<infinilm::runtime::Tensor>(indexer_ape_),
                static_cast<infinilm::runtime::Tensor>(indexer_wkv_),
                static_cast<infinilm::runtime::Tensor>(indexer_wgate_),
                static_cast<infinilm::runtime::Tensor>(indexer_norm_),
                rope_, forward_context, split_kv, parallel_projection);
        }
    } else {
        attn_out = attn_->forward(q_rope, k_rope, v, forward_context);
    }
    if (ascend_partial_rope) {
        const size_t start_position = forward_context.attn_metadata
                                          .first_past_sequence_length.value_or(0);
        apply_v4_partial_rope(
            runtime, attn_out, rope_, forward_context, start_position, rope_positions, true);
    } else if (paged) {
        auto output_rot = attn_out->narrow({{attn_out->ndim() - 1, head_dim_ - rope_dim, rope_dim}})->contiguous(runtime);
        output_rot = rope_->inverse(runtime, output_rot, pos, true);
        auto output_main = attn_out->narrow({{attn_out->ndim() - 1, 0, head_dim_ - rope_dim}})->contiguous(runtime);
        attn_out = v4_cat_alloc(runtime, {output_main, output_rot},
                                attn_out->ndim() - 1, attn_out->shape());
    }
    const size_t rows = attn_out->numel() / (local_heads_ * head_dim_);
    auto attn_flat = attn_out->view({rows, local_heads_ * head_dim_});
    infinilm::runtime::Tensor projected;
    const size_t width = local_heads_ * head_dim_;
    const bool try_tbmm = runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                       && std::getenv("INFINILM_DSV4_TBMM_WO_A") != nullptr
                       && rows <= 32
                       && forward_context.attn_metadata.first_past_sequence_length.value_or(0) > 0
                       && !forward_context.pre_transpose
                       && (attn_flat->dtype() == infinilm::runtime::DataType::kBFloat16
                           || attn_flat->dtype() == infinilm::runtime::DataType::kFloat16);
    const auto weight = try_tbmm ? wo_a_->weight() : infinilm::runtime::Tensor{};
    if (weight && weight->shape() == infinilm::runtime::Shape{o_lora_, width}
        && weight->dtype() == attn_flat->dtype()) {
        auto input = attn_flat->view({rows, 1, width});
        auto rhs = weight->view({1, o_lora_, width});
        auto result = infinilm::runtime::Tensor::empty(
            runtime, {rows, 1, o_lora_}, attn_flat->dtype());
        infinilm::execution::submit<infini::ops::TransposeBatchMatMul>(
            runtime,
            infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::TransposeBatchMatMul::DefaultConfig(runtime.device().type()),
            input,
            rhs,
            /*transpose_rhs=*/true,
            result);
        projected = result->view({rows, o_lora_});
    } else {
        projected = wo_a_->forward(runtime, attn_flat);
    }
    auto output = wo_b_->forward(runtime, projected);
    if (paged) {
        return output->view({1, seq, hidden_states->shape()[2]});
    }
    return output->view({batch, seq, hidden_states->shape()[2]});
}

DeepseekV4ExpertBank::DeepseekV4ExpertBank(infinilm::runtime::Runtime &runtime,
                                           const std::shared_ptr<infinilm::config::ModelConfig> &config,
                                           const engine::distributed::RankInfo &rank_info,
                                           size_t expert_count,
                                           size_t intermediate_size,
                                           bool grouped_layout)
    : expert_count_(expert_count), grouped_layout_(grouped_layout),
      fused_w13_(v4_fused_w13_enabled()) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const size_t hidden = config->get<size_t>("hidden_size");
    const auto int8 = infinilm::runtime::DataType::kInt8;
    const auto fp32 = infinilm::runtime::DataType::kFloat32;
    const auto bf16 = infinilm::runtime::DataType::kBFloat16;
    if (intermediate_size % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("DeepseekV4 expert intermediate size must be TP divisible");
    }
    local_intermediate_size_ = intermediate_size / static_cast<size_t>(rank_info.tp_size);

    if (grouped_layout_) {
        w13_bank_ = bind_derived_weight("w13_bank", infinilm::weights::Weight(
                                                        runtime, {expert_count, hidden, 2 * local_intermediate_size_}, int8));
        w13_scale_bank_ = bind_derived_weight("w13_scale_bank", infinilm::weights::Weight(
                                                                    runtime, {expert_count, 2 * local_intermediate_size_}, fp32));
        grouped_w2_bank_ = bind_derived_weight("w2_bank", infinilm::weights::Weight(
                                                              runtime, {expert_count, local_intermediate_size_, hidden}, int8));
        grouped_w2_scale_bank_ = bind_derived_weight("w2_scale_bank", infinilm::weights::Weight(
                                                                          runtime, {expert_count, hidden}, bf16));
        return;
    }

    w1_bank_ = bind_derived_weight("w1_bank", infinilm::weights::Weight(
                                                  runtime, {expert_count, intermediate_size, hidden}, int8,
                                                  1, rank_info.tp_rank, rank_info.tp_size));
    w1_scale_bank_ = bind_derived_weight("w1_scale_bank", infinilm::weights::Weight(
                                                              runtime, {expert_count, intermediate_size, 1}, fp32,
                                                              1, rank_info.tp_rank, rank_info.tp_size));
    w2_bank_ = bind_derived_weight("w2_bank", infinilm::weights::Weight(
                                                  runtime, {expert_count, hidden, intermediate_size}, int8,
                                                  2, rank_info.tp_rank, rank_info.tp_size));
    w2_scale_bank_ = bind_derived_weight("w2_scale_bank", infinilm::weights::Weight(
                                                              runtime, {expert_count, hidden, 1}, fp32));
    w3_bank_ = bind_derived_weight("w3_bank", infinilm::weights::Weight(
                                                  runtime, {expert_count, intermediate_size, hidden}, int8,
                                                  1, rank_info.tp_rank, rank_info.tp_size));
    w3_scale_bank_ = bind_derived_weight("w3_scale_bank", infinilm::weights::Weight(
                                                              runtime, {expert_count, intermediate_size, 1}, fp32,
                                                              1, rank_info.tp_rank, rank_info.tp_size));
}

infinilm::runtime::Tensor DeepseekV4ExpertBank::slice(
    const infinilm::weights::Weight &weight, size_t expert_index) const {
    auto tensor = static_cast<infinilm::runtime::Tensor>(weight);
    if (!tensor || tensor->ndim() < 2 || expert_index >= expert_count_) {
        throw std::invalid_argument("DeepseekV4 expert bank slice is invalid");
    }
    auto narrowed = tensor->narrow({{0, expert_index, 1}});
    infinilm::runtime::Shape shape(narrowed->shape().begin() + 1,
                                   narrowed->shape().end());
    return narrowed->view(shape);
}

void DeepseekV4ExpertBank::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool) {
    if (!grouped_layout_ || !w13_bank_) {
        return;
    }
    auto repack_to_nz = [&](infinilm::weights::Weight &bank) {
        auto weight = static_cast<infinilm::runtime::Tensor>(bank);
        const auto &shape = weight->shape();
        if (shape.size() != 3 || shape[1] % 16 != 0 || shape[2] % 32 != 0) {
            throw std::invalid_argument(
                "DeepseekV4 expert bank layout cannot be converted to NZ");
        }

        const size_t experts = shape[0];
        const size_t input_channels = shape[1];
        const size_t output_channels = shape[2];
        const size_t expert_elements = input_channels * output_channels;
        for (size_t expert = 0; expert < experts; ++expert) {
            auto source = slice(bank, expert);
            auto repacked = source
                                ->view({input_channels / 16, 16,
                                        output_channels / 32, 32})
                                ->permute({2, 0, 1, 3})
                                ->contiguous(runtime);
            slice(bank, expert)
                ->view({expert_elements})
                ->copy_from(runtime, repacked->view({expert_elements}));
            runtime.syncStream();
        }

        auto nz = weight->view({experts, output_channels / 32,
                                input_channels / 16, 16, 32});
        bank.tensor() = nz;
    };
    if (fused_w13_) {
        repack_to_nz(w13_bank_);
    }
    if (std::getenv("INFINILM_DISABLE_W2_NZ") == nullptr) {
        repack_to_nz(grouped_w2_bank_);
    }
}

DeepseekV4Expert::DeepseekV4Expert(
    infinilm::runtime::Runtime &runtime,
    const std::shared_ptr<DeepseekV4ExpertBank> &bank,
    size_t expert_index,
    const std::shared_ptr<infinilm::config::ModelConfig> &config,
    const engine::distributed::RankInfo &rank_info)
    : quantization_(config->get_quantization_method()), communicator_(rank_info.comm) {
    const auto make_weight = [&](const infinilm::runtime::Tensor &tensor,
                                 int dim, int rank, int tp_size) {
        return infinilm::weights::Weight(tensor, dim, rank, tp_size);
    };

    if (bank->grouped_layout_) {
        const size_t local_i = bank->local_intermediate_size_;
        auto w13 = bank->slice(bank->w13_bank_, expert_index);
        auto w13_scale = bank->slice(bank->w13_scale_bank_, expert_index);
        auto packed_w2 = bank->slice(bank->grouped_w2_bank_, expert_index);
        auto packed_w2_scale = bank->slice(bank->grouped_w2_scale_bank_, expert_index);

        auto w1_view = w13->narrow({{1, 0, local_i}})->permute({1, 0});
        auto w3_view = w13->narrow({{1, local_i, local_i}})->permute({1, 0});
        auto w2_view = packed_w2->permute({1, 0});
        auto w1_scale_view = w13_scale->narrow({{0, 0, local_i}})->view({local_i, 1});
        auto w3_scale_view = w13_scale->narrow({{0, local_i, local_i}})->view({local_i, 1});
        auto w2_scale_view = packed_w2_scale->view({packed_w2_scale->shape()[0], 1});

        w1_ = make_weight(w1_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w1_scale_ = make_weight(w1_scale_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w2_ = make_weight(w2_view, 1, rank_info.tp_rank, rank_info.tp_size);
        w2_scale_ = make_weight(w2_scale_view, -1, 0, 1);
        w3_ = make_weight(w3_view, 0, rank_info.tp_rank, rank_info.tp_size);
        w3_scale_ = make_weight(w3_scale_view, 0, rank_info.tp_rank, rank_info.tp_size);
    } else {
        w1_ = make_weight(bank->slice(bank->w1_bank_, expert_index),
                          0, rank_info.tp_rank, rank_info.tp_size);
        w1_scale_ = make_weight(bank->slice(bank->w1_scale_bank_, expert_index),
                                0, rank_info.tp_rank, rank_info.tp_size);
        w2_ = make_weight(bank->slice(bank->w2_bank_, expert_index),
                          1, rank_info.tp_rank, rank_info.tp_size);
        w2_scale_ = make_weight(bank->slice(bank->w2_scale_bank_, expert_index),
                                -1, 0, 1);
        w3_ = make_weight(bank->slice(bank->w3_bank_, expert_index),
                          0, rank_info.tp_rank, rank_info.tp_size);
        w3_scale_ = make_weight(bank->slice(bank->w3_scale_bank_, expert_index),
                                0, rank_info.tp_rank, rank_info.tp_size);
    }

    bind_weight("w1.weight", w1_);
    bind_weight("w1.weight_scale", w1_scale_);
    bind_weight("w2.weight", w2_);
    bind_weight("w2.weight_scale", w2_scale_);
    bind_weight("w3.weight", w3_);
    bind_weight("w3.weight_scale", w3_scale_);
    if (!bank->grouped_layout_
        && w1_->device().type() == infinilm::runtime::Device::Type::kAscend
        && std::getenv("INFINILM_DSV4_SHARED_W13") != nullptr) {
        const size_t rows = w1_->size(0) + w3_->size(0);
        fused_gate_up_ = bind_derived_weight(
            "fused_gate_up", infinilm::weights::Weight(
                                 runtime, {rows, w1_->size(1)}, infinilm::runtime::DataType::kInt8));
        fused_gate_up_scale_ = bind_derived_weight(
            "fused_gate_up_scale", infinilm::weights::Weight(
                                       runtime, {rows, 1}, infinilm::runtime::DataType::kFloat32));
        shared_swiglu_limit_ = config->get_or<double>("swiglu_limit", 0.0);
    }
}

void DeepseekV4Expert::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    fused_gate_up_nz_scale_ = {};
    shared_down_nz_scale_ = {};
    fused_gate_up_nz_ = {};
    shared_down_nz_ = {};
    fused_gate_up_ready_ = false;
    if (!fused_gate_up_ || pre_transpose) {
        return;
    }
    const size_t gate_rows = w1_->size(0);
    const size_t up_rows = w3_->size(0);
    fused_gate_up_->narrow({{0, 0, gate_rows}})->copy_from(runtime, w1_.tensor());
    fused_gate_up_->narrow({{0, gate_rows, up_rows}})->copy_from(runtime, w3_.tensor());
    fused_gate_up_scale_->narrow({{0, 0, gate_rows}})->copy_from(runtime, w1_scale_.tensor());
    fused_gate_up_scale_->narrow({{0, gate_rows, up_rows}})->copy_from(runtime, w3_scale_.tensor());
    if (std::getenv("INFINILM_DSV4_EXACT_NZ_SCALES") != nullptr
        && std::getenv("INFINILM_DSV4_I8_WEIGHT_NZ") != nullptr) {
        const auto pack = [&](const infinilm::runtime::Tensor &weight) {
            const auto channels_in = weight->size(1);
            const auto channels_out = weight->size(0);
            if (channels_in % 16 != 0 || channels_out % 32 != 0) {
                return infinilm::runtime::Tensor{};
            }
            return weight->permute({1, 0})
                ->view({channels_in / 16, 16, channels_out / 32, 32})
                ->permute({2, 0, 1, 3})
                ->contiguous(runtime);
        };
        auto gate_scale = infinilm::quantization::exact_bf16_scales(runtime, fused_gate_up_scale_.tensor());
        auto down_scale = infinilm::quantization::exact_bf16_scales(runtime, w2_scale_.tensor());
        if (gate_scale && down_scale) {
            fused_gate_up_nz_ = pack(fused_gate_up_);
            shared_down_nz_ = pack(w2_);
            fused_gate_up_nz_scale_ = gate_scale;
            shared_down_nz_scale_ = down_scale;
        }
    }
    fused_gate_up_ready_ = true;
}

infinilm::runtime::Tensor DeepseekV4Expert::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    bool allreduce) const {
    const infinilm::quantization::ParamsMap down_parameters{
        {"weight", w2_}, {"weight_scale", w2_scale_}};
    if (fused_gate_up_ready_ && !allreduce && shared_swiglu_limit_ > 0.0
        && std::getenv("INFINILM_DSV4_SHARED_CLAMPED_W8A8") != nullptr) {
        using infinilm::runtime::DataType;
        using infinilm::runtime::Tensor;
        const auto device = runtime.device().type();
        const auto input_width = hidden_states->shape().back();
        const size_t rows = hidden_states->numel() / input_width;
        const auto gate_width = fused_gate_up_->size(0);
        auto input = hidden_states->contiguous(runtime)->view({rows, input_width});
        auto packed = Tensor::empty(runtime, {rows, input_width}, DataType::kInt8);
        auto input_scale = Tensor::empty(runtime, {rows}, DataType::kFloat32);
        auto empty_scale = Tensor::empty(runtime, {0}, DataType::kFloat32);
        auto gate_up = Tensor::empty(runtime, {rows, gate_width}, DataType::kInt32);
        auto activated = Tensor::empty(runtime, {rows, gate_width / 2}, DataType::kInt8);
        auto activated_scale = Tensor::empty(runtime, {rows}, DataType::kFloat32);

        infinilm::execution::submit<infini::ops::DynamicQuantI8>(
            runtime, infini::ops::DynamicQuantI8::DefaultConfig(device),
            input, packed, input_scale);
        infinilm::execution::submit<infini::ops::I8Gemm>(
            runtime, infini::ops::I8Gemm::DefaultConfig(device),
            gate_up, packed, empty_scale,
            fused_gate_up_nz_ ? fused_gate_up_nz_ : fused_gate_up_->permute({1, 0}),
            fused_gate_up_nz_ ? fused_gate_up_nz_scale_ : fused_gate_up_scale_.tensor(), std::optional<Tensor>{});
        infinilm::execution::submit<infini::ops::DequantSwigluQuantDense>(
            runtime,
            infini::ops::DequantSwigluQuantDense::DefaultConfig(device),
            gate_up,
            fused_gate_up_scale_->view({gate_width}),
            input_scale,
            shared_swiglu_limit_,
            activated,
            activated_scale);

        if (shared_down_nz_ && hidden_states->dtype() == DataType::kBFloat16) {
            auto output = Tensor::empty(runtime, {rows, w2_->size(0)}, hidden_states->dtype());
            infinilm::execution::submit<infini::ops::I8Gemm>(
                runtime, infini::ops::I8Gemm::DefaultConfig(device),
                output, activated, activated_scale->view({rows, 1}), shared_down_nz_,
                shared_down_nz_scale_, std::optional<Tensor>{});
            return output->view(hidden_states->shape());
        }
        return quantization_->forward_quantized(
                                runtime, down_parameters, activated, activated_scale->view({rows, 1}),
                                false, 1.0f, hidden_states->dtype())
            ->view(hidden_states->shape());
    }
    infinilm::runtime::Tensor intermediate;
    if (fused_gate_up_ready_) {
        infinilm::quantization::ParamsMap gate_up_params{
            {"weight", fused_gate_up_}, {"weight_scale", fused_gate_up_scale_}};
        auto packed = quantization_->forward(
            runtime, gate_up_params, hidden_states, false);
        auto shape = packed->shape();
        shape.back() /= 2;
        intermediate = infinilm::runtime::Tensor::empty(runtime, shape, packed->dtype());
        infinilm::layers::mlp::packed_activation_into(runtime, intermediate, packed);
    } else {
        infinilm::quantization::ParamsMap p1{{"weight", w1_}, {"weight_scale", w1_scale_}};
        infinilm::quantization::ParamsMap p3{{"weight", w3_}, {"weight_scale", w3_scale_}};
        auto [gate, up] = quantization_->forward_gate_up(
            runtime, p1, p3, hidden_states, false, false);
        intermediate = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
        infinilm::layers::mlp::branch_activation_into(runtime, intermediate, up, gate);
    }
    if (!allreduce) {
        return quantization_->forward(runtime, down_parameters, intermediate, false);
    }
    return quantization_->forward_allreduce(
        runtime, down_parameters, intermediate, false, communicator_);
}

DeepseekV4MoE::DeepseekV4MoE(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend,
    const layers::moe::EPConfig &)
    : layer_idx_(layer_idx),
      hidden_size_(config->get<size_t>("hidden_size")),
      expert_count_(config->get<size_t>("n_routed_experts")),
      topk_(config->get<size_t>("num_experts_per_tok")),
      routed_scaling_factor_(config->get_or<double>("routed_scaling_factor", 1.0)),
      swiglu_limit_(config->get_or<double>("swiglu_limit", 10.0)),
      hash_router_(layer_idx < config->get<size_t>("num_hash_layers")),
      fused_w13_(v4_fused_w13_enabled()),
      communicator_(rank_info.comm) {
    models::validate_runtime_construction(config, runtime, rank_info);
    const size_t intermediate = config->get<size_t>("moe_intermediate_size");
    if (intermediate % static_cast<size_t>(rank_info.tp_size) != 0) {
        throw std::invalid_argument("DeepseekV4 MoE intermediate size must be TP divisible");
    }
    local_intermediate_size_ = intermediate / static_cast<size_t>(rank_info.tp_size);

    gate_ = bind_child("gate", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                   runtime, hidden_size_, expert_count_, false, config->get_dtype(),
                                   infinilm::runtime::DataType::kFloat32));
    if (!hash_router_) {
        gate_bias_ = infinilm::weights::Weight(
            runtime, {expert_count_}, infinilm::runtime::DataType::kFloat32);
        bind_weight("gate.bias", gate_bias_);
    } else {
        tid2eid_ = infinilm::weights::Weight(
            runtime,
            {config->get<size_t>("vocab_size"), topk_},
            infinilm::runtime::DataType::kInt32);
        bind_weight("gate.tid2eid", tid2eid_);
    }

    expert_bank_ = bind_child("expert_bank", std::make_shared<DeepseekV4ExpertBank>(
                                                 runtime, config, rank_info, expert_count_, intermediate, true));
    experts_.reserve(expert_count_);
    for (size_t i = 0; i < expert_count_; ++i) {
        experts_.push_back(bind_child(
            "experts." + std::to_string(i),
            std::make_shared<DeepseekV4Expert>(runtime, expert_bank_, i, config, rank_info)));
    }

    const size_t shared = config->get<size_t>("n_shared_experts");
    if (shared) {
        auto shared_config = std::make_shared<infinilm::config::ModelConfig>(*config);
        const size_t shared_intermediate = intermediate * shared;
        shared_config->get_config_json()["moe_intermediate_size"] = shared_intermediate;
        shared_expert_bank_ = bind_child(
            "shared_expert_bank", std::make_shared<DeepseekV4ExpertBank>(
                                      runtime, shared_config, rank_info, 1, shared_intermediate, false));
        shared_experts_ = bind_child(
            "shared_experts", std::make_shared<DeepseekV4Expert>(
                                  runtime, shared_expert_bank_, 0, shared_config, rank_info));
    }
}

infinilm::runtime::Tensor DeepseekV4MoE::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &) const {
    if (!expert_bank_ || !expert_bank_->grouped_layout_) {
        throw std::runtime_error("DeepseekV4 routed expert bank is unavailable");
    }
    if (hidden_states->shape().back() != hidden_size_) {
        throw std::invalid_argument("DeepseekV4 MoE hidden size mismatch");
    }

    const size_t tokens = hidden_states->numel() / hidden_size_;
    auto flat = hidden_states->view({tokens, hidden_size_});
    auto flat_mutable = flat;
    infinilm::runtime::Tensor routed, shared;
    const auto compute_routed = [&] {
        auto logits = gate_->forward(runtime, flat_mutable);

        std::optional<infinilm::runtime::Tensor> route_bias;
        std::optional<infinilm::runtime::Tensor> route_input_ids;
        std::optional<infinilm::runtime::Tensor> route_tid2eid;
        if (hash_router_) {
            if (!input_ids || input_ids->numel() != tokens) {
                throw std::invalid_argument(
                    "DeepseekV4 hash router requires one input id per token");
            }
            route_input_ids = input_ids->view({tokens});
            route_tid2eid = static_cast<infinilm::runtime::Tensor>(tid2eid_);
        } else {
            route_bias = static_cast<infinilm::runtime::Tensor>(gate_bias_);
        }

        auto topk_weights = infinilm::runtime::Tensor::empty(
            runtime, {tokens, topk_}, infinilm::runtime::DataType::kFloat32);
        auto topk_ids = infinilm::runtime::Tensor::empty(
            runtime, {tokens, topk_}, infinilm::runtime::DataType::kInt32);
        auto normalized_scores = infinilm::runtime::Tensor::empty(
            runtime, {tokens, expert_count_}, infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::MoeGatingTopKHash>(
            runtime,
            infini::ops::MoeGatingTopKHash::DefaultConfig(runtime.device().type()),
            logits,
            route_bias,
            route_input_ids,
            route_tid2eid,
            static_cast<int64_t>(topk_),
            routed_scaling_factor_,
            topk_weights,
            topk_ids,
            normalized_scores);

        const size_t expanded_tokens = tokens * topk_;
        auto expanded_x = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens, hidden_size_},
            infinilm::runtime::DataType::kInt8);
        auto expanded_row_idx = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens}, infinilm::runtime::DataType::kInt32);
        // The fused W13 path consumes cumulative expert boundaries; W2 can
        // consume the same group list with GroupedMatmulV5's cumulative mode.
        static const bool use_cumulative_routing = [] {
            const char *flag = std::getenv("INFINILM_DSV4_MOE_CUMSUM_FUSION");
            return flag && std::string_view(flag) == "1";
        }();
        const bool cumulative_routing = fused_w13_ && use_cumulative_routing;
        const bool routing_v3 = cumulative_routing && std::getenv("INFINILM_DSV4_MOE_ROUTING_V3") != nullptr;
        auto routing_groups = infinilm::runtime::Tensor::empty(
            runtime, {expert_count_},
            routing_v3 ? infinilm::runtime::DataType::kInt64 : infinilm::runtime::DataType::kInt32);
        auto input_scale = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens}, infinilm::runtime::DataType::kFloat32);
        const auto device_type = runtime.device().type();
        if (routing_v3) {
            using Routing = infini::ops::MoeInitRoutingV3Cumulative;
            infinilm::execution::submit<Routing>(
                runtime,
                Routing::DefaultConfig(device_type),
                flat,
                topk_ids,
                expanded_x,
                expanded_row_idx,
                routing_groups,
                input_scale);
        } else if (cumulative_routing) {
            using CumulativeRouting = infini::ops::MoeInitRoutingQuantV2Cumulative;
            infinilm::execution::submit<CumulativeRouting>(
                runtime,
                CumulativeRouting::DefaultConfig(device_type),
                flat,
                topk_ids,
                expanded_x,
                expanded_row_idx,
                routing_groups,
                input_scale);
        } else {
            using Routing = infini::ops::MoeInitRoutingQuantV2;
            infinilm::execution::submit<Routing>(
                runtime,
                Routing::DefaultConfig(device_type),
                flat,
                topk_ids,
                expanded_x,
                expanded_row_idx,
                routing_groups,
                input_scale);
        }
        auto expert_groups = routing_groups;
        if (!routing_v3) {
            expert_groups = infinilm::runtime::Tensor::empty(
                runtime, {expert_count_}, infinilm::runtime::DataType::kInt64);
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infini::ops::Cast::DefaultConfig(device_type),
                routing_groups, expert_groups);
        }

        auto expert_token_ends = expert_groups;
        if (fused_w13_ && !cumulative_routing) {
            expert_token_ends = infinilm::runtime::Tensor::empty(
                runtime, {expert_count_}, infinilm::runtime::DataType::kInt64);
            infinilm::execution::submit<infini::ops::Cumsum>(
                runtime, infini::ops::Cumsum::DefaultConfig(device_type),
                expert_groups, int64_t{0},
                std::optional<infinilm::runtime::DataType>{
                    infinilm::runtime::DataType::kInt64},
                expert_token_ends);
        }

        auto activated = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens, local_intermediate_size_},
            infinilm::runtime::DataType::kInt8);
        auto activated_scale = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens}, infinilm::runtime::DataType::kFloat32);
        if (fused_w13_) {
            infinilm::execution::submit<
                infini::ops::GroupedMatmulSwigluQuantWeightNz>(
                runtime,
                infini::ops::GroupedMatmulSwigluQuantWeightNz::DefaultConfig(
                    runtime.device().type()),
                expanded_x,
                static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_bank_),
                static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_scale_bank_),
                input_scale,
                expert_token_ends,
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{},
                swiglu_limit_,
                activated,
                activated_scale,
                std::optional<infinilm::runtime::Tensor>{});
        } else {
            auto gate_up = infinilm::runtime::Tensor::empty(
                runtime, {expanded_tokens, 2 * local_intermediate_size_},
                infinilm::runtime::DataType::kInt32);
            infinilm::execution::submit<infini::ops::MoeGroupedMatmul>(
                runtime,
                infini::ops::MoeGroupedMatmul::DefaultConfig(runtime.device().type()),
                expanded_x,
                static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_bank_),
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{},
                expert_groups,
                1,
                gate_up);
            infinilm::execution::submit<
                infini::ops::DequantSwigluQuant>(
                runtime,
                infini::ops::DequantSwigluQuant::DefaultConfig(runtime.device().type()),
                gate_up,
                static_cast<infinilm::runtime::Tensor>(expert_bank_->w13_scale_bank_),
                input_scale,
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{},
                expert_groups,
                true,
                std::string{"dynamic"},
                int64_t{0},
                0.0,
                activated,
                activated_scale);
        }

        auto expert_output = infinilm::runtime::Tensor::empty(
            runtime, {expanded_tokens, hidden_size_},
            infinilm::runtime::DataType::kBFloat16);
        infinilm::execution::submit<infini::ops::MoeGroupedMatmul>(
            runtime,
            infini::ops::MoeGroupedMatmul::DefaultConfig(runtime.device().type()),
            activated,
            static_cast<infinilm::runtime::Tensor>(expert_bank_->grouped_w2_bank_),
            std::optional<infinilm::runtime::Tensor>{
                static_cast<infinilm::runtime::Tensor>(expert_bank_->grouped_w2_scale_bank_)},
            std::optional<infinilm::runtime::Tensor>{activated_scale},
            expert_groups,
            cumulative_routing ? 0 : 1,
            expert_output);

        auto combine_weights = infinilm::runtime::Tensor::empty(
            runtime, topk_weights->shape(), infinilm::runtime::DataType::kBFloat16);
        infinilm::execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()),
            topk_weights, combine_weights);
        routed = infinilm::runtime::Tensor::empty(
            runtime, {tokens, hidden_size_}, infinilm::runtime::DataType::kBFloat16);
        infinilm::execution::submit<infini::ops::MoeTokenUnpermute>(
            runtime,
            infini::ops::MoeTokenUnpermute::DefaultConfig(runtime.device().type()),
            expert_output,
            expanded_row_idx,
            combine_weights,
            routed);
    };
    const auto compute_shared = [&] {
        shared = shared_experts_->forward(runtime, hidden_states, false)
                     ->view({tokens, hidden_size_});
    };
    if (shared_experts_ && runtime.device().type() == infinilm::runtime::Device::Type::kAscend
        && runtime.isGraphRecording()
        && std::getenv("INFINILM_DSV4_SHARED_AUX_STREAM") != nullptr) {
        runtime.recordGraphParallelBranches(compute_shared, compute_routed);
    } else {
        compute_routed();
        if (shared_experts_) {
            compute_shared();
        }
    }

    if (!shared_experts_) {
        infinilm::engine::distributed::allreduce_(
            runtime, routed, routed, infinicclSum, communicator_);
        return routed->view(hidden_states->shape());
    }

    // Routed and shared experts both produce TP partial sums. Add locally,
    // then reduce once instead of sending two small messages per layer.
    auto combined = infinilm::runtime::Tensor::empty(
        runtime, routed->shape(), routed->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        routed, shared, combined);
    infinilm::engine::distributed::allreduce_(
        runtime, combined, combined, infinicclSum, communicator_);
    return combined->view(hidden_states->shape());
}

DeepseekV4DecoderLayer::DeepseekV4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<infinilm::config::ModelConfig> config,
                                               size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info,
                                               backends::AttentionBackend backend,
                                               const layers::moe::EPConfig &ep_config,
                                               std::shared_ptr<infinilm::layers::RoPE> rope) {
    models::validate_runtime_construction(config, runtime, rank_info);
    hc_sinkhorn_iters_ = config->get_or<int64_t>("hc_sinkhorn_iters", 20);
    const auto hidden = config->get<size_t>("hidden_size");
    const auto eps = config->get<double>("rms_norm_eps");
    attn_norm_ = bind_child("attn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kBFloat16));
    attn_ = bind_child("attn", std::make_shared<DeepseekV4MLA>(
                                   runtime, config, layer_idx, rank_info, backend, ep_config, std::move(rope)));
    ffn_norm_ = bind_child("ffn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kFloat32));
    ffn_ = bind_child("ffn", std::make_shared<DeepseekV4MoE>(runtime, config, layer_idx, rank_info, backend, ep_config));
    hc_attn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_fn", hc_attn_fn_);
    hc_attn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_base", hc_attn_base_);
    hc_attn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_scale", hc_attn_scale_);
    hc_ffn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_fn", hc_ffn_fn_);
    hc_ffn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_base", hc_ffn_base_);
    hc_ffn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_scale", hc_ffn_scale_);
}

namespace {
struct MixParameters {
    const infinilm::weights::Weight &fn;
    const infinilm::weights::Weight &scale;
    const infinilm::weights::Weight &base;
};

// Both the target stack and NextN execute the same quantized decoder after
// preparing their input streams. Only the projections and parameters differ.
infinilm::runtime::Tensor forward_quantized_layer(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &positions, const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context,
    DeepseekV4MLA &attention, DeepseekV4MoE &feed_forward,
    infinilm::layers::RMSNorm &attention_norm, infinilm::layers::RMSNorm &feed_forward_norm,
    MixParameters attention_mix, MixParameters feed_forward_mix,
    int64_t streams, int64_t iterations, double norm_eps, double hc_eps) {
    return forward_decoder_layer(
        hidden_states,
        [&](Sublayer branch, const auto &input) {
            const bool attn = branch == Sublayer::Attention;
            return hc_pre(runtime, input, attn ? attention_mix.fn : feed_forward_mix.fn,
                          attn ? attention_mix.scale : feed_forward_mix.scale, attn ? attention_mix.base : feed_forward_mix.base,
                          streams, iterations, norm_eps, hc_eps);
        },
        [&](auto &state) {
            auto [normalized, packed, scale] = normalize_attention_input(runtime, std::get<0>(state), attention_norm);
            return attention.forward(positions, normalized, forward_context, packed, scale);
        },
        [&](auto &state) {
            auto normalized = feed_forward_norm.forward(runtime, std::get<0>(state));
            return feed_forward.forward(runtime, normalized, input_ids, forward_context);
        },
        [&](Sublayer, const auto &input, auto &state, const auto &output) {
            return hc_post(runtime, output, input, std::get<1>(state), std::get<2>(state));
        });
}
} // namespace

infinilm::runtime::Tensor DeepseekV4DecoderLayer::forward(const infinilm::runtime::Tensor &positions,
                                                          const infinilm::runtime::Tensor &input_ids,
                                                          infinilm::runtime::Tensor hidden_states,
                                                          infinilm::runtime::Tensor &residual,
                                                          infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    hidden_states = forward_quantized_layer(
        runtime, hidden_states, positions, input_ids, forward_context,
        *attn_, *ffn_, *attn_norm_, *ffn_norm_,
        {hc_attn_fn_, hc_attn_scale_, hc_attn_base_},
        {hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_},
        4, hc_sinkhorn_iters_, 1e-6, 1e-6);
    residual = hidden_states;
    return hidden_states;
}

namespace {
infinilm::runtime::Tensor gather_v4_vocab_logits(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &local_logits,
    size_t tp_size, infinicclComm_t comm) {
    if (tp_size == 1) {
        return local_logits;
    }
    const auto &shape = local_logits->shape();
    const size_t batch = shape[0];
    const size_t seq = shape[1];
    const size_t local_vocab = shape[2];
    auto gathered = infinilm::runtime::Tensor::empty(
        runtime, {tp_size * batch * seq * local_vocab}, local_logits->dtype());
    infinilm::engine::distributed::allgather_(
        runtime, gathered, local_logits->view({batch * seq * local_vocab}), comm);
    return gathered
        ->view({tp_size, batch, seq, local_vocab})
        ->permute({1, 2, 0, 3})
        ->contiguous(runtime)
        ->view({batch, seq, tp_size * local_vocab});
}
} // namespace

DeepseekV4MTP::DeepseekV4MTP(infinilm::runtime::Runtime &runtime,
                             std::shared_ptr<infinilm::config::ModelConfig> config,
                             const engine::distributed::RankInfo &rank_info,
                             backends::AttentionBackend backend,
                             const layers::moe::EPConfig &ep_config,
                             std::shared_ptr<infinilm::layers::RoPE> rope) {
    models::validate_runtime_construction(config, runtime, rank_info);
    hc_sinkhorn_iters_ = config->get_or<int64_t>("hc_sinkhorn_iters", 20);
    const auto hidden = config->get<size_t>("hidden_size");
    const auto vocab = config->get<size_t>("vocab_size");
    const auto eps = config->get<double>("rms_norm_eps");
    hidden_size_ = hidden;
    hc_mult_ = config->get_or<size_t>("hc_mult", 4);
    norm_eps_ = eps;
    hc_eps_ = config->get_or<double>("hc_eps", 1e-6);
    attn_norm_ = bind_child("attn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kBFloat16));
    attn_ = bind_child("attn", std::make_shared<DeepseekV4MLA>(
                                   runtime, config, config->get<size_t>("num_hidden_layers"),
                                   rank_info, backend, ep_config, std::move(rope)));
    ffn_norm_ = bind_child("ffn_norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, infinilm::runtime::DataType::kFloat32));
    ffn_ = bind_child("ffn", std::make_shared<DeepseekV4MoE>(runtime, config, config->get<size_t>("num_hash_layers"), rank_info, backend, ep_config));
    enorm_ = bind_child("enorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    hnorm_ = bind_child("hnorm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    e_proj_ = bind_child("e_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, hidden, dense_quant(), false, config->get_dtype()));
    h_proj_ = bind_child("h_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(runtime, hidden, hidden, dense_quant(), false, config->get_dtype()));
    const bool shard_head = rank_info.tp_size > 1
                         && vocab % static_cast<size_t>(rank_info.tp_size) == 0
                         && std::getenv("INFINILM_DSV4_MTP_TP_HEAD") != nullptr;
    if (shard_head) {
        head_tp_size_ = static_cast<size_t>(rank_info.tp_size);
        head_tp_comm_ = rank_info.comm;
        head_ = bind_child("head", std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                                       runtime, hidden, vocab, dense_quant(), false, config->get_dtype(),
                                       rank_info.tp_rank, rank_info.tp_size));
    } else {
        head_ = bind_child("head", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                       runtime, hidden, vocab, dense_quant(), false, config->get_dtype()));
    }
    norm_ = bind_child("norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, config->get_dtype()));
    emb_ = bind_child("emb", std::make_shared<infinilm::layers::Embedding>(runtime, vocab, hidden, std::nullopt, config->get_dtype()));
    hc_attn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_fn", hc_attn_fn_);
    hc_attn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_base", hc_attn_base_);
    hc_attn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_attn_scale", hc_attn_scale_);
    hc_ffn_fn_ = infinilm::weights::Weight(runtime, {24, 16384}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_fn", hc_ffn_fn_);
    hc_ffn_base_ = infinilm::weights::Weight(runtime, {24}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_base", hc_ffn_base_);
    hc_ffn_scale_ = infinilm::weights::Weight(runtime, {3}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_ffn_scale", hc_ffn_scale_);
    hc_head_fn_ = infinilm::weights::Weight(
        runtime, {hc_mult_, hc_mult_ * hidden},
        infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_fn", hc_head_fn_);
    hc_head_base_ = infinilm::weights::Weight(
        runtime, {hc_mult_}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_base", hc_head_base_);
    hc_head_scale_ = infinilm::weights::Weight(
        runtime, {1}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_scale", hc_head_scale_);
    hc_head_rms_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        hc_head_rms_weight_, 1.0, hc_head_rms_weight_);
}

infinilm::runtime::Tensor DeepseekV4MTP::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &input_ids,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!hidden_states || (hidden_states->ndim() != 3 && hidden_states->ndim() != 4)) {
        throw std::invalid_argument(
            "DeepseekV4 MTP target hidden state must be rank 3 or 4");
    }

    auto embedded = emb_->forward(runtime, input_ids);
    if (embedded->ndim() != 3 || embedded->shape().back() != hidden_size_) {
        throw std::invalid_argument("DeepseekV4 MTP embedding shape is invalid");
    }
    const size_t batch = embedded->size(0);
    const size_t seq = embedded->size(1);
    const size_t tokens = batch * seq;

    infinilm::runtime::Tensor target_streams;
    if (hidden_states->ndim() == 4) {
        if (hidden_states->shape() != infinilm::runtime::Shape{batch, seq, hc_mult_, hidden_size_}) {
            throw std::invalid_argument(
                "DeepseekV4 MTP stream target shape does not match inputs");
        }
        target_streams = hidden_states;
    } else {
        if (hidden_states->shape() != infinilm::runtime::Shape{batch, seq, hc_mult_ * hidden_size_}) {
            throw std::invalid_argument(
                "DeepseekV4 MTP flattened target shape does not match inputs");
        }
        target_streams = hidden_states->view(
            {batch, seq, hc_mult_, hidden_size_});
    }

    auto masked_embedding = infinilm::runtime::Tensor::empty(
        runtime, embedded->shape(), embedded->dtype());
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        embedded, false, masked_embedding);
    infinilm::execution::submit<infini::ops::MtpMaskEmbedding>(
        runtime,
        infini::ops::MtpMaskEmbedding::DefaultConfig(
            runtime.device().type()),
        masked_embedding, positions);
    auto normalized_embedding = enorm_->forward(runtime, masked_embedding);
    auto embedding_projection = e_proj_->forward(runtime, normalized_embedding);
    auto embedding_stream = embedding_projection->view(
        {batch, seq, 1, hidden_size_});
    auto expanded_embedding = v4_broadcast_materialized(
        runtime, embedding_stream,
        {static_cast<int64_t>(batch), static_cast<int64_t>(seq),
         static_cast<int64_t>(hc_mult_), static_cast<int64_t>(hidden_size_)});

    auto flat_target = target_streams->view(
        {tokens * hc_mult_, hidden_size_});
    auto normalized_target = hnorm_->forward(runtime, flat_target);
    auto target_projection = h_proj_->forward(runtime, normalized_target)
                                 ->view({batch, seq, hc_mult_, hidden_size_});
    auto x = infinilm::runtime::Tensor::empty(
        runtime, target_projection->shape(), target_projection->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        expanded_embedding, target_projection, x);

    auto output = forward_quantized_layer(
        runtime, x, positions, input_ids, forward_context,
        *attn_, *ffn_, *attn_norm_, *ffn_norm_,
        {hc_attn_fn_, hc_attn_scale_, hc_attn_base_},
        {hc_ffn_fn_, hc_ffn_scale_, hc_ffn_base_},
        static_cast<int64_t>(hc_mult_), hc_sinkhorn_iters_, norm_eps_, hc_eps_);
    return output->view({batch, seq, hc_mult_ * hidden_size_});
}

infinilm::runtime::Tensor DeepseekV4MTP::logits(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    if (!hidden_states || (hidden_states->ndim() != 3 && hidden_states->ndim() != 4)) {
        throw std::invalid_argument("DeepseekV4 MTP logits hidden state is invalid");
    }
    infinilm::runtime::Tensor streams;
    if (hidden_states->ndim() == 4) {
        streams = hidden_states;
    } else {
        const auto shape = hidden_states->shape();
        if (shape.back() != hc_mult_ * hidden_size_) {
            throw std::invalid_argument(
                "DeepseekV4 MTP logits hidden size mismatch");
        }
        streams = hidden_states->view(
            {shape[0], shape[1], hc_mult_, hidden_size_});
    }
    auto compressed = apply_hc_head(
        runtime, streams, hc_head_fn_, hc_head_scale_, hc_head_base_,
        hc_head_rms_weight_, norm_eps_);
    auto normalized = norm_->forward(runtime, compressed);
    return gather_v4_vocab_logits(
        runtime, head_->forward(runtime, normalized), head_tp_size_, head_tp_comm_);
}

DeepseekV4Model::DeepseekV4Model(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> config,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend backend,
                                 const layers::moe::EPConfig &ep_config,
                                 bool,
                                 std::shared_ptr<infinilm::layers::RoPE> rope,
                                 std::shared_ptr<infinilm::layers::RoPE> compressed_rope) {
    models::validate_runtime_construction(config, runtime, rank_info);
    config_ = config;
    const auto dtype = config->get_dtype();
    const size_t vocab = config->get<size_t>("vocab_size");
    const size_t hidden = config->get<size_t>("hidden_size");
    embed_tokens_ = bind_child("embed_tokens", std::make_shared<infinilm::layers::Embedding>(runtime, vocab, hidden, std::nullopt, dtype));
    const size_t layers = config->get<size_t>("num_hidden_layers");
    const auto &config_json = config->get_config_json();
    layers_.reserve(layers);
    for (size_t i = 0; i < layers; ++i) {
        size_t compress_ratio = 0;
        if (config_json.contains("compress_ratios") && i < config_json["compress_ratios"].size()) {
            compress_ratio = config_json["compress_ratios"][i].get<size_t>();
        }
        auto layer_rope = compress_ratio > 1 ? compressed_rope : rope;
        auto layer = std::make_shared<DeepseekV4DecoderLayer>(
            runtime, config, i, rank_info, backend, ep_config,
            std::move(layer_rope));
        layers_.push_back(bind_child("layers." + std::to_string(i), std::move(layer)));
    }
    norm_ = bind_child("norm", std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, config->get<double>("rms_norm_eps"), config->get_dtype()));
    hc_mult_ = config->get_or<size_t>("hc_mult", 4);
    hc_sinkhorn_iters_ = config->get_or<size_t>("hc_sinkhorn_iters", 20);
    hc_eps_ = config->get_or<double>("hc_eps", 1e-6);
    hc_head_fn_ = infinilm::weights::Weight(runtime, {hc_mult_, hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    hc_head_base_ = infinilm::weights::Weight(runtime, {hc_mult_}, infinilm::runtime::DataType::kFloat32);
    hc_head_scale_ = infinilm::weights::Weight(runtime, {1}, infinilm::runtime::DataType::kFloat32);
    bind_weight("hc_head_fn", hc_head_fn_);
    bind_weight("hc_head_base", hc_head_base_);
    bind_weight("hc_head_scale", hc_head_scale_);
    hc_head_rms_weight_ = infinilm::runtime::Tensor::empty_parameter(
        runtime, {hc_mult_ * hidden}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        hc_head_rms_weight_, 1.0, hc_head_rms_weight_);
}

infinilm::runtime::Tensor DeepseekV4Model::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto input_ids = input.input_ids.value();
    auto positions = input.position_ids.value();
    auto embedded = embed_tokens_->forward(runtime, input_ids);
    const auto shape = embedded->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("DeepseekV4 embedding must be rank 3");
    }
    auto stream_view = embedded->view({shape[0], shape[1], 1, shape[2]});
    auto hidden_states = v4_broadcast_materialized(
        runtime, stream_view,
        {static_cast<int64_t>(shape[0]), static_cast<int64_t>(shape[1]),
         static_cast<int64_t>(hc_mult_), static_cast<int64_t>(shape[2])});
    infinilm::runtime::Tensor residual;
    hidden_states = forward_decoder_layers(hidden_states, layers_.size(), [&](size_t index, const auto &input) {
        return layers_[index]->forward(positions, input_ids, input, residual, forward_context);
    });
    return hidden_states->view(
        {shape[0], shape[1], hc_mult_ * shape[2]});
}

infinilm::runtime::Tensor DeepseekV4Model::head_hidden(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &target_hidden_states) const {
    if (!target_hidden_states || target_hidden_states->ndim() != 3) {
        throw std::invalid_argument(
            "DeepseekV4 target hidden state must be [batch, seq, 4 * hidden]");
    }
    const auto shape = target_hidden_states->shape();
    const size_t hidden = config_->get<size_t>("hidden_size");
    if (shape.back() != hc_mult_ * hidden) {
        throw std::invalid_argument("DeepseekV4 target hidden size mismatch");
    }
    auto streams = target_hidden_states->view(
        {shape[0], shape[1], hc_mult_, hidden});
    auto compressed = apply_hc_head(
        runtime, streams, hc_head_fn_, hc_head_scale_, hc_head_base_,
        hc_head_rms_weight_, config_->get<double>("rms_norm_eps"));
    auto normalized = norm_->forward(runtime, compressed);
    return normalized;
}

DeepseekV4ForCausalLM::DeepseekV4ForCausalLM(infinilm::runtime::Runtime &runtime,
                                             std::shared_ptr<infinilm::config::ModelConfig> config,
                                             const engine::distributed::RankInfo &rank_info,
                                             backends::AttentionBackend backend,
                                             const layers::moe::EPConfig &ep_config,
                                             bool use_mla)
    : use_mla_(use_mla) {
    models::validate_runtime_construction(config, runtime, rank_info);
    model_config_ = config;
    rope_ = make_deepseek_v4_rope(runtime, config, false);
    compressed_rope_ = make_deepseek_v4_rope(runtime, config, true);
    model_ = bind_child("model", std::make_shared<DeepseekV4Model>(
                                     runtime, config, rank_info, backend, ep_config, use_mla, rope_,
                                     compressed_rope_));
    tp_rank_ = static_cast<infinilm::runtime::Size>(rank_info.tp_rank);
    tp_size_ = static_cast<infinilm::runtime::Size>(rank_info.tp_size);
    tp_comm_ = rank_info.comm;
    lm_head_ = bind_child(
        "lm_head",
        std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
            runtime, config->get<size_t>("hidden_size"),
            config->get<size_t>("vocab_size"), dense_quant(), false,
            config->get_dtype(), tp_rank_, tp_size_));
    if (config->get<size_t>("num_nextn_predict_layers") > 0
        && std::getenv("INFINILM_DISABLE_MTP") == nullptr) {
        mtp_ = bind_child("mtp.0", std::make_shared<DeepseekV4MTP>(
                                       runtime, config, rank_info, backend, ep_config, rope_));
    }
}

infinilm::InfinilmModel::Output DeepseekV4ForCausalLM::forward(const Input &input, infinilm::global_state::ForwardContext &forward_context) const {
    for (auto &[ratio, state] : forward_context.deepseek_v4_sas_metadata) {
        if (state) {
            state->ready = false;
        }
    }
    for (auto &[ratio, state] :
         forward_context.deepseek_v4_compressor_metadata) {
        if (state) {
            state->ready = false;
        }
    }
    for (auto &[key, state] : forward_context.deepseek_v4_rope) {
        if (state) {
            state->gathered_this_forward = false;
        }
    }

    forward_context.attn_metadata.packed_mtp_draft = input.sample_all_positions && input.target_hidden_states.has_value();
    prepare_v4_qli_metadata_before_kernels(input, forward_context, model_config_);
    forward_context.attn_metadata.masked_kv_slots = false;
    if (input.target_hidden_states && mtp_) {
        forward_context.attn_metadata.masked_kv_slots = std::getenv("INFINILM_DSV4_MTP_SAFE_SLOT_SCATTER") != nullptr;
        auto mtp_hidden = mtp_->forward(input.position_ids.value(), input.input_ids.value(),
                                        input.target_hidden_states.value(), forward_context);
        auto &runtime = forward_context.require_runtime();
        auto logits_hidden = mtp_hidden;
        if (input.draft_logits_indices) {
            const auto &indices = input.draft_logits_indices.value();
            const size_t width = mtp_hidden->shape().back();
            auto selected = infinilm::runtime::Tensor::empty(
                runtime, {indices->numel(), width}, mtp_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                indices, mtp_hidden->view({mtp_hidden->numel() / width, width}), selected);
            logits_hidden = selected->view({indices->numel(), 1, width});
        }
        auto mtp_logits = mtp_->logits(runtime, logits_hidden);
        return {mtp_logits, mtp_hidden};
    }
    auto target_hidden = model_->forward(input, forward_context);
    const auto full_hidden = input.return_all_hidden_states ? target_hidden : infinilm::runtime::Tensor{};
    auto &runtime = forward_context.require_runtime();
    if (!input.sample_all_positions
        && forward_context.attn_metadata.last_token_ids
        && forward_context.attn_metadata.last_token_ids.value()
        && target_hidden->size(0) == 1 && target_hidden->size(1) > 1) {
        const auto &indices = forward_context.attn_metadata.last_token_ids.value();
        const size_t requests = indices->size(0);
        const size_t hidden_width = target_hidden->size(2);
        auto selected = infinilm::runtime::Tensor::empty(
            runtime, {requests, hidden_width}, target_hidden->dtype());
        infinilm::execution::submit<infini::ops::Embedding>(
            runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
            indices,
            target_hidden->view({target_hidden->numel() / hidden_width,
                                 hidden_width}),
            selected);
        target_hidden = selected->view({requests, 1, hidden_width});
    }
    auto hidden = model_->head_hidden(runtime, target_hidden);
    auto logits = gather_v4_vocab_logits(
        runtime, lm_head_->forward(runtime, hidden), tp_size_, tp_comm_);
    return {logits, full_hidden ? full_hidden : target_hidden};
}

void DeepseekV4ForCausalLM::reset_cache(const cache::CacheConfig *cache_config,
                                        global_state::ForwardContext &forward_context,
                                        backends::AttentionBackend backend,
                                        const engine::distributed::RankInfo &rank) {
    (void)use_mla_;
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }
    auto next_config = cache_config->unique_copy();
    auto next_caches = allocate_cache_tensors(
        forward_context.require_runtime(), rank, cache_config, model_config_, backend);
    cache_config_ = std::move(next_config);
    forward_context.kv_cache_vec = std::move(next_caches);

    size_t max_batch_size = 1;
    if (const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config)) {
        max_batch_size = paged_config->max_batch_size();
    } else if (const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config)) {
        max_batch_size = static_config->max_batch_size();
    }

    auto &runtime = forward_context.require_runtime();
    forward_context.deepseek_v4_qli_metadata.clear();
    std::vector<std::array<int32_t, 1024>> host_metadata;
    std::vector<infinilm::runtime::Runtime::HostUpload> uploads;
    host_metadata.reserve(max_batch_size);
    uploads.reserve(max_batch_size);
    for (size_t batch_size = 1; batch_size <= max_batch_size; ++batch_size) {
        auto state = std::make_shared<global_state::DeepseekV4QliMetadataState>();
        host_metadata.emplace_back(make_qli_metadata_host(batch_size, batch_size, batch_size));
        state->tensor = infinilm::runtime::Tensor::empty(
            runtime, {host_metadata.back().size()}, infinilm::runtime::DataType::kInt32);
        uploads.push_back(
            {state->tensor->data(), host_metadata.back().data(), state->tensor->nbytes()});
        state->query_length = batch_size;
        state->pre_uploaded = true;
        forward_context.deepseek_v4_qli_metadata.emplace(batch_size, std::move(state));
    }
    runtime.memcpyH2DBatch(uploads);
}

std::shared_ptr<infinilm::config::ModelConfig> create_deepseek_v4_model_config(std::shared_ptr<infinilm::config::ModelConfig> config) {
    if (!config || config->get<std::string>("model_type") != "deepseek_v4") {
        throw std::invalid_argument("DeepseekV4 requires model_type=deepseek_v4");
    }
    auto &j = config->get_config_json();
    for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads", "head_dim", "q_lora_rank", "o_lora_rank", "o_groups", "n_routed_experts", "num_experts_per_tok", "moe_intermediate_size"}) {
        if (config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument(std::string("DeepseekV4 requires positive ") + key);
        }
    }
    j["num_key_value_heads"] = 1;
    j["intermediate_size"] = j["moe_intermediate_size"];
    j["num_experts"] = j["n_routed_experts"];
    j["mlp_bias"] = false;
    j["attention_bias"] = false;
    j["attention_output_bias"] = false;
    if (!j.contains("dtype") && j.contains("torch_dtype")) {
        j["dtype"] = j["torch_dtype"];
    }
    if (!j.contains("num_hash_layers")) {
        j["num_hash_layers"] = 3;
    }
    if (!j.contains("num_nextn_predict_layers")) {
        j["num_nextn_predict_layers"] = 1;
    }
    return config;
}

} // namespace infinilm::models::deepseek_v4::w8a8

#include "../../config/model_config.hpp"
#include "../infinilm_model.hpp"
#include "../models_registry.hpp"
#include "operator_support.hpp"

namespace infinilm::models::deepseek_v4 {
namespace {
template <typename Model>
std::shared_ptr<InfinilmModel> create_model(
    std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
    engine::distributed::RankInfo rank, backends::AttentionBackend backend,
    layers::moe::EPConfig ep, bool use_mla) {
    return std::make_shared<Model>(runtime, std::move(config), rank, backend, ep, use_mla);
}

struct ModelFactory {
    decltype(&configure_channel) configure;
    decltype(&create_channel) create;
    bool (*supported)(infini::rt::Device::Type);
    const char *description;
};

ModelFactory select_factory(const config::ModelConfig &config) {
    if (config.has_dspark_draft()) {
        return {configure_dspark, create_dspark, supports_dspark, "DSpark"};
    }
    if (config.uses_int8_experts_and_projection()) {
        return {configure_quantized_attention, create_quantized_attention, supports_quantized_attention, "INT8 attention"};
    }
    if (config.uses_channel_experts()) {
        return {configure_channel, create_channel, supports_channel_experts, "channel experts"};
    }
    if (config.is_dynamic_w8a8()) {
        return {w8a8::create_deepseek_v4_model_config, create_model<w8a8::DeepseekV4ForCausalLM>,
                supports_dynamic_w8a8, "dynamic W8A8"};
    }
    if (config.get_quant_scheme() == quantization::QuantScheme::BLOCK_FP8) {
        return {fp8::create_deepseek_v4_model_config, create_model<fp8::DeepseekV4ForCausalLM>,
                supports_block_fp8, "block FP8"};
    }
    throw std::invalid_argument("Unsupported DeepSeek V4 checkpoint quantization");
}

std::shared_ptr<config::ModelConfig> configure(std::shared_ptr<config::ModelConfig> config) {
    if (!config) {
        throw std::invalid_argument("Missing DeepSeek V4 model configuration");
    }
    const auto factory = select_factory(*config);
    return factory.configure(std::move(config));
}

std::shared_ptr<InfinilmModel> create(
    std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
    engine::distributed::RankInfo rank, backends::AttentionBackend backend,
    layers::moe::EPConfig ep, bool use_mla) {
    const auto factory = select_factory(*config);
    if (!factory.supported(runtime.device().type())) {
        throw std::invalid_argument(std::string("Missing DeepSeek V4 operators on selected device for ") + factory.description);
    }
    return factory.create(std::move(config), runtime, rank, backend, ep, use_mla);
}

const bool registered = [] {
    register_model_config("deepseek_v4", configure);
    register_causal_lm_model("deepseek_v4", create);
    return true;
}();
} // namespace
} // namespace infinilm::models::deepseek_v4
