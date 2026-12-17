#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_for_causal_lm.hpp"
#include "../../engine/compiler/graph_compiler.hpp"
#include "../../engine/compiler/prepare_state_guard.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../models_registry.hpp"
#include "deepseek_v4_ops.hpp"

#include <unordered_set>

namespace infinilm::models::deepseek_v4 {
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
        || runtime.device().type() != runtime::Device::Type::kMoore || use_mla) {
        throw std::invalid_argument("DeepSeek V4 requires MUSA, PP=1, static attention and use_mla=false");
    }
    if (config->get<size_t>("o_groups") % rank.tp_size || config->get<size_t>("num_attention_heads") % rank.tp_size
        || config->get<size_t>("n_routed_experts") < static_cast<size_t>(rank.tp_size)
        || (rank.tp_size > 1 && ep.backend != layers::moe::EPBackend::Disabled
            && (ep.backend != layers::moe::EPBackend::LocalAllReduce || ep.ep_size != static_cast<size_t>(rank.tp_size)))) {
        throw std::invalid_argument("DeepSeek V4 TP must divide attention heads/O groups; EP requires local_allreduce matching TP");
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
        output.output_ids = greedy_tokens(runtime, output.logits, rank_);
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
            output.output_ids = greedy_tokens(runtime, output.logits, rank_);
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
    for (size_t layer = 0; layer < layers_.size(); ++layer) {
        std::vector<cache::DeepseekV4LayerState *> layer_states;
        for (auto state : batch_states) {
            layer_states.push_back(&state->layers[layer]);
        }
        x = layers_[layer]->forward(runtime, x, ids->view({batch * tokens}), starts, layer_states,
                                    batch_positions, query_positions, layers_[layer]->ratio() ? compress_rope_ : window_rope_, schedules, plan, layer);
    }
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
        return {local, hidden_states, greedy_tokens(runtime, local, rank_)};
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
} // namespace infinilm::models::deepseek_v4

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(deepseek_v4, infinilm::models::deepseek_v4::DeepseekV4ForCausalLM,
                                           infinilm::models::deepseek_v4::create_deepseek_v4_model_config);
}
#endif
