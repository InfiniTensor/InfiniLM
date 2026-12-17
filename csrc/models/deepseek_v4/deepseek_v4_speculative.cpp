#if defined(INFINILM_V4_BLOCK_FP8)
#include "../../execution/tensor_expressions.hpp"
#include "../../global_state/forward_context.hpp"
#include "deepseek_v4_for_causal_lm.hpp"
#include "deepseek_v4_ops.hpp"

#include <algorithm>

namespace infinilm::models::deepseek_v4 {
InfinilmModel::Output DeepseekV4ForCausalLM::forward_speculative(const Input &input, global_state::ForwardContext &context) const {
    auto &runtime = context.require_runtime();
    auto &cache = cache_state(context);
    const auto physical_rows = validate_static_input(input, context, cache);
    const auto &cache_rows = cache.rows;
    const auto type = runtime.device().type();
    const auto &ids = *input.input_ids;
    const auto &round = *input.speculative_round;
    const auto batch = physical_rows.size(), depth = round.draft_tokens;
    auto *staging = decode_plans_.empty() ? nullptr : &decode_staging_;
    if (!mtp_ || input.target_hidden_states || depth >= 128 || batch > 2048 / (depth + 1)
        || round.requests.size() != batch) {
        throw std::invalid_argument("DeepSeek V4 speculative round requires MTP, one limit row per request and verification within one decoder chunk");
    }
    const auto length = depth + 1;
    const auto original_metadata = context.attn_metadata;
    const auto &host = *original_metadata.static_host_inputs;
    const auto *past = reinterpret_cast<const int32_t *>((*host.past_sequence_lengths)->data());
    // A fresh prefill can reuse a row with a previous request's draft state.
    const auto has_draft = [&](size_t i) {
        return past[i] != 0 && cache_rows[physical_rows[i]]->mtp_next_position != 0;
    };
    const bool resumed = has_draft(0);
    const auto capacity = static_cast<const cache::StaticKVCacheConfig *>(cache_config_.get())->max_cache_len();
    std::vector<size_t> starts(batch);
    size_t limit_width = 2;
    for (size_t i = 0; i < batch; ++i) {
        starts[i] = past[i];
        const auto &request = round.requests[i];
        if (request.remaining_tokens <= 0 || has_draft(i) != resumed) {
            throw std::invalid_argument("DeepSeek V4 speculative requests require positive output budgets and matching draft state");
        }
        limit_width = std::max(limit_width, 2 + request.eos_token_ids.size());
        const auto &state = cache_rows[physical_rows[i]];
        if (resumed) {
            if (ids->size(1) != 1 || !starts[i] || !state || state->mtp_next_position != starts[i]
                || !state->next_token || !state->draft_token || !state->draft_hidden) {
                throw std::invalid_argument("DeepSeek V4 speculative continuation requires matching target and MTP cache state");
            }
        } else if (depth && starts[i] && state->mtp_next_position != starts[i]) {
            throw std::invalid_argument("DeepSeek V4 speculative start must match the MTP cache position");
        }
        const auto verify_start = starts[i] + (resumed ? 0 : ids->size(1));
        if ((resumed || depth) && length > capacity - verify_start) {
            throw std::invalid_argument("DeepSeek V4 speculative verification exceeds the cache capacity");
        }
    }
    execution::graph::Graph::ExecutionReport execution_report;
    const auto record_execution = [&](Output output) {
        if (const auto &graph = output.graph_execution) {
            execution_report.operator_count += graph->operator_count;
            execution_report.device_graph_segments += graph->device_graph_segments;
            execution_report.host_segments += graph->host_segments;
            execution_report.capture_attempted |= graph->capture_attempted;
        } else {
            ++execution_report.eager_model_steps;
        }
        return output;
    };
    const auto cpu_tensor = [](auto values, const runtime::Shape &shape, DataType dtype) {
        auto storage = std::make_shared<decltype(values)>(std::move(values));
        return Tensor::from_blob(storage->data(), shape, dtype, {runtime::Device::Type::kCpu}, storage);
    };
    const auto call = [&](const Tensor &tokens, const std::vector<size_t> &positions,
                          const Tensor &hidden, bool all, bool all_hidden) {
        const auto count = tokens->size(1);
        std::vector<int32_t> past(batch), total(batch), rows(batch);
        std::vector<int64_t> pos(batch * count);
        for (size_t i = 0; i < batch; ++i) {
            past[i] = positions[i];
            total[i] = positions[i] + count;
            rows[i] = physical_rows[i];
            for (size_t t = 0; t < count; ++t) {
                pos[i * count + t] = positions[i] + t;
            }
        }
        context.attn_metadata.static_host_inputs = global_state::StaticHostInputs{
            cpu_tensor(std::move(pos), {batch, count}, DataType::kInt64),
            cpu_tensor(std::move(past), {batch}, DataType::kInt32),
            cpu_tensor(std::move(total), {batch}, DataType::kInt32),
            cpu_tensor(std::move(rows), {batch, 1}, DataType::kInt32)};
        Input args;
        args.input_ids = tokens->contiguous(runtime);
        if (hidden) {
            args.target_hidden_states = hidden;
        }
        args.sample_all_positions = all;
        const auto mode = all_hidden ? OutputMode::GreedyAllHidden : OutputMode::Greedy;
        return record_execution(forward_impl(args, context, staging, mode));
    };

    std::vector<int64_t> limits(batch * limit_width, -1);
    for (size_t i = 0; i < batch; ++i) {
        const auto &request = round.requests[i];
        auto row = limits.begin() + i * limit_width;
        row[0] = std::min(request.remaining_tokens, static_cast<int64_t>(length + 1));
        row[1] = resumed;
        std::copy(request.eos_token_ids.begin(), request.eos_token_ids.end(), row + 2);
    }
    auto device_limits = Tensor::empty(runtime, {batch, limit_width}, DataType::kInt64);
    auto host_limits = cpu_tensor(std::move(limits), {batch, limit_width}, DataType::kInt64);
    if (staging) {
        staging->copy_to_device(runtime, device_limits, {host_limits});
    } else {
        device_limits->copy_from(runtime, host_limits);
    }

    auto candidates = Tensor::empty(runtime, {batch, length}, DataType::kInt64);
    Tensor draft_hidden;
    if (!resumed) {
        auto args = input;
        args.speculative_round.reset();
        args.sample_all_positions = false;
        auto target = record_execution(forward_impl(args, context, staging, OutputMode::GreedyAllHidden));
        auto anchor = target.output_ids;
        if (!depth) {
            auto tokens = anchor->to(runtime, {runtime::Device::Type::kCpu});
            decode_staging_.used = 0;
            return {{}, {}, tokens, {0, 0}, std::move(target.graph_execution)};
        }
        auto shifted = Tensor::empty(runtime, ids->shape(), DataType::kInt64);
        const auto count = ids->size(1);
        if (count > 1) {
            copy(runtime, ids->narrow({{1, 1, count - 1}}), shifted->narrow({{1, 0, count - 1}}));
        }
        copy(runtime, anchor, shifted->narrow({{1, count - 1, 1}}));
        auto draft = call(shifted, starts, target.hidden_states, false, false);
        copy(runtime, anchor, candidates->narrow({{1, 0, 1}}));
        copy(runtime, draft.output_ids, candidates->narrow({{1, 1, 1}}));
        draft_hidden = draft.hidden_states;
    } else {
        // Gather directly into verification order, including after row compaction.
        // Only a second draft step needs the previous hidden states.
        std::vector<Tensor> sources, targets, hiddens;
        sources.reserve(batch * 2);
        targets.reserve(batch * 2);
        for (size_t i = 0; i < batch; ++i) {
            const auto &state = cache_rows[physical_rows[i]];
            sources.push_back(state->next_token);
            targets.push_back(candidates->narrow({{0, i, 1}, {1, 0, 1}}));
            if (depth) {
                sources.push_back(state->draft_token);
                targets.push_back(candidates->narrow({{0, i, 1}, {1, 1, 1}}));
            }
            if (depth > 1) {
                hiddens.push_back(state->draft_hidden);
            }
        }
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(type), sources, targets);
        if (depth > 1) {
            draft_hidden = execution::cat_alloc(runtime, std::move(hiddens), 0);
        }
    }

    std::vector<cache::DeepseekV4Cache *> states;
    for (size_t i = 0; i < batch; ++i) {
        auto state = cache_rows[physical_rows[i]].get();
        starts[i] = state->next_position;
        states.push_back(state);
    }
    // With no EOS list, a resumed one-draft round commits at least the
    // anchor, even when the remaining output budget is just one token.
    const bool overlap = resumed && depth == 1 && limit_width == 2 && type == runtime::Device::Type::kMoore;
    if (overlap) {
        cache::DeepseekV4Cache::save_overlap(runtime, states);
    } else {
        cache::DeepseekV4Cache::save(runtime, states, length);
    }
    for (size_t step = 1; step < depth; ++step) {
        auto positions = starts;
        for (auto &p : positions) {
            p += step - 1;
        }
        auto draft = call(candidates->narrow({{1, step, 1}}), positions, draft_hidden, false, false);
        draft_hidden = draft.hidden_states;
        copy(runtime, draft.output_ids, candidates->narrow({{1, step + 1, 1}}));
    }
    auto verified = call(candidates, starts, {}, true, true);
    auto verified_tokens = verified.output_ids;
    auto accepted = Tensor::empty(runtime, {batch, length + 3}, DataType::kInt64);
    execution::submit<infini::ops::SpeculativeAcceptInfinilm>(runtime, infini::ops::SpeculativeAcceptInfinilm::DefaultConfig(type),
                                                              candidates, verified_tokens, device_limits, accepted);
    if (overlap) {
        // Commit uses only the independent MTP ring. Wait for the existing
        // result transfer before deciding which target histories to restore.
        for (size_t i = 0; i < batch; ++i) {
            states[i]->next_position = starts[i];
        }
    } else {
        cache::DeepseekV4Cache::restore(runtime, states, accepted);
    }
    // Columns are [committed count, matched count, anchor, following tokens].
    // Fixed-width commit is causal. The device count selects the last valid
    // MTP seed and hidden state.
    auto committed = call(accepted->narrow({{1, 3, length}}), starts, verified.hidden_states, true, true);
    auto committed_tokens = committed.output_ids;
    auto next = Tensor::empty(runtime, {batch, 1}, DataType::kInt64);
    auto next_seed = Tensor::empty(runtime, {batch, 1}, DataType::kInt64);
    auto next_hidden = Tensor::empty(runtime, {batch, 1, 4, model_config_->get<size_t>("hidden_size")}, DataType::kBFloat16);
    execution::submit<infini::ops::SpeculativeSelectInfinilm>(runtime, infini::ops::SpeculativeSelectInfinilm::DefaultConfig(type),
                                                              accepted, committed_tokens, committed.hidden_states, next, next_seed, next_hidden);
    for (size_t i = 0; i < batch; ++i) {
        states[i]->next_token = next->narrow({{0, i, 1}});
        states[i]->draft_token = next_seed->narrow({{0, i, 1}});
        states[i]->draft_hidden = next_hidden->narrow({{0, i, 1}});
    }

    // One completed result transfer per round, after all device state updates.
    // The CPU only publishes tokens and updates scheduler-facing positions.
    const auto completed = accepted->to(runtime, {runtime::Device::Type::kCpu});
    // The completed result transfer covers all uploads in this round.
    decode_staging_.used = 0;
    const auto *values = reinterpret_cast<const int64_t *>(completed->data());
    std::vector<int64_t> tokens(batch * (length + 1), -1);
    if (overlap) {
        cache::DeepseekV4Cache::restore_overlap(runtime, states, values, length + 3);
    }
    size_t accepted_total = 0;
    for (size_t i = 0; i < batch; ++i) {
        const auto *row = values + i * (length + 3);
        const auto count = static_cast<size_t>(row[0]);
        states[i]->next_position = states[i]->mtp_next_position = starts[i] + count;
        std::copy_n(row + 2 + resumed, count + 1 - resumed, tokens.begin() + i * (length + 1));
        accepted_total += row[1] - 1;
    }
    context.attn_metadata = original_metadata;
    Output output{{}, {}, cpu_tensor(std::move(tokens), {batch, length + 1}, DataType::kInt64), {accepted_total, batch * depth}};
    if (execution_report.device_graph_segments || execution_report.host_segments) {
        output.graph_execution = std::move(execution_report);
    }
    return output;
}
} // namespace infinilm::models::deepseek_v4
#endif
