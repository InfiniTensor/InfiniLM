#include "../scheduler/replica_batch.hpp"
#include "batch_input_builder.hpp"
#include "infer_engine.hpp"
#include <algorithm>

namespace infinilm::v2 {

SampleBatch NativeServingEngine::forward_replicas(const ScheduleBatch &batch) {
    const auto dp = group_->replica_count();
    auto parts = batch.empty() ? std::vector<ReplicaBatch>(dp) : split_replicas(batch, dp);
    std::vector<size_t> counts;
    for (const auto &part : parts) {
        counts.push_back(part.batch.input_token_count);
    }

    // Prepare all inputs before waking any worker: collectives cannot make
    // progress if one replica fails input construction after the others launch.
    std::vector<engine::StepPlan> inputs(dp);
    bool prefill = batch.has_prefill();
    if (auto *steps = loop_.steps()) {
        auto plan = steps->agree(counts, prefill);
        if (plan.stop) {
            return {};
        }
        if (!plan.total_tokens) {
            steps->park();
            return {};
        }
        counts = std::move(plan.replica_tokens);
        prefill = plan.has_prefill;
    }
    // Every participant chooses the same immutable plan using the global
    // counts, including nodes with no requests in this wave.
    if (!prefill && loop_.steps()) {
        const auto largest = *std::max_element(counts.begin(), counts.end());
        const auto bucket = group_->decode_bucket(largest);
        if (bucket && bucket <= scheduler_.block_size_) {
            for (auto &part : parts) {
                pad_replica_decode(part, bucket, scheduler_.num_blocks_);
            }
            std::fill(counts.begin(), counts.end(), bucket);
        }
    }
    for (size_t i = 0; i < dp; ++i) {
        auto &input = inputs[i];
        if (!parts[i].batch.empty()) {
            input = BatchInputBuilder::build(parts[i].batch, scheduler_.block_size_);
        }
        // Even an idle or decode-only replica must post the same expert
        // collectives as its peers when another replica is prefilling.
        input.global_has_prefill = prefill;
        input.replica_tokens = counts;
    }
    auto outputs = group_->run_replicas(std::move(inputs));
    SampleBatch result;
    result.ids.resize(batch.requests.size());
    for (size_t i = 0; i < dp; ++i) {
        auto &part = outputs.samples[i];
        if (!part.scores.empty() && result.scores.empty()) {
            result.scores.resize(batch.requests.size());
        }
        for (size_t row = 0; row < parts[i].original_rows.size(); ++row) {
            auto dst = parts[i].original_rows[row];
            result.ids[dst] = part.ids.at(row);
            if (!part.scores.empty()) {
                result.scores[dst] = std::move(part.scores.at(row));
            }
        }
    }
    if (!prefill && !parts.front().batch.empty() && outputs.full_graph) {
        std::lock_guard lock(scheduler_.scheduler_mutex_);
        ++scheduler_.timing_metrics_.graph_decode_steps;
    }
    return result;
}

} // namespace infinilm::v2
