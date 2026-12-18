#include "../scheduler/replica_batch.hpp"
#include "batch_input_builder.hpp"
#include "execution_ticket.hpp"
#include "infer_engine.hpp"
#include <algorithm>

namespace infinilm::v2 {

std::vector<int64_t> NativeServingEngine::forward_replicas(const ScheduleBatch &batch) {
    std::lock_guard lock(submission_mutex_);
    if (weight_state_ != WeightState::Ready && (weight_state_ != WeightState::Loading || weight_load_started_)) {
        throw std::logic_error("cannot execute an incomplete or failed weight load");
    }
    const size_t dp = attention_groups_.size();
    const size_t tp = workers_.size() / dp;
    auto parts = batch.empty() ? std::vector<ReplicaBatch>(dp) : split_replicas(batch, dp);
    std::vector<size_t> counts;
    for (const auto &part : parts) {
        counts.push_back(part.batch.input_token_count);
    }

    // Prepare all inputs before waking any worker: collectives cannot make
    // progress if one replica fails input construction after the others launch.
    std::vector<Input> inputs(dp);
    if (replica_tickets_.empty()) {
        for (size_t i = 0; i < dp; ++i) {
            replica_tickets_.push_back(std::make_shared<ExecutionTicket>(tp));
        }
    }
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
        const auto bucket = workers_.front()->decode_bucket(largest);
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
        input.v2_ticket = replica_tickets_[i];
        input.v2_ticket->source_table = input.block_tables.value_or(runtime::Tensor{});
    }
    for (size_t rank = 0; rank < workers_.size(); ++rank) {
        workers_[rank]->run(inputs[rank / tp]);
    }
    for (auto &worker : workers_) {
        worker->wait();
    }
    std::vector<int64_t> result(batch.requests.size());
    for (size_t i = 0; i < dp; ++i) {
        replica_tickets_[i]->wait();
        if (parts[i].batch.empty()) {
            continue;
        }
        const auto ids = workers_[i * tp]->get_output().output_ids;
        if (!ids || ids->dtype() != runtime::DataType::kInt64 || ids->numel() != parts[i].batch.requests.size()) {
            throw std::logic_error("invalid V2 replica completion");
        }
        const auto *tokens = reinterpret_cast<const int64_t *>(ids->data());
        for (size_t row = 0; row < parts[i].original_rows.size(); ++row) {
            result[parts[i].original_rows[row]] = tokens[row];
        }
    }
    if (!prefill && !parts.front().batch.empty() && replica_tickets_.front()->ranks.front().full_graph) {
        std::lock_guard lock(scheduler_.scheduler_mutex_);
        ++scheduler_.timing_metrics_.graph_decode_steps;
    }
    return result;
}

} // namespace infinilm::v2
