#include "rank_inputs.hpp"
namespace infinilm::v2::engine {
namespace {
template <typename T>
runtime::Tensor tensor_from_vector(
    const std::shared_ptr<void> &owner,
    std::vector<T> &values,
    runtime::Shape shape,
    runtime::DataType dtype) {
    return runtime::Tensor::from_blob(
        values.data(), shape, dtype, runtime::Device{runtime::Device::Type::kCpu}, owner);
}

} // namespace
RankExecutor::Input RankInputs::materialize(StepPlan plan) {
    RankExecutor::Input input;
    input.replica_tokens = std::move(plan.replica_tokens);
    input.global_has_prefill = plan.global_has_prefill;
    if (plan.input_ids.empty()) {
        return input;
    }
    const auto rows = plan.total_lengths.size();
    if (!plan.pages.empty()) {
        if (!plan.table_width || plan.pages.size() != rows * plan.table_width) {
            throw std::logic_error("invalid V2 table size");
        }
        auto pages = std::make_shared<std::vector<int32_t>>(std::move(plan.pages));
        input.block_tables = tensor_from_vector(pages, *pages, {rows, plan.table_width}, runtime::DataType::kInt32);
        if (plan.table_version) {
            cached_table_ = *input.block_tables;
            table_version_ = plan.table_version;
        }
    } else {
        if (!cached_table_ || !plan.table_version || plan.table_version != table_version_ || cached_table_->size(0) != rows || cached_table_->size(1) != plan.table_width) {
            throw std::logic_error("stale V2 page snapshot");
        }
        input.block_tables = cached_table_;
    }
    input.sampling_rows = std::move(plan.sampling_rows);
    auto storage = std::make_shared<StepPlan>(std::move(plan));
    const auto owner = std::static_pointer_cast<void>(storage);
    input.input_ids = tensor_from_vector(
        owner, storage->input_ids, {1, storage->input_ids.size()}, runtime::DataType::kInt64);
    input.position_ids = tensor_from_vector(
        owner, storage->position_ids, {storage->position_ids.size()}, runtime::DataType::kInt64);
    input.past_sequence_lengths = tensor_from_vector(
        owner, storage->past_lengths, {storage->past_lengths.size()}, runtime::DataType::kInt32);
    input.total_sequence_lengths = tensor_from_vector(
        owner, storage->total_lengths, {storage->total_lengths.size()}, runtime::DataType::kInt32);
    input.input_offsets = tensor_from_vector(
        owner, storage->input_offsets, {storage->input_offsets.size()}, runtime::DataType::kInt32);
    input.cu_seqlens = tensor_from_vector(
        owner, storage->cu_seqlens, {storage->cu_seqlens.size()}, runtime::DataType::kInt32);
    input.slot_mapping = tensor_from_vector(
        owner, storage->slot_mapping, {storage->slot_mapping.size()}, runtime::DataType::kInt64);
    input.temperature = 0.0f;
    input.top_p = 1.0f;
    input.top_k = 1;
    return input;
}

} // namespace infinilm::v2::engine
