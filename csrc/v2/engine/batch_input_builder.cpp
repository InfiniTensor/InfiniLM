#include "batch_input_builder.hpp"

#include "../../runtime/device.hpp"
#include "../../runtime/dtype.hpp"
#include "../../runtime/tensor.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace infinilm::v2 {
namespace {

struct BatchStorage {
    std::vector<std::int64_t> input_ids;
    std::vector<std::int64_t> position_ids;
    std::vector<std::int64_t> slot_mapping;
    std::vector<std::int32_t> past_lengths;
    std::vector<std::int32_t> total_lengths;
    std::vector<std::int32_t> input_offsets;
    std::vector<std::int32_t> cu_seqlens;
};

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

engine::InferEngine::Input BatchInputBuilder::build(const ScheduleBatch &batch, std::size_t block_size, PageSnapshot *snapshot) {
    auto storage = std::make_shared<BatchStorage>();
    storage->input_offsets.push_back(0);
    storage->cu_seqlens.push_back(0);

    std::size_t table_width = 0;
    bool reuse = snapshot && snapshot->table && snapshot->rows.size() == batch.requests.size();
    for (size_t i = 0; i < batch.ends.size(); ++i) {
        const auto pages = (batch.ends[i] - 1) / block_size + 1;
        table_width = std::max(table_width, pages);
        const auto &r = *batch.requests[i];
        reuse = reuse && snapshot->rows[i] == PageSnapshot::Row{r.admission_id, r.kv_epoch, pages};
    }
    if (table_width == 0) {
        throw std::logic_error("native scheduler produced an empty block table");
    }

    storage->past_lengths.reserve(batch.requests.size());
    storage->total_lengths.reserve(batch.requests.size());
    storage->input_offsets.reserve(batch.requests.size() + 1);
    storage->cu_seqlens.reserve(batch.requests.size() + 1);
    std::shared_ptr<std::vector<std::int32_t>> pages;
    if (!reuse) {
        pages = std::make_shared<std::vector<std::int32_t>>();
        pages->reserve(batch.requests.size() * table_width);
        if (snapshot) {
            snapshot->rows.clear();
        }
    }

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        const bool decode = row < batch.num_decode_requests;
        const std::size_t total_length = batch.ends[row];
        const std::size_t past_length = decode ? total_length - 1 : request->num_computed_tokens;

        if (decode) {
            const auto token = request->generated_token_ids.empty()
                                 ? request->prompt_token_ids.back()
                                 : request->generated_token_ids.back();
            storage->input_ids.push_back(token);
            storage->position_ids.push_back(static_cast<std::int64_t>(total_length - 1));
            const std::size_t position = total_length - 1;
            const std::size_t block_index = position / block_size;
            storage->slot_mapping.push_back(
                static_cast<std::int64_t>(request->block_table.at(block_index))
                    * static_cast<std::int64_t>(block_size)
                + static_cast<std::int64_t>(position % block_size));
        } else {
            for (std::size_t position = past_length; position < total_length; ++position) {
                const auto prompt_size = request->prompt_token_ids.size();
                storage->input_ids.push_back(position < prompt_size ? request->prompt_token_ids[position] : request->generated_token_ids[position - prompt_size]);
                storage->position_ids.push_back(static_cast<std::int64_t>(position));
                const std::size_t block_index = position / block_size;
                storage->slot_mapping.push_back(
                    static_cast<std::int64_t>(request->block_table.at(block_index))
                        * static_cast<std::int64_t>(block_size)
                    + static_cast<std::int64_t>(position % block_size));
            }
        }

        storage->past_lengths.push_back(static_cast<std::int32_t>(past_length));
        storage->total_lengths.push_back(static_cast<std::int32_t>(total_length));
        storage->input_offsets.push_back(static_cast<std::int32_t>(storage->input_ids.size()));
        storage->cu_seqlens.push_back(storage->cu_seqlens.back() + static_cast<std::int32_t>(total_length));
        if (!reuse) {
            const auto used_pages = (total_length - 1) / block_size + 1;
            pages->insert(pages->end(), request->block_table.begin(), request->block_table.begin() + used_pages);
            pages->insert(pages->end(), table_width - used_pages, -1);
            if (snapshot) {
                snapshot->rows.emplace_back(request->admission_id, request->kv_epoch, used_pages);
            }
        }
    }

    const auto owner = std::static_pointer_cast<void>(storage);
    engine::InferEngine::Input input;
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
    input.block_tables = reuse ? snapshot->table : tensor_from_vector(
        pages, *pages, {batch.requests.size(), table_width}, runtime::DataType::kInt32);
    if (snapshot && !reuse) {
        snapshot->table = *input.block_tables;
    }
    input.slot_mapping = tensor_from_vector(
        owner, storage->slot_mapping, {storage->slot_mapping.size()}, runtime::DataType::kInt64);
    input.temperature = 0.0f;
    input.top_p = 1.0f;
    input.top_k = 1;
    input.sampling_rows.emplace();
    input.sampling_rows->reserve(batch.requests.size());
    for (const auto &request : batch.requests) {
        input.sampling_rows->emplace_back(request->temperature, request->top_p, request->top_k);
    }
    return input;
}

} // namespace infinilm::v2
