#include "batch_input_builder.hpp"

#include <algorithm>
#include <stdexcept>

namespace infinilm::v2 {

engine::StepPlan BatchInputBuilder::build(const ScheduleBatch &batch, std::size_t block_size, PageSnapshot *snapshot) {
    engine::StepPlan plan;
    plan.input_offsets.push_back(0);
    plan.cu_seqlens.push_back(0);

    std::size_t table_width = 0;
    bool reuse = snapshot && snapshot->version && snapshot->rows.size() == batch.requests.size();
    for (size_t i = 0; i < batch.ends.size(); ++i) {
        const auto pages = (batch.ends[i] - 1) / block_size + 1;
        table_width = std::max(table_width, pages);
        const auto &r = *batch.requests[i];
        reuse = reuse && snapshot->rows[i] == PageSnapshot::Row{r.admission_id, r.kv_epoch, pages};
    }
    if (table_width == 0) {
        throw std::logic_error("native scheduler produced an empty block table");
    }

    plan.past_lengths.reserve(batch.requests.size());
    plan.total_lengths.reserve(batch.requests.size());
    plan.input_offsets.reserve(batch.requests.size() + 1);
    plan.cu_seqlens.reserve(batch.requests.size() + 1);
    plan.table_width = table_width;
    if (!reuse) {

        plan.pages.reserve(batch.requests.size() * table_width);
        if (snapshot) {
            snapshot->rows.clear();
        }
    }

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        const bool decode = row < batch.num_decode_requests;
        const std::size_t total_length = batch.ends[row];
        const std::size_t past_length = decode ? total_length - 1 : request->num_computed_tokens;
        if (!request->state_tables.empty()) {
            const auto &slots = request->state_tables.front();
            if (request->state_tables.size() != 1 || slots.size() != 1) {
                throw std::logic_error("unsupported recurrent state layout");
            }
            const auto slot = slots.front() + 1;
            plan.initial_states.push_back(past_length ? slot : 0);
            plan.final_states.push_back(slot);
        }

        if (decode) {
            const auto token = request->generated_token_ids.empty()
                                 ? request->prompt_token_ids.back()
                                 : request->generated_token_ids.back();
            plan.input_ids.push_back(token);
            plan.position_ids.push_back(static_cast<std::int64_t>(total_length - 1));
            const std::size_t position = total_length - 1;
            const std::size_t block_index = position / block_size;
            plan.slot_mapping.push_back(
                static_cast<std::int64_t>(request->block_table.at(block_index))
                    * static_cast<std::int64_t>(block_size)
                + static_cast<std::int64_t>(position % block_size));
        } else {
            for (std::size_t position = past_length; position < total_length; ++position) {
                const auto prompt_size = request->prompt_token_ids.size();
                plan.input_ids.push_back(position < prompt_size ? request->prompt_token_ids[position] : request->generated_token_ids[position - prompt_size]);
                plan.position_ids.push_back(static_cast<std::int64_t>(position));
                const std::size_t block_index = position / block_size;
                plan.slot_mapping.push_back(
                    static_cast<std::int64_t>(request->block_table.at(block_index))
                        * static_cast<std::int64_t>(block_size)
                    + static_cast<std::int64_t>(position % block_size));
            }
        }

        plan.past_lengths.push_back(static_cast<std::int32_t>(past_length));
        plan.total_lengths.push_back(static_cast<std::int32_t>(total_length));
        plan.input_offsets.push_back(static_cast<std::int32_t>(plan.input_ids.size()));
        plan.cu_seqlens.push_back(plan.cu_seqlens.back() + static_cast<std::int32_t>(total_length));
        if (!reuse) {
            const auto used_pages = (total_length - 1) / block_size + 1;
            plan.pages.insert(plan.pages.end(), request->block_table.begin(), request->block_table.begin() + used_pages);
            plan.pages.insert(plan.pages.end(), table_width - used_pages, -1);
            if (snapshot) {
                snapshot->rows.emplace_back(request->admission_id, request->kv_epoch, used_pages);
            }
        }
    }

    if (snapshot) {
        if (!reuse) {
            ++snapshot->version;
        }
        plan.table_version = snapshot->version;
    }
    plan.sampling_rows.reserve(batch.requests.size());
    for (const auto &request : batch.requests) {
        plan.sampling_rows.push_back(request->sampling_row(batch.ends.at(plan.sampling_rows.size())));
    }
    return plan;
}

} // namespace infinilm::v2
