#include "execution_ticket.hpp"
#include "rank_executor.hpp"
#include "runtime/runtime.hpp"

#include <algorithm>
#include <stdexcept>

namespace infinilm::v2::engine {
namespace {
size_t max_length_from_offsets(
    const std::optional<infinilm::runtime::Tensor> &offsets,
    const char *name) {
    if (!offsets.has_value()) {
        return 0;
    }

    auto cpu_offsets = offsets.value();
    if (cpu_offsets->device().type() != infinilm::runtime::Device::Type::kCpu) {
        cpu_offsets = cpu_offsets->to(
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    }

    if (cpu_offsets->dtype() != infinilm::runtime::DataType::kInt32
        || cpu_offsets->shape().size() != 1
        || cpu_offsets->shape()[0] < 2) {
        throw std::invalid_argument(
            std::string(name) + " must be a one-dimensional int32 tensor with at least two entries");
    }

    const auto *values = reinterpret_cast<const int32_t *>(cpu_offsets->data());
    size_t max_length = 0;
    for (size_t i = 1; i < cpu_offsets->shape()[0]; ++i) {
        if (values[i] < values[i - 1]) {
            throw std::invalid_argument(std::string(name) + " must be nondecreasing");
        }
        max_length = std::max(
            max_length,
            static_cast<size_t>(values[i] - values[i - 1]));
    }
    return max_length;
}

std::optional<size_t> first_sequence_length(
    const std::optional<infinilm::runtime::Tensor> &lengths,
    const char *name) {
    if (!lengths.has_value()) {
        return std::nullopt;
    }

    auto cpu_lengths = lengths.value();
    if (cpu_lengths->device().type() != infinilm::runtime::Device::Type::kCpu) {
        cpu_lengths = cpu_lengths->to(
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    }

    if (cpu_lengths->dtype() != infinilm::runtime::DataType::kInt32
        || cpu_lengths->shape().size() != 1
        || cpu_lengths->shape()[0] == 0) {
        throw std::invalid_argument(
            std::string(name) + " must be a non-empty one-dimensional int32 tensor");
    }

    const auto value = reinterpret_cast<const int32_t *>(cpu_lengths->data())[0];
    if (value < 0) {
        throw std::invalid_argument(std::string(name) + " must contain nonnegative lengths");
    }
    return static_cast<size_t>(value);
}

} // namespace

infinilm::InfinilmModel::Input
RankExecutor::Input::to_model_input(
    infinilm::runtime::Device device,
    ForwardContext &forward_context,
    bool snapshot_static_sequence_lengths,
    bool preserve_target_hidden_device,
    size_t logical_kv_upper_bound,
    std::shared_ptr<const nsa::Proof> nsa_owner, const runtime::Tensor &previous_ids, size_t tp_rank) const {

    forward_context.nsa_owner = std::move(nsa_owner);
    auto &runtime = forward_context.require_runtime();
    if (device.type() != infinilm::runtime::Device::Type::kCpu && runtime.device() != device) {
        throw std::invalid_argument("input transfer Runtime and target device differ");
    }
    v2::RankTicket::Fields fields{&input_ids, &position_ids, &past_sequence_lengths, &total_sequence_lengths, &input_offsets, &cu_seqlens, &block_tables, &slot_mapping, &mamba_init_state_indices, &mamba_final_state_indices};
    v2::RankTicket::Views staged;
    if (v2_ticket) {
        staged = v2_ticket->ranks.at(tp_rank).stage(runtime, fields, previous_ids, v2_ticket->source_rows, v2_ticket->source_table);
    }
    auto to_device = [&](const std::optional<infinilm::runtime::Tensor> &t)
        -> std::optional<infinilm::runtime::Tensor> {
        if (v2_ticket && t.has_value()) {
            for (size_t i = 0; i < fields.size(); ++i) {
                if (&t == fields[i]) {
                    return staged[i];
                }
            }
        }
        if (!t.has_value() || t.value()->device() == device) {
            return t;
        }
        if (t.value()->device().type() == infinilm::runtime::Device::Type::kCpu
            && device.type() != infinilm::runtime::Device::Type::kCpu) {
            auto result = infinilm::runtime::Tensor::empty(runtime, t.value()->shape(), t.value()->dtype());
            result->copy_from(runtime, t.value());
            return result;
        }
        auto source = t.value()->allocation_owner();
        if (!source || source->device() != t.value()->device()) {
            source = infinilm::runtime::context::resolveRuntime(t.value()->device());
        }
        return device.type() == infinilm::runtime::Device::Type::kCpu
                 ? t.value()->to(*source, device)
                 : t.value()->to(*source, runtime);
    };
    auto to_device_vec = [&](const std::optional<std::vector<infinilm::runtime::Tensor>> &vec)
        -> std::optional<std::vector<infinilm::runtime::Tensor>> {
        if (!vec.has_value()) {
            return vec;
        }
        std::vector<infinilm::runtime::Tensor> result;
        result.reserve(vec->size());
        for (const auto &t : vec.value()) {
            result.push_back(to_device(t).value());
        }
        return result;
    };

    const bool is_prefill = input_ids.has_value()
                         && total_sequence_lengths.has_value()
                         && input_ids.value()->numel()
                                != total_sequence_lengths.value()->numel();
    const size_t max_query_length = is_prefill ? max_length_from_offsets(input_offsets, "input_offsets") : 0;
    const size_t max_sequence_length = is_prefill ? max_length_from_offsets(cu_seqlens, "cu_seqlens") : 0;

    std::optional<size_t> first_past_sequence_length;
    std::optional<size_t> first_total_sequence_length;
    if (snapshot_static_sequence_lengths) {
        first_past_sequence_length = first_sequence_length(
            past_sequence_lengths, "past_sequence_lengths");
        first_total_sequence_length = first_sequence_length(
            total_sequence_lengths, "total_sequence_lengths");
    }

    infinilm::InfinilmModel::Input input = {
        to_device(input_ids), // @todo: on device in the future
        to_device(position_ids),
        to_device(past_sequence_lengths), // @todo: on device in the future
        to_device(total_sequence_lengths),
        to_device(input_offsets),
        to_device(cu_seqlens),
        to_device(block_tables),
        to_device(slot_mapping),
        to_device(mamba_init_state_indices),
        to_device(mamba_final_state_indices),
        to_device_vec(pixel_values),
        to_device_vec(image_bound),
        to_device_vec(tgt_sizes),
        to_device_vec(image_grid_thw),
        image_req_ids,
        visual_token_ranges,
        preserve_target_hidden_device
            ? target_hidden_states
            : to_device(target_hidden_states),
        sample_all_positions};
    input.logical_kv_upper_bound = logical_kv_upper_bound;

    auto &attn_metadata = forward_context.attn_metadata;
    attn_metadata = {
        input.past_sequence_lengths,
        input.total_sequence_lengths,
        input.input_offsets,
        input.cu_seqlens,
        input.block_tables,
        input.slot_mapping,
        max_query_length,
        max_sequence_length};
    attn_metadata.first_past_sequence_length = first_past_sequence_length;
    attn_metadata.first_total_sequence_length = first_total_sequence_length;
    attn_metadata.logical_kv_upper_bound = logical_kv_upper_bound;

    forward_context.mamba_metadata = {
        input.input_offsets,
        input.mamba_init_state_indices,
        input.mamba_final_state_indices};

    forward_context.mm_metadata = {
        image_req_ids,
        visual_token_ranges};

    return input;
}

} // namespace infinilm::v2::engine
