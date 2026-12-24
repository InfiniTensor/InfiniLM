#include "paged_compiler.hpp"
#include "../../global_state/global_state.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace infinilm::engine {
namespace {

bool has_mamba_cache(const infinilm::global_state::ForwardContext &forward_context) {
    auto has_state = [](const std::vector<infinicore::Tensor> &state_vec) {
        for (const auto &state : state_vec) {
            if (state) {
                return true;
            }
        }
        return false;
    };

    return has_state(forward_context.conv_state_vec) || has_state(forward_context.ssm_state_vec);
}

inline size_t align_up_64(size_t v) {
    return (v + 63u) & ~static_cast<size_t>(63u);
}

bool is_identity_decode_offsets(const infinicore::Tensor &t, size_t b) {
    if (!t || t->device().getType() != infinicore::Device::Type::CPU
        || t->dtype() != infinicore::DataType::I32 || t->numel() != b + 1) {
        return false;
    }
    const auto *p = reinterpret_cast<const int32_t *>(t->data());
    for (size_t i = 0; i <= b; ++i) {
        if (p[i] != static_cast<int32_t>(i)) {
            return false;
        }
    }
    return true;
}

} // namespace

PagedCompiler::PagedCompiler(const std::shared_ptr<InfinilmModel> &model, RankBarrier *barrier)
    : GraphCompiler(model, barrier) {
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config == nullptr || paged_config->max_batch_size() == 0) {
        return;
    }
    const size_t max_batch_size = paged_config->max_batch_size();
    auto append_batch_size = [&](size_t batch_size) {
        if (batch_size <= max_batch_size) {
            decode_batch_sizes_.push_back(batch_size);
        }
    };

    for (size_t b = 1; b < 64; ++b) {
        append_batch_size(b);
    }
    for (size_t b = 64; b < 128; b += 16) {
        append_batch_size(b);
    }
    for (size_t b = 128; b < 256; b += 32) {
        append_batch_size(b);
    }
    for (size_t b = 256; b <= 512; b += 64) {
        append_batch_size(b);
    }
    if (decode_batch_sizes_.empty() || decode_batch_sizes_.back() != max_batch_size) {
        decode_batch_sizes_.push_back(max_batch_size);
    }
}

void PagedCompiler::compile() {
    if (model_->get_cache_config() != nullptr && dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())) {
        size_t nblocks = dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())->num_blocks();
        auto &forward_context = infinilm::global_state::get_forward_context();
        const bool has_mamba_state = has_mamba_cache(forward_context);

        const auto &model_config = model_->get_model_config();
        const size_t position_id_axes = model_config == nullptr
                                          ? 1
                                          : model_config->get_or<size_t>("position_id_axes", 1);
        if (position_id_axes == 0) {
            throw std::runtime_error("PagedCompiler: position_id_axes must be positive");
        }

        size_t max_batch_size = *std::max_element(decode_batch_sizes_.begin(), decode_batch_sizes_.end());
        compiled_map_decode_.clear();
        block_tables_holder_ = infinicore::Tensor::empty(
            {nblocks * max_batch_size}, infinicore::DataType::I32, infinicore::context::getDevice());
        set_zeros(block_tables_holder_);

        auto make_decode_input = [&](size_t b, CoalescedMetaLayout &meta) {
            const auto dev = infinicore::context::getDevice();
            const size_t block_per_req = nblocks;

            meta = CoalescedMetaLayout{};
            meta.has_mamba = has_mamba_state;
            size_t cursor = 0;

            meta.off_input_ids = cursor;
            meta.bytes_input_ids = b * sizeof(int64_t);
            cursor = align_up_64(cursor + meta.bytes_input_ids);

            meta.off_position_ids = cursor;
            meta.bytes_position_ids = position_id_axes * b * sizeof(int64_t);
            cursor = align_up_64(cursor + meta.bytes_position_ids);

            meta.off_total_seq_lens = cursor;
            meta.bytes_total_seq_lens = b * sizeof(int32_t);
            cursor = align_up_64(cursor + meta.bytes_total_seq_lens);

            meta.off_slot_mapping = cursor;
            meta.bytes_slot_mapping = b * sizeof(int64_t);
            cursor = align_up_64(cursor + meta.bytes_slot_mapping);

            meta.off_block_tables = cursor;
            meta.bytes_block_tables = b * block_per_req * sizeof(int32_t);
            cursor = align_up_64(cursor + meta.bytes_block_tables);

            if (has_mamba_state) {
                meta.off_mamba_init = cursor;
                meta.bytes_mamba_init = b * sizeof(int32_t);
                cursor = align_up_64(cursor + meta.bytes_mamba_init);

                meta.off_mamba_final = cursor;
                meta.bytes_mamba_final = b * sizeof(int32_t);
                cursor = align_up_64(cursor + meta.bytes_mamba_final);
            }
            meta.total_bytes = cursor;

            // Pack all per-step dynamic decode metadata into one contiguous device blob
            // paired with one pinned host staging buffer so replay updates require only
            // a single cudaMemcpyAsync (eliminating 6 H2D + 1 memset + 1 rearrange launch).
            meta.dev_blob = infinicore::Tensor::empty({meta.total_bytes}, infinicore::DataType::U8, dev);
            meta.host_staging = infinicore::context::allocatePinnedHostMemory(meta.total_bytes);
            auto *h_base = reinterpret_cast<uint8_t *>(meta.host_staging->data());
            auto *d_base = reinterpret_cast<uint8_t *>(meta.dev_blob->data());
            std::memset(h_base, 0, meta.total_bytes);

            auto *h_tot = reinterpret_cast<int32_t *>(h_base + meta.off_total_seq_lens);
            for (size_t i = 0; i < b; ++i) {
                h_tot[i] = 1;
            }
            if (has_mamba_state) {
                auto *h_init = reinterpret_cast<int32_t *>(h_base + meta.off_mamba_init);
                auto *h_final = reinterpret_cast<int32_t *>(h_base + meta.off_mamba_final);
                for (size_t i = 0; i < b; ++i) {
                    h_init[i] = 0;
                    h_final[i] = 1;
                }
            }
            infinicore::context::memcpyH2D(d_base, h_base, meta.total_bytes, false);

            InfinilmModel::Input input;
            input.input_ids = infinicore::Tensor::from_blob(
                d_base + meta.off_input_ids, {1, b}, infinicore::DataType::I64, dev);
            input.position_ids = infinicore::Tensor::from_blob(
                d_base + meta.off_position_ids,
                position_id_axes > 1
                    ? std::vector<size_t>{position_id_axes, b}
                    : std::vector<size_t>{b},
                infinicore::DataType::I64, dev);
            input.total_sequence_lengths = infinicore::Tensor::from_blob(
                d_base + meta.off_total_seq_lens, {b}, infinicore::DataType::I32, dev);
            input.slot_mapping = infinicore::Tensor::from_blob(
                d_base + meta.off_slot_mapping, {b}, infinicore::DataType::I64, dev);
            input.block_tables = infinicore::Tensor::from_blob(
                d_base + meta.off_block_tables, {b, block_per_req}, infinicore::DataType::I32, dev);

            input.input_offsets = infinicore::Tensor::empty({b + 1}, infinicore::DataType::I32, dev);
            std::vector<int32_t> input_offsets_vec(b + 1, 0);
            for (size_t i = 0; i <= b; i++) {
                input_offsets_vec[i] = static_cast<int32_t>(i);
            }
            infinicore::context::memcpyH2D(
                input.input_offsets.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.cu_seqlens = infinicore::Tensor::empty({b + 1}, infinicore::DataType::I32, dev);
            infinicore::context::memcpyH2D(
                input.cu_seqlens.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);

            if (has_mamba_state) {
                input.mamba_init_state_indices = infinicore::Tensor::from_blob(
                    d_base + meta.off_mamba_init, {b}, infinicore::DataType::I32, dev);
                input.mamba_final_state_indices = infinicore::Tensor::from_blob(
                    d_base + meta.off_mamba_final, {b}, infinicore::DataType::I32, dev);
            }

            // Attention reads attn_metadata from thread-local forward context.
            forward_context.attn_metadata = {
                input.past_sequence_lengths,
                input.total_sequence_lengths,
                input.input_offsets,
                input.cu_seqlens,
                input.block_tables,
                input.slot_mapping,
            };
            // Hybrid linear-attention layers read cache indices from the same
            // thread-local context. These tensors remain alive in CompiledResult
            // and are updated in place before every graph replay.
            forward_context.mamba_metadata = {
                input.input_offsets,
                input.mamba_init_state_indices,
                input.mamba_final_state_indices,
            };
            return input;
        };

        {
            const size_t warmup_batch_size = std::min(max_batch_size, static_cast<size_t>(64));
            CoalescedMetaLayout warmup_meta;
            auto input = make_decode_input(warmup_batch_size, warmup_meta);
            model_->forward(input);
            infinicore::context::syncStream();
            // Warmup runs the eager Marlin path and may leave per-layer lock
            // workspaces dirty. Reset before CUDA graph capture so capture
            // starts from the same all-zero lock state as normal execution.
            model_->reset_runtime_state();
            infinicore::context::syncStream();
        }

        for (size_t b : decode_batch_sizes_) {
            CoalescedMetaLayout meta;
            auto input = make_decode_input(b, meta);

            barrier_->wait();
            (void)model_->forward(input);
            infinicore::context::syncStream();
            // Capture must not start with stale Marlin locks from previous
            // warmup/capture attempts. This reset is intentionally outside
            // graph capture; the current implementation still pays a memset
            // before every graph replay in get_compiled().
            model_->reset_runtime_state();
            infinicore::context::syncStream();
            infinicore::context::startGraphRecording();
            auto output = model_->forward(input);
            auto graph = infinicore::context::stopGraphRecording();
            barrier_->wait();

            auto shared_output = std::shared_ptr<InfinilmModel::Output>(
                new InfinilmModel::Output{infinicore::graph::GraphTensor(output.logits)});

            compiled_map_decode_[b] = CompiledResult{
                std::move(input),
                std::make_tuple(graph, shared_output),
                std::move(meta)};
        }
    }
}

PagedCompiler::Compiled PagedCompiler::get_compiled(const InfinilmModel::Input &input) {
    if (model_->get_cache_config() != nullptr && dynamic_cast<const cache::PagedKVCacheConfig *>(model_->get_cache_config())) {
        size_t batch_size = input.block_tables.value()->size(0);
        size_t block_per_req = input.block_tables.value()->size(1);

        // only support decode only batch
        if (batch_size != input.input_ids.value()->size(1)) {
            return {nullptr, nullptr};
        } else {
            auto result = compiled_map_decode_.find(batch_size);
            if (result == compiled_map_decode_.end()) {
                return {nullptr, nullptr};
            }
            auto &graph_input = result->second.input;
            auto &meta = result->second.meta;

            const size_t compiled_block_per_req = graph_input.block_tables.value()->size(1);
            if (block_per_req > compiled_block_per_req) {
                // Runtime width exceeds compiled graph slot; fall back to eager path.
                return {nullptr, nullptr};
            }

            const bool graph_has_mamba_indices = graph_input.mamba_init_state_indices.has_value()
                                                 && graph_input.mamba_final_state_indices.has_value();
            const bool input_has_mamba_indices = input.mamba_init_state_indices.has_value()
                                                 && input.mamba_final_state_indices.has_value();
            if (graph_has_mamba_indices != input_has_mamba_indices) {
                return {nullptr, nullptr};
            }

            const bool all_cpu_contig =
                input.input_ids.value()->device().getType() == infinicore::Device::Type::CPU
                && input.position_ids.value()->device().getType() == infinicore::Device::Type::CPU
                && input.total_sequence_lengths.value()->device().getType() == infinicore::Device::Type::CPU
                && input.slot_mapping.value()->device().getType() == infinicore::Device::Type::CPU
                && input.block_tables.value()->device().getType() == infinicore::Device::Type::CPU
                && input.input_ids.value()->is_contiguous()
                && input.position_ids.value()->is_contiguous()
                && input.total_sequence_lengths.value()->is_contiguous()
                && input.slot_mapping.value()->is_contiguous()
                && input.block_tables.value()->is_contiguous()
                && input.input_ids.value()->nbytes() == meta.bytes_input_ids
                && input.position_ids.value()->nbytes() == meta.bytes_position_ids
                && input.total_sequence_lengths.value()->nbytes() == meta.bytes_total_seq_lens
                && input.slot_mapping.value()->nbytes() == meta.bytes_slot_mapping
                && input.block_tables.value()->dtype() == infinicore::DataType::I32
                && (!graph_has_mamba_indices
                    || (input.mamba_init_state_indices.value()->device().getType() == infinicore::Device::Type::CPU
                        && input.mamba_final_state_indices.value()->device().getType() == infinicore::Device::Type::CPU
                        && input.mamba_init_state_indices.value()->is_contiguous()
                        && input.mamba_final_state_indices.value()->is_contiguous()
                        && input.mamba_init_state_indices.value()->nbytes() == meta.bytes_mamba_init
                        && input.mamba_final_state_indices.value()->nbytes() == meta.bytes_mamba_final));

            if (all_cpu_contig && meta.dev_blob && meta.host_staging) {
                auto *h_base = reinterpret_cast<uint8_t *>(meta.host_staging->data());
                std::memcpy(h_base + meta.off_input_ids, input.input_ids.value()->data(), meta.bytes_input_ids);
                std::memcpy(h_base + meta.off_position_ids, input.position_ids.value()->data(), meta.bytes_position_ids);
                std::memcpy(h_base + meta.off_total_seq_lens, input.total_sequence_lengths.value()->data(), meta.bytes_total_seq_lens);
                std::memcpy(h_base + meta.off_slot_mapping, input.slot_mapping.value()->data(), meta.bytes_slot_mapping);

                auto *dst_bt = reinterpret_cast<int32_t *>(h_base + meta.off_block_tables);
                const auto *src_bt = reinterpret_cast<const int32_t *>(input.block_tables.value()->data());
                if (block_per_req == compiled_block_per_req) {
                    std::memcpy(dst_bt, src_bt, meta.bytes_block_tables);
                } else {
                    for (size_t r = 0; r < batch_size; ++r) {
                        int32_t *row_dst = dst_bt + r * compiled_block_per_req;
                        std::memcpy(row_dst, src_bt + r * block_per_req, block_per_req * sizeof(int32_t));
                        std::fill(row_dst + block_per_req, row_dst + compiled_block_per_req, -1);
                    }
                }

                if (graph_has_mamba_indices) {
                    std::memcpy(h_base + meta.off_mamba_init, input.mamba_init_state_indices.value()->data(), meta.bytes_mamba_init);
                    std::memcpy(h_base + meta.off_mamba_final, input.mamba_final_state_indices.value()->data(), meta.bytes_mamba_final);
                }

                // Single coalesced async H2D transfer for all dynamic decode metadata.
                infinicore::context::setDevice(meta.dev_blob->device());
                infinicore::context::memcpyH2D(meta.dev_blob->data(), h_base, meta.total_bytes, true);

                // input_offsets and cu_seqlens are invariant [0, 1, ..., b] for decode batches;
                // only copy if caller supplied non-identity values.
                if (!is_identity_decode_offsets(input.input_offsets.value(), batch_size)) {
                    graph_input.input_offsets.value()->copy_from(input.input_offsets.value());
                }
                if (!is_identity_decode_offsets(input.cu_seqlens.value(), batch_size)) {
                    graph_input.cu_seqlens.value()->copy_from(input.cu_seqlens.value());
                }
            } else {
                graph_input.input_ids.value()->copy_from(input.input_ids.value());
                graph_input.position_ids.value()->copy_from(input.position_ids.value());
                graph_input.total_sequence_lengths.value()->copy_from(input.total_sequence_lengths.value());
                graph_input.input_offsets.value()->copy_from(input.input_offsets.value());
                graph_input.cu_seqlens.value()->copy_from(input.cu_seqlens.value());

                auto &graph_block_tables = graph_input.block_tables.value();
                set_minus_one_device_async(graph_block_tables);
                graph_block_tables->narrow({{1, 0, block_per_req}})->copy_from(input.block_tables.value());
                graph_input.slot_mapping.value()->copy_from(input.slot_mapping.value());

                if (graph_has_mamba_indices) {
                    graph_input.mamba_init_state_indices.value()->copy_from(
                        input.mamba_init_state_indices.value());
                    graph_input.mamba_final_state_indices.value()->copy_from(
                        input.mamba_final_state_indices.value());
                }
            }

            // CUDA graph replay reuses the same per-layer Marlin workspaces.
            // The graph itself does not contain a workspace reset, so enqueue
            // one on the same stream before launch. This is correct but costs
            // decode latency; the intended follow-up is a reusable global
            // zero workspace/lock buffer shared by all Marlin layers.
            model_->reset_runtime_state();

            auto graph = std::get<0>(result->second.compiled);
            if (graph != nullptr) {
                const auto &runtime_seq_lens = input.total_sequence_lengths.value();
                if (runtime_seq_lens->device().getType()
                        != infinicore::Device::Type::CPU
                    || runtime_seq_lens->dtype() != infinicore::DataType::I32
                    || runtime_seq_lens->shape().size() != 1
                    || runtime_seq_lens->shape()[0] != batch_size) {
                    throw std::runtime_error(
                        "PagedCompiler expected CPU int32 "
                        "total_sequence_lengths for graph replay");
                }
                graph->bind_host_int_array(
                    graph_input.total_sequence_lengths.value(),
                    reinterpret_cast<const int32_t *>(
                        runtime_seq_lens->data()),
                    batch_size);
            }
            auto shared_output = std::shared_ptr<InfinilmModel::Output>(new InfinilmModel::Output{std::get<1>(result->second.compiled)->logits->resume_from_blob_()});

            return std::make_tuple(graph, shared_output);
        }
    } else {
        return {nullptr, nullptr};
    }
}

} // namespace infinilm::engine
