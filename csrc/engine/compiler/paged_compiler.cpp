#include "paged_compiler.hpp"
#include "../../execution/submit.hpp"
#include "../../utils.hpp"
#include "paged_decode_bucket.hpp"
#include "paged_prepare_inputs.hpp"
#include "prepare_state_guard.hpp"
#include "runtime/utils.hpp"
#include <base/argmax.h>
#include <cstring>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infinilm::engine {
namespace {

constexpr size_t kShortDecodeBlockTableWidth = 8;
constexpr size_t kShortDecodeBlockSize = 256;
constexpr size_t kShortDecodeMaxSequenceLength = kShortDecodeBlockTableWidth * kShortDecodeBlockSize;
constexpr size_t kBoundedDecodePageSize = 256;
bool has_mamba_cache(const infinilm::global_state::ForwardContext &forward_context) {
    auto has_state = [](const std::vector<infinilm::runtime::Tensor> &state_vec) {
        for (const auto &state : state_vec) {
            if (state) {
                return true;
            }
        }
        return false;
    };

    return has_state(forward_context.conv_state_vec) || has_state(forward_context.ssm_state_vec);
}

bool is_cpu_contiguous_tensor(
    const std::optional<infinilm::runtime::Tensor> &tensor,
    infinilm::runtime::DataType dtype,
    const std::vector<size_t> &shape) {
    return tensor.has_value()
        && tensor.value()
        && tensor.value()->device().type() == infinilm::runtime::Device::Type::kCpu
        && tensor.value()->dtype() == dtype
        && tensor.value()->shape() == shape
        && tensor.value()->is_contiguous();
}

bool tensors_compatible(const infinilm::runtime::Tensor &target,
                        const infinilm::runtime::Tensor &source) {
    return target
        && source
        && target->shape() == source->shape()
        && target->dtype() == source->dtype();
}

bool required_tensors_compatible(
    const std::optional<infinilm::runtime::Tensor> &target,
    const std::optional<infinilm::runtime::Tensor> &source) {
    return target.has_value()
        && source.has_value()
        && tensors_compatible(target.value(), source.value());
}

bool optional_tensors_compatible(
    const std::optional<infinilm::runtime::Tensor> &target,
    const std::optional<infinilm::runtime::Tensor> &source) {
    if (target.has_value() != source.has_value()) {
        return false;
    }
    return !target.has_value()
        || tensors_compatible(target.value(), source.value());
}

} // namespace

bool uses_short_decode_graph(
    const cache::PagedKVCacheConfig &paged_config,
    const config::ModelConfig *, infinilm::runtime::Device::Type,
    const PagedGraphConfig &graph_config) {
    graph_config.validate();
    return paged_config.block_size() == kShortDecodeBlockSize
        && paged_config.num_blocks() >= kShortDecodeBlockTableWidth;
}

FinitePagedDecodeProfile make_finite_paged_decode_profile(
    const cache::PagedKVCacheConfig &paged_config,
    const config::ModelConfig *model_config, bool ordinary_kv_prepare,
    infinilm::runtime::Device::Type device_type, const PagedGraphConfig &graph_config) {
    graph_config.validate();
    if (model_config == nullptr) {
        return {};
    }
    return {
        ordinary_kv_prepare && graph_config.pp_size == 1,
        graph_config.attention_backend == backends::AttentionBackend::FLASH_ATTN || graph_config.attention_backend == backends::AttentionBackend::PAGED_ATTN,
        model_config->get_kv_quant_scheme() == quantization::KVQuantAlgo::NONE,
        uses_short_decode_graph(paged_config, model_config, device_type, graph_config),
        paged_config.block_size(), paged_config.num_blocks()};
}

PagedCompiler::PagedCompiler(const std::shared_ptr<InfinilmModel> &model,
                             RankBarrier *barrier,
                             infinilm::runtime::Runtime &runtime,
                             infinilm::global_state::ForwardContext &forward_context,
                             PagedGraphConfig graph_config)
    : GraphCompiler(model, barrier, runtime, forward_context), graph_config_(graph_config) {
    graph_config_.validate();
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config == nullptr || paged_config->max_batch_size() == 0) {
        return;
    }
    // A decode request needs at least one distinct physical block. Larger
    // batches cannot run on this cache, including during preparation.
    const size_t max_batch_size = std::min(
        paged_config->max_batch_size(), paged_config->num_blocks());
    if (max_batch_size == 0) {
        return;
    }
    auto append_batch_size = [&](size_t batch_size) {
        if (batch_size <= max_batch_size) {
            decode_batch_sizes_.push_back(batch_size);
        }
    };

    if (const char *configured = std::getenv("INFINILM_GRAPH_BATCH_SIZES")) {
        std::stringstream stream(configured);
        std::string item;
        while (std::getline(stream, item, ',')) {
            size_t consumed = 0;
            const size_t batch = std::stoul(item, &consumed);
            if (consumed != item.size() || batch == 0 || batch > max_batch_size) {
                throw std::runtime_error("Invalid INFINILM_GRAPH_BATCH_SIZES");
            }
            append_batch_size(batch);
        }
        if (decode_batch_sizes_.empty()) {
            throw std::runtime_error("Empty INFINILM_GRAPH_BATCH_SIZES");
        }
        std::sort(decode_batch_sizes_.begin(), decode_batch_sizes_.end());
        decode_batch_sizes_.erase(std::unique(decode_batch_sizes_.begin(), decode_batch_sizes_.end()),
                                  decode_batch_sizes_.end());
        return;
    }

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
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config != nullptr) {
        // Release reusable staging blocks left by dense weight post-processing
        // before graph capture; per-weight trims serialize too many device
        // frees across TP ranks.
        runtime_.trimMemory();
        compiled_short_decode_b1_.reset();
        compiled_map_decode_.clear();
        block_tables_holder_.reset();
        short_block_tables_holder_.reset();

        const size_t nblocks = paged_config->num_blocks();
        const auto &model_config = model_->get_model_config();
        size_t graph_blocks_per_request = nblocks;
        if (runtime_.device().type() == infinilm::runtime::Device::Type::kNvidia
            && graph_config_.attention_backend == backends::AttentionBackend::FLASH_ATTN
            && model_config) {
            const size_t max_position = model_config->get_or<size_t>("max_position_embeddings", 0);
            if (max_position > 0) {
                // FlashAttention uses the captured width to partition split-KV work.
                // Bound one request by the model context instead of the shared KV pool.
                graph_blocks_per_request = std::min(
                    nblocks, 1 + (max_position - 1) / paged_config->block_size());
            }
        }
        if (const char *configured = std::getenv("INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST")) {
            size_t consumed = 0;
            const size_t value = std::stoul(configured, &consumed);
            if (consumed != std::string(configured).size() || value == 0 || value > nblocks) {
                throw std::runtime_error("Invalid INFINILM_GRAPH_MAX_BLOCKS_PER_REQUEST");
            }
            graph_blocks_per_request = value;
        }
        auto &forward_context = forward_context_;
        const bool has_mamba_state = has_mamba_cache(forward_context);

        if (decode_batch_sizes_.empty()) {
            return;
        }
        if (!model_->supports_kv_only_prepare()) {
            skip_unavailable_prepare("paged graph prepare cannot restore this model's state");
            return;
        }
        // Rank-local violations must fail/abort the worker group, not return
        // while peers enter capture barriers. The opt-in above is model-wide.
        if (has_mamba_state) {
            throw std::invalid_argument("KV-only prepare model owns recurrent state");
        }
        const size_t position_id_axes = model_config == nullptr
                                          ? 1
                                          : model_config->get_or<size_t>("position_id_axes", 1);
        if (position_id_axes == 0) {
            throw std::runtime_error("PagedCompiler: position_id_axes must be positive");
        }

        const size_t max_batch_size = *std::max_element(decode_batch_sizes_.begin(), decode_batch_sizes_.end());
        if (nblocks > static_cast<size_t>(std::numeric_limits<int32_t>::max())
            || nblocks > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) / max_batch_size) {
            throw std::invalid_argument("paged prepare block table size overflows");
        }
        auto write_views = paged_prepare_views(
            runtime_, forward_context, nblocks, paged_config->block_size(), max_batch_size, 1);
        PrepareStateGuard prepare_state{runtime_, forward_context, std::move(write_views)};
        decltype(compiled_map_decode_) candidate_decode;
        decltype(compiled_short_decode_b1_) candidate_short_decode;
        infinilm::runtime::Tensor candidate_short_holder;
        auto candidate_holder = infinilm::runtime::Tensor::empty(
            runtime_, {graph_blocks_per_request * max_batch_size}, infinilm::runtime::DataType::kInt32);

        auto make_decode_input = [&](const std::vector<int32_t> &total_sequence_lengths_vec,
                                     size_t block_per_req,
                                     const infinilm::runtime::Tensor &block_tables_holder,
                                     size_t logical_bound,
                                     infinilm::runtime::Tensor &packed_i64_out) {
            const size_t b = total_sequence_lengths_vec.size();
            InfinilmModel::Input input;
            input.logical_kv_upper_bound = logical_bound;
            packed_i64_out.reset();
            if (b == 1 && position_id_axes == 1) {
                packed_i64_out = infinilm::runtime::Tensor::empty(
                    runtime_, {3}, infinilm::runtime::DataType::kInt64);
                runtime_.setDeviceMemory(packed_i64_out->data(), 0, packed_i64_out->nbytes());
                input.input_ids = packed_i64_out->narrow({{0, 0, 1}})->view({1, 1});
                input.position_ids = packed_i64_out->narrow({{0, 1, 1}});
                input.slot_mapping = packed_i64_out->narrow({{0, 2, 1}});
            } else {
                input.input_ids = infinilm::runtime::Tensor::empty(runtime_, {1, b}, infinilm::runtime::DataType::kInt64);
                input.position_ids = infinilm::runtime::Tensor::empty(
                    runtime_,
                    position_id_axes > 1
                        ? std::vector<size_t>{position_id_axes, b}
                        : std::vector<size_t>{b},
                    infinilm::runtime::DataType::kInt64);
                runtime_.setDeviceMemory(input.input_ids.value()->data(), 0, input.input_ids.value()->nbytes());
                runtime_.setDeviceMemory(input.position_ids.value()->data(), 0, input.position_ids.value()->nbytes());
                input.slot_mapping = infinilm::runtime::Tensor::empty(runtime_, {b}, infinilm::runtime::DataType::kInt64);
            }
            input.total_sequence_lengths = infinilm::runtime::Tensor::empty(runtime_, {b}, infinilm::runtime::DataType::kInt32);
            runtime_.setDeviceMemory(input.total_sequence_lengths.value()->data(), 0, input.total_sequence_lengths.value()->nbytes());
            runtime_.memcpyH2D(input.total_sequence_lengths.value()->data(), total_sequence_lengths_vec.data(), b * sizeof(int32_t), false);
            input.input_offsets = infinilm::runtime::Tensor::empty(runtime_, {b + 1}, infinilm::runtime::DataType::kInt32);
            std::vector<int32_t> input_offsets_vec(b + 1, 0);
            for (size_t i = 0; i <= b; i++) {
                input_offsets_vec[i] = i;
            }
            runtime_.memcpyH2D(input.input_offsets.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.cu_seqlens = infinilm::runtime::Tensor::empty(runtime_, {b + 1}, infinilm::runtime::DataType::kInt32);
            runtime_.memcpyH2D(input.cu_seqlens.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.block_tables = block_tables_holder->as_strided(
                {b, block_per_req},
                {static_cast<ptrdiff_t>(block_per_req), 1});
            initialize_paged_prepare_metadata(
                runtime_, input.block_tables.value(), input.slot_mapping.value(),
                nblocks, paged_config->block_size());

            // Only ordinary KV state is qualified by this prepare contract.
            forward_context.attn_metadata = {
                input.past_sequence_lengths,
                input.total_sequence_lengths,
                input.input_offsets,
                input.cu_seqlens,
                input.block_tables,
                input.slot_mapping,
            };
            forward_context.attn_metadata.logical_kv_upper_bound = logical_bound;
            forward_context.mamba_metadata = {
                input.input_offsets,
                std::nullopt,
                std::nullopt,
            };
            return input;
        };

        auto capture_decode = [&](size_t b,
                                  size_t block_per_req,
                                  const infinilm::runtime::Tensor &block_tables_holder,
                                  size_t logical_bound) {
            auto lengths = std::make_shared<std::vector<int32_t>>(b, 1);
            infinilm::runtime::Tensor packed_i64_dev;
            auto input = make_decode_input(*lengths, block_per_req,
                                           block_tables_holder, logical_bound,
                                           packed_i64_dev);

            const auto dev_type = runtime_.device().type();
            const bool can_capture_greedy_argmax = (b == 1 && graph_config_.tp_rank == 0 && graph_config_.pp_size == 1
                                                    && (dev_type == infinilm::runtime::Device::Type::kMars
                                                        || dev_type == infinilm::runtime::Device::Type::kMetax
                                                        || dev_type == infinilm::runtime::Device::Type::kNvidia
                                                        || dev_type == infinilm::runtime::Device::Type::kHygon));

            auto run_with_optional_argmax = [&]() {
                auto out = model_->forward(input, forward_context_);
                if (can_capture_greedy_argmax && out.logits && out.logits->is_contiguous()
                    && out.logits->ndim() == 3 && out.logits->size(0) == 1
                    && out.logits->size(1) == 1 && out.logits->size(2) > 0) {
                    auto greedy_id = infinilm::runtime::Tensor::empty(
                        runtime_, {1}, infinilm::runtime::DataType::kInt64);
                    auto row_logits = out.logits->view({out.logits->size(2)});
                    auto scalar_idx = greedy_id->view({});
                    infinilm::execution::submit<infini::ops::Argmax>(
                        runtime_,
                        infinilm::execution::RecordingPolicy::AllowHostReplay,
                        infini::ops::Argmax::DefaultConfig(dev_type),
                        row_logits, std::optional<int64_t>{}, false, scalar_idx);
                    out.greedy_token_id = std::move(greedy_id);
                }
                return out;
            };

            try {
                barrier_->wait();
                (void)run_with_optional_argmax();
                runtime_.syncStream();
                GraphRecordingGuard recording{runtime_};
                auto output = run_with_optional_argmax();
                const auto device_lengths = input.total_sequence_lengths.value()->view();
                std::shared_ptr<std::vector<int32_t>> bound_lengths;
                auto graph = recording.finish([&](const infini::ops::Tensor &tensor) -> std::shared_ptr<const void> {
                    if (tensor.data() != device_lengths.data() || tensor.device() != device_lengths.device()
                        || tensor.dtype() != device_lengths.dtype() || tensor.shape() != device_lengths.shape()
                        || tensor.strides() != device_lengths.strides()) {
                        return {};
                    }
                    bound_lengths = lengths;
                    return {lengths, lengths->data()};
                });
                barrier_->wait();

                return CompiledResult{std::move(input), std::make_tuple(std::move(graph), snapshot_output(output)),
                                      std::move(bound_lengths), std::move(packed_i64_dev)};
            } catch (...) {
                try {
                    runtime_.syncStream();
                } catch (...) { std::terminate(); }
                throw;
            }
        };

        for (size_t b : decode_batch_sizes_) {
            candidate_decode.emplace(
                std::make_pair(b, size_t{0}),
                capture_decode(b, graph_blocks_per_request, candidate_holder, 0));
        }

        const auto finite_profile = make_finite_paged_decode_profile(
            *paged_config, model_config.get(), model_->supports_kv_only_prepare(),
            runtime_.device().type(), graph_config_);
        if (supports_finite_paged_decode_bucket(finite_profile)) {
            for (size_t b : {size_t{1}, size_t{2}}) {
                if (b > max_batch_size) {
                    continue;
                }
                for (size_t bound : {size_t{256}, size_t{512}}) {
                    candidate_decode.emplace(
                        std::make_pair(b, bound),
                        capture_decode(b, bound / kBoundedDecodePageSize,
                                       candidate_holder, bound));
                }
            }
        }

        if (graph_blocks_per_request > kShortDecodeBlockTableWidth * 2
            && uses_short_decode_graph(
                *paged_config, model_->get_model_config().get(),
                runtime_.device().type(), graph_config_)) {
            candidate_short_holder = infinilm::runtime::Tensor::empty(
                runtime_,
                {kShortDecodeBlockTableWidth},
                infinilm::runtime::DataType::kInt32);
            candidate_short_decode.emplace(capture_decode(
                1,
                kShortDecodeBlockTableWidth,
                candidate_short_holder,
                0));
        }

        // No graph becomes available until every touched slot and metadata
        // reference has been restored. Failure destroys candidates, not a
        // partially published collection of plans.
        prepare_state.restore();
        compiled_map_decode_.swap(candidate_decode);
        compiled_short_decode_b1_.swap(candidate_short_decode);
        block_tables_holder_ = std::move(candidate_holder);
        short_block_tables_holder_ = std::move(candidate_short_holder);
        cached_bt_dev_ptr_ = nullptr;
        cached_bt_total_bytes_ = 0;
        cached_bt_rows_ = 0;
        cached_bt_active_cols_ = 0;
        cached_bt_values_.clear();
    }
    // Release staging blocks created by PrepareStateGuard and warmup forwards
    // so tight-VRAM models (e.g. 31B on 64 GiB) reclaim full headroom.
    runtime_.trimMemory();
}

PagedCompiler::Compiled PagedCompiler::get_compiled(const InfinilmModel::Input &input) {
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config == nullptr
        || !input.block_tables.has_value()
        || !input.block_tables.value()
        || input.block_tables.value()->ndim() != 2
        || !input.input_ids.has_value()
        || !input.input_ids.value()
        || input.input_ids.value()->ndim() != 2) {
        return {nullptr, nullptr};
    }

    const auto &runtime_block_tables = input.block_tables.value();
    const size_t batch_size = runtime_block_tables->size(0);
    const size_t block_per_req = runtime_block_tables->size(1);

    CompiledResult *selected_result = nullptr;
    bool use_short_decode_graph = false;
    size_t required_pages = 0;
    {
        // Compiled paged plans are decode-only.
        if (!is_cpu_contiguous_tensor(input.input_offsets,
                                      infinilm::runtime::DataType::kInt32,
                                      {batch_size + 1})
            || !is_packed_paged_decode(
                input.input_ids.value()->size(0),
                input.input_ids.value()->size(1),
                reinterpret_cast<const int32_t *>(input.input_offsets.value()->data()),
                batch_size + 1, batch_size)) {
            return {nullptr, nullptr};
        }

        const size_t logical_bound = input.logical_kv_upper_bound;
        if (logical_bound != 0) {
            if (batch_size > 2
                || (logical_bound != 256 && logical_bound != 512)
                || block_per_req != logical_bound / kBoundedDecodePageSize
                || !input.total_sequence_lengths.has_value()
                || !input.total_sequence_lengths.value()
                || input.total_sequence_lengths.value()->device().type()
                       != infinilm::runtime::Device::Type::kCpu
                || input.total_sequence_lengths.value()->dtype()
                       != infinilm::runtime::DataType::kInt32
                || !input.total_sequence_lengths.value()->is_contiguous()
                || input.total_sequence_lengths.value()->ndim() != 1
                || input.total_sequence_lengths.value()->size(0) != batch_size) {
                return {nullptr, nullptr};
            }
            const auto *lengths = reinterpret_cast<const int32_t *>(
                input.total_sequence_lengths.value()->data());
            for (size_t row = 0; row < batch_size; ++row) {
                if (lengths[row] <= 0
                    || static_cast<size_t>(lengths[row]) > logical_bound) {
                    return {nullptr, nullptr};
                }
            }
        }
        auto general_result = compiled_map_decode_.find(
            std::make_pair(batch_size, logical_bound));
        if (general_result == compiled_map_decode_.end()) {
            return {nullptr, nullptr};
        }
        selected_result = &general_result->second;

        if (logical_bound == 0 && batch_size == 1
            && compiled_short_decode_b1_.has_value()) {
            const auto &total_sequence_lengths = input.total_sequence_lengths;
            const bool valid_short_metadata = total_sequence_lengths.has_value()
                                           && total_sequence_lengths.value()
                                           && total_sequence_lengths.value()->device().type()
                                                  == infinilm::runtime::Device::Type::kCpu
                                           && total_sequence_lengths.value()->dtype()
                                                  == infinilm::runtime::DataType::kInt32
                                           && total_sequence_lengths.value()->ndim() == 1
                                           && total_sequence_lengths.value()->size(0) == 1
                                           && total_sequence_lengths.value()->is_contiguous()
                                           && runtime_block_tables->device().type()
                                                  == infinilm::runtime::Device::Type::kCpu
                                           && runtime_block_tables->dtype() == infinilm::runtime::DataType::kInt32
                                           && runtime_block_tables->is_contiguous();
            if (valid_short_metadata) {
                const int32_t total_sequence_length = reinterpret_cast<const int32_t *>(
                    total_sequence_lengths.value()->data())[0];
                if (total_sequence_length > 0
                    && static_cast<size_t>(total_sequence_length)
                           <= kShortDecodeMaxSequenceLength) {
                    required_pages = 1
                                   + (static_cast<size_t>(total_sequence_length) - 1)
                                         / paged_config->block_size();
                    if (required_pages <= kShortDecodeBlockTableWidth
                        && block_per_req >= required_pages) {
                        selected_result = &compiled_short_decode_b1_.value();
                        use_short_decode_graph = true;
                    }
                }
            }
        }
    }

    auto &graph_input = selected_result->input;
    const size_t compiled_block_per_req = graph_input.block_tables.value()->size(1);
    if ((!use_short_decode_graph && block_per_req > compiled_block_per_req)
        || graph_input.block_tables.value()->dtype()
               != runtime_block_tables->dtype()
        || graph_input.block_tables.value()->size(0) != batch_size
        || !required_tensors_compatible(graph_input.input_ids, input.input_ids)
        || !required_tensors_compatible(
            graph_input.position_ids, input.position_ids)
        || !required_tensors_compatible(
            graph_input.total_sequence_lengths,
            input.total_sequence_lengths)
        || !required_tensors_compatible(
            graph_input.input_offsets, input.input_offsets)
        || !required_tensors_compatible(
            graph_input.cu_seqlens, input.cu_seqlens)
        || !required_tensors_compatible(
            graph_input.slot_mapping, input.slot_mapping)
        || !optional_tensors_compatible(
            graph_input.mamba_init_state_indices,
            input.mamba_init_state_indices)
        || !optional_tensors_compatible(
            graph_input.mamba_final_state_indices,
            input.mamba_final_state_indices)) {
        // Validate every input before mutating storage shared by a graph.
        return {nullptr, nullptr};
    }

    if (selected_result->host_sequence_lengths) {
        runtime_.assertOwnerThread();
        if (!is_cpu_contiguous_tensor(input.total_sequence_lengths,
                                      infinilm::runtime::DataType::kInt32, {batch_size})) {
            return {nullptr, nullptr};
        }
        const auto *lengths = reinterpret_cast<const int32_t *>(input.total_sequence_lengths.value()->data());
        std::copy_n(lengths, batch_size, selected_result->host_sequence_lengths->begin());
    }

    auto async_h2d = [&](infinilm::runtime::Tensor &dst,
                         const infinilm::runtime::Tensor &src,
                         std::shared_ptr<infinilm::runtime::Memory> &pinned) {
        if (src->device().type() == infinilm::runtime::Device::Type::kCpu
            && src->is_contiguous() && dst->is_contiguous()
            && src->nbytes() == dst->nbytes() && src->nbytes() > 0) {
            const size_t nbytes = src->nbytes();
            if (!pinned || pinned->size() < nbytes) {
                pinned = runtime_.allocatePinnedHostMemory(nbytes);
            }
            std::memcpy(pinned->data(), src->data(), nbytes);
            runtime_.memcpyH2D(dst->data(), pinned->data(), nbytes, /*async=*/true);
        } else {
            dst->copy_from(runtime_, src);
        }
    };

    auto async_h2d_cached = [&](infinilm::runtime::Tensor &dst,
                                const infinilm::runtime::Tensor &src,
                                std::shared_ptr<infinilm::runtime::Memory> &pinned,
                                std::vector<uint8_t> &cache) {
        if (src->device().type() == infinilm::runtime::Device::Type::kCpu
            && src->is_contiguous() && dst->is_contiguous()
            && src->nbytes() == dst->nbytes() && src->nbytes() > 0) {
            const size_t nbytes = src->nbytes();
            if (cache.size() == nbytes
                && std::memcmp(cache.data(), src->data(), nbytes) == 0) {
                return;
            }
            cache.resize(nbytes);
            std::memcpy(cache.data(), src->data(), nbytes);
            if (!pinned || pinned->size() < nbytes) {
                pinned = runtime_.allocatePinnedHostMemory(nbytes);
            }
            std::memcpy(pinned->data(), src->data(), nbytes);
            runtime_.memcpyH2D(dst->data(), pinned->data(), nbytes, /*async=*/true);
        } else {
            cache.clear();
            dst->copy_from(runtime_, src);
        }
    };

    const bool use_packed_i64 = selected_result->packed_i64_dev
                             && input.input_ids.value()->device().type() == infinilm::runtime::Device::Type::kCpu
                             && input.position_ids.value()->device().type() == infinilm::runtime::Device::Type::kCpu
                             && input.slot_mapping.value()->device().type() == infinilm::runtime::Device::Type::kCpu
                             && input.input_ids.value()->is_contiguous()
                             && input.position_ids.value()->is_contiguous()
                             && input.slot_mapping.value()->is_contiguous()
                             && input.input_ids.value()->nbytes() == sizeof(int64_t)
                             && input.position_ids.value()->nbytes() == sizeof(int64_t)
                             && input.slot_mapping.value()->nbytes() == sizeof(int64_t);
    if (use_packed_i64) {
        constexpr size_t kPackedBytes = 3 * sizeof(int64_t);
        if (!selected_result->pinned_packed_i64
            || selected_result->pinned_packed_i64->size() < kPackedBytes) {
            selected_result->pinned_packed_i64 = runtime_.allocatePinnedHostMemory(kPackedBytes);
        }
        auto *dst_i64 = reinterpret_cast<int64_t *>(selected_result->pinned_packed_i64->data());
        dst_i64[0] = *reinterpret_cast<const int64_t *>(input.input_ids.value()->data());
        dst_i64[1] = *reinterpret_cast<const int64_t *>(input.position_ids.value()->data());
        dst_i64[2] = *reinterpret_cast<const int64_t *>(input.slot_mapping.value()->data());
        runtime_.memcpyH2D(selected_result->packed_i64_dev->data(), dst_i64,
                           kPackedBytes, /*async=*/true);
    } else {
        async_h2d(graph_input.input_ids.value(), input.input_ids.value(),
                  selected_result->pinned_input_ids);
        async_h2d(graph_input.position_ids.value(), input.position_ids.value(),
                  selected_result->pinned_position_ids);
    }
    async_h2d(graph_input.total_sequence_lengths.value(),
              input.total_sequence_lengths.value(),
              selected_result->pinned_total_seq_lens);
    async_h2d_cached(graph_input.input_offsets.value(),
                     input.input_offsets.value(),
                     selected_result->pinned_input_offsets,
                     selected_result->cached_input_offsets);
    async_h2d_cached(graph_input.cu_seqlens.value(),
                     input.cu_seqlens.value(),
                     selected_result->pinned_cu_seqlens,
                     selected_result->cached_cu_seqlens);

    auto &graph_block_tables = graph_input.block_tables.value();
    const size_t active_cols = use_short_decode_graph ? required_pages : block_per_req;
    if (runtime_block_tables->device().type() == infinilm::runtime::Device::Type::kCpu
        && runtime_block_tables->is_contiguous()
        && runtime_block_tables->dtype() == infinilm::runtime::DataType::kInt32
        && graph_block_tables->is_contiguous()) {
        const auto *src_bt = reinterpret_cast<const int32_t *>(runtime_block_tables->data());
        const size_t src_stride = block_per_req;
        const size_t dst_stride = compiled_block_per_req;
        const size_t active_count = batch_size * active_cols;
        bool bt_unchanged = (cached_bt_dev_ptr_ == graph_block_tables->data()
                             && cached_bt_total_bytes_ == graph_block_tables->nbytes()
                             && cached_bt_rows_ == batch_size
                             && cached_bt_active_cols_ == active_cols
                             && cached_bt_values_.size() == active_count);
        if (bt_unchanged) {
            if (active_cols == src_stride) {
                bt_unchanged = (std::memcmp(cached_bt_values_.data(), src_bt,
                                            active_count * sizeof(int32_t))
                                == 0);
            } else {
                for (size_t r = 0; r < batch_size && bt_unchanged; ++r) {
                    if (std::memcmp(cached_bt_values_.data() + r * active_cols,
                                    src_bt + r * src_stride,
                                    active_cols * sizeof(int32_t))
                        != 0) {
                        bt_unchanged = false;
                    }
                }
            }
        }
        if (!bt_unchanged) {
            const size_t total_bytes = graph_block_tables->nbytes();
            if (!pinned_block_tables_ || pinned_block_tables_->size() < total_bytes) {
                pinned_block_tables_ = runtime_.allocatePinnedHostMemory(total_bytes);
            }
            auto *dst_bt = reinterpret_cast<int32_t *>(pinned_block_tables_->data());
            std::memset(dst_bt, 0xFF, total_bytes);
            cached_bt_values_.resize(active_count);
            for (size_t r = 0; r < batch_size; ++r) {
                std::memcpy(dst_bt + r * dst_stride, src_bt + r * src_stride,
                            active_cols * sizeof(int32_t));
                std::memcpy(cached_bt_values_.data() + r * active_cols,
                            src_bt + r * src_stride,
                            active_cols * sizeof(int32_t));
            }
            runtime_.memcpyH2D(graph_block_tables->data(), dst_bt,
                               total_bytes, /*async=*/true);
            cached_bt_dev_ptr_ = graph_block_tables->data();
            cached_bt_total_bytes_ = total_bytes;
            cached_bt_rows_ = batch_size;
            cached_bt_active_cols_ = active_cols;
        }
    } else {
        cached_bt_dev_ptr_ = nullptr;
        if (use_short_decode_graph) {
            runtime_.setDeviceMemoryAsync(graph_block_tables->data(), 0xFF,
                                          graph_block_tables->nbytes(), runtime_.stream());
            runtime_.memcpyH2D(
                graph_block_tables->data(),
                runtime_block_tables->data(),
                required_pages * sizeof(int32_t),
                false);
        } else {
            runtime_.setDeviceMemoryAsync(graph_block_tables->data(), 0xFF,
                                          graph_block_tables->nbytes(), runtime_.stream());
            graph_block_tables->narrow({{1, 0, block_per_req}})
                ->copy_from(runtime_, runtime_block_tables);
        }
    }
    if (!use_packed_i64) {
        async_h2d(graph_input.slot_mapping.value(), input.slot_mapping.value(),
                  selected_result->pinned_slot_mapping);
    }

    const auto &compiled_output = std::get<1>(selected_result->compiled);
    auto shared_output = resume_output(*compiled_output);

    return std::make_tuple(std::get<0>(selected_result->compiled), shared_output);
}

} // namespace infinilm::engine
