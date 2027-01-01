#include <dlfcn.h>
#include "paged_compiler.hpp"
#include "../../models/deepseek_v4/deepseek_v4_cache.hpp"
#include "../../utils.hpp"
#include "paged_decode_bucket.hpp"
#include "paged_prepare_inputs.hpp"
#include "prepare_state_guard.hpp"
#include "runtime/memory.hpp"
#include "runtime/utils.hpp"

#include <infini/rt/device_guard.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <optional>
#include <spdlog/spdlog.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infinilm::engine {

// One worker owns the host staging area. Packed drafts can run entirely on
// device, so returning from draft submission does not prove that the host
// buffer can be overwritten. Fence just the copies on the verification stream.
struct VerifyStaging {
    explicit VerifyStaging(infinilm::runtime::Runtime &runtime) : device(runtime.device()) {}

    void wait_for_upload() {
        namespace rt = infini::rt::runtime;
        if (!pending) {
            return;
        }
        const auto status = rt::EventQuery(done);
        if (rt::IsEventNotReady(status)) {
            INFINILM_CHECK_ERROR(rt::EventSynchronize(done));
        } else {
            INFINILM_CHECK_ERROR(status);
        }
        pending = false;
    }

    void record(infini::rt::runtime::Stream stream) {
        namespace rt = infini::rt::runtime;
        if (!done) {
            INFINILM_CHECK_ERROR(rt::EventCreate(&done));
        }
        INFINILM_CHECK_ERROR(rt::EventRecord(done, stream));
        pending = true;
    }

    ~VerifyStaging() {
        namespace rt = infini::rt::runtime;
        if (done) {
            infini::rt::DeviceGuard guard{device.type(), device.index()};
            if (!guard.active() || (pending && rt::EventSynchronize(done) != rt::kSuccess)) {
                std::terminate(); // Releasing a live DMA source is unsafe.
            }
            if (rt::EventDestroy(done) != rt::kSuccess) {
                spdlog::warn("Failed to destroy the verification upload event");
            }
        }
    }

    infinilm::runtime::Device device;
    std::shared_ptr<infinilm::runtime::Memory> memory;
    infini::rt::runtime::Event done{};
    bool pending{false};
};

namespace {

constexpr size_t kExhaustivePlan = std::numeric_limits<size_t>::max();
constexpr size_t kStateOnlyPlan = kExhaustivePlan - 1;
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

template <size_t TableCount = 5>
bool upload_host_graph_inputs(infinilm::runtime::Runtime &runtime,
                              const InfinilmModel::Input &destination,
                              const InfinilmModel::Input &source,
                              VerifyStaging *staging,
                              infinilm::runtime::Tensor exhaustive_indices) {
    using infinilm::runtime::DataType;
    using infinilm::runtime::Device;
    using infinilm::runtime::Tensor;

    std::array<std::pair<Tensor, Tensor>, 7> inputs{{
        {destination.input_ids.value(), source.input_ids.value()},
        {destination.position_ids.value(), source.position_ids.value()},
        {destination.past_sequence_lengths.value(), source.past_sequence_lengths.value()},
        {destination.total_sequence_lengths.value(), source.total_sequence_lengths.value()},
        {destination.input_offsets.value(), source.input_offsets.value()},
        {destination.cu_seqlens.value(), source.cu_seqlens.value()},
        {destination.slot_mapping.value(), source.slot_mapping.value()},
    }};
    static_assert(TableCount == 1 || TableCount == 5);
    std::array<std::pair<Tensor, Tensor>, TableCount> tables{};
    tables[0] = {destination.block_tables.value(), source.block_tables.value()};
    if constexpr (TableCount == 5) {
        tables[1] = {destination.ratio4_block_tables.value(), source.ratio4_block_tables.value()};
        tables[2] = {destination.ratio128_block_tables.value(), source.ratio128_block_tables.value()};
        tables[3] = {destination.state4_block_tables.value(), source.state4_block_tables.value()};
        tables[4] = {destination.state128_block_tables.value(), source.state128_block_tables.value()};
    }
    const auto host_to_graph = [&](const auto &entry) {
        const auto &[dst, src] = entry;
        return src->device().type() == Device::Type::kCpu && src->is_contiguous()
            && dst->device() == runtime.device() && dst->is_contiguous();
    };
    if (!std::all_of(inputs.begin(), inputs.end(), host_to_graph)
        || !std::all_of(tables.begin(), tables.end(), [&](const auto &entry) {
               return host_to_graph(entry)
                   && entry.first->dtype() == DataType::kInt32
                   && entry.second->ndim() == 2;
           })) {
        return false;
    }

    std::byte *next_pinned = nullptr;
    if (staging) {
        size_t bytes = 0;
        for (const auto &entry : inputs) {
            bytes += entry.first->nbytes();
        }
        for (const auto &entry : tables) {
            bytes += entry.first->nbytes();
        }
        if (exhaustive_indices) {
            bytes += exhaustive_indices->nbytes();
        }
        staging->wait_for_upload();
        if (!staging->memory || staging->memory->size() < bytes) {
            staging->memory = runtime.allocatePinnedHostMemory(bytes);
        }
        next_pinned = staging->memory->data();
    }

    std::vector<infinilm::runtime::Runtime::HostUpload> uploads;
    uploads.reserve(inputs.size() + tables.size());
    const auto queue_contiguous = [&](Tensor &dst, const Tensor &src) {
        const void *host = src->data();
        if (next_pinned) {
            std::memcpy(next_pinned, host, dst->nbytes());
            host = next_pinned;
            next_pinned += dst->nbytes();
        }
        uploads.push_back({dst->data(), host, dst->nbytes()});
    };
    for (auto &[dst, src] : inputs) {
        queue_contiguous(dst, src);
    }

    std::vector<int32_t> host_indices;
    if (exhaustive_indices) {
        const auto *lengths = reinterpret_cast<const int32_t *>(source.total_sequence_lengths.value()->data());
        const size_t width = source.sample_all_positions ? 2 : 1;
        const size_t k = exhaustive_indices->size(2);
        if (exhaustive_indices->size(0) != width * source.total_sequence_lengths.value()->numel()) {
            return false;
        }
        if (!next_pinned) {
            host_indices.resize(exhaustive_indices->numel());
        }
        auto *indices = next_pinned ? reinterpret_cast<int32_t *>(next_pinned) : host_indices.data();
        // The valid range ends at the last completed compression group
        // for each row. The first verify row cannot see the second row.
        for (size_t i = 0; i < exhaustive_indices->size(0); ++i) {
            const size_t valid = (lengths[i / width] - width + i % width + 1) / 4;
            if (valid > k) {
                return false;
            }
            std::iota(indices + i * k, indices + i * k + valid, 0);
            std::fill(indices + i * k + valid, indices + (i + 1) * k, -1);
        }
        uploads.push_back({exhaustive_indices->data(), indices, exhaustive_indices->nbytes()});
        if (next_pinned) {
            next_pinned += exhaustive_indices->nbytes();
        }
    }
    std::array<std::vector<std::byte>, tables.size()> padded;
    for (size_t i = 0; i < tables.size(); ++i) {
        auto &[dst, src] = tables[i];
        if (dst->size(1) == src->size(1)) {
            queue_contiguous(dst, src);
            continue;
        }
        std::byte *host = next_pinned;
        if (host) {
            next_pinned += dst->nbytes();
        } else {
            padded[i].resize(dst->nbytes());
            host = padded[i].data();
        }
        // The primary block table uses -1 while compressor padding uses the null page.
        std::memset(host, i == 0 ? 0xFF : 0, dst->nbytes());
        const size_t row_bytes = src->size(1) * sizeof(int32_t);
        const size_t pitch = dst->size(1) * sizeof(int32_t);
        for (size_t row = 0; row < src->size(0); ++row) {
            std::memcpy(host + row * pitch, src->data() + row * row_bytes, row_bytes);
        }
        uploads.push_back({dst->data(), host, dst->nbytes()});
    }
    try {
        if (staging && std::getenv("INFINILM_DSV4_QUEUE_VERIFY_UPLOAD") != nullptr) {
            for (const auto &upload : uploads) {
                runtime.memcpyH2D(upload.destination, upload.source, upload.size);
            }
            staging->record(runtime.stream());
        } else {
            runtime.memcpyH2DBatch(uploads);
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
    return true;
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

    const char *configured = std::getenv("INFINILM_GRAPH_BATCH_SIZES");
    if (configured == nullptr) {
        configured = std::getenv("INFINILM_DECODE_GRAPH_BATCHES");
    }
    if (configured != nullptr) {
        std::istringstream input(configured);
        std::string item;
        while (std::getline(input, item, ',')) {
            if (item.empty()) {
                continue;
            }
            size_t batch_size = 0;
            try {
                size_t consumed = 0;
                batch_size = std::stoull(item, &consumed);
                if (consumed != item.size()) {
                    throw std::invalid_argument("Invalid graph batch size");
                }
            } catch (...) {
                throw std::invalid_argument(
                    "INFINILM_GRAPH_BATCH_SIZES contains an invalid batch: "
                    + item);
            }
            if (batch_size == 0 || batch_size > max_batch_size) {
                throw std::invalid_argument(
                    "INFINILM_GRAPH_BATCH_SIZES batch is outside the cache pool");
            }
            append_batch_size(batch_size);
        }
        if (decode_batch_sizes_.empty()) {
            throw std::invalid_argument("Empty graph batch sizes");
        }
        std::sort(decode_batch_sizes_.begin(), decode_batch_sizes_.end());
        decode_batch_sizes_.erase(std::unique(decode_batch_sizes_.begin(), decode_batch_sizes_.end()),
                                  decode_batch_sizes_.end());
        return;
    } else {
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
    }
    if (decode_batch_sizes_.empty() || decode_batch_sizes_.back() != max_batch_size) {
        decode_batch_sizes_.push_back(max_batch_size);
    }
}

bool supports_packed_v4_draft(const config::ModelConfig &config) {
    if (std::getenv("INFINILM_DSV4_MTP_PACKED_DRAFT") == nullptr
        || !config.is_dynamic_w8a8()) {
        return false;
    }
    const auto &json = config.get_config_json();
    const auto ratios = json.find("compress_ratios");
    const auto draft_layer = config.get<size_t>("num_hidden_layers");
    return ratios == json.end() || draft_layer >= ratios->size()
        || (*ratios)[draft_layer].get<size_t>() <= 1;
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
        ratio4_block_tables_holder_.reset();
        ratio128_block_tables_holder_.reset();
        state4_block_tables_holder_.reset();
        state128_block_tables_holder_.reset();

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

        const bool uses_v4_decode_metadata = model_config && model_config->is_dynamic_w8a8();
        if (decode_batch_sizes_.empty()) {
            return;
        }
        if (!model_->supports_kv_only_prepare()) {
            skip_unavailable_prepare("paged graph prepare cannot restore this model's state");
            return;
        }
        const size_t position_id_axes = model_config == nullptr
                                          ? 1
                                          : model_config->get_or<size_t>("position_id_axes", 1);
        if (position_id_axes == 0) {
            throw std::runtime_error("PagedCompiler: position_id_axes must be positive");
        }

        const auto model_pools = model_->recurrent_state_pools();
        const size_t capacity = detail::recurrent_warmup_capacity(forward_context, model_pools);
        auto batches = decode_batch_sizes_;
        if (has_mamba_state) {
            const size_t requested = batches.size();
            batches.erase(std::remove_if(batches.begin(), batches.end(),
                                         [capacity](size_t b) { return b > capacity; }),
                          batches.end());
            if (batches.empty()) {
                skip_unavailable_prepare("paged graph prepare: recurrent warmup capacity covers no requested decode batch size");
                return;
            }
            if (batches.size() < requested) {
                spdlog::warn(
                    "Paged graph prepare: recurrent warmup capacity {} drops {} "
                    "of {} requested decode batch size(s)",
                    capacity, requested - batches.size(), requested);
            }
        }
        const size_t max_batch_size = *std::max_element(batches.begin(), batches.end());
        size_t capture_block_per_req = nblocks;
        if (const char *custom_width = std::getenv("INFINILM_DECODE_GRAPH_TABLE_BLOCKS")) {
            try {
                capture_block_per_req = std::stoull(custom_width);
            } catch (...) {
                throw std::invalid_argument(
                    "INFINILM_DECODE_GRAPH_TABLE_BLOCKS must be an integer");
            }
            if (capture_block_per_req == 0 || capture_block_per_req > nblocks) {
                throw std::invalid_argument(
                    "INFINILM_DECODE_GRAPH_TABLE_BLOCKS is outside the cache pool");
            }
        }
        if (nblocks > static_cast<size_t>(std::numeric_limits<int32_t>::max())
            || nblocks > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max()) / max_batch_size) {
            throw std::invalid_argument("paged prepare block table size overflows");
        }
        const bool capture_verify = uses_v4_decode_metadata
                                 && graph_config_.pp_size == 1
                                 && paged_config->block_size() >= 2
                                 && position_id_axes == 1
                                 && std::getenv("INFINILM_DSV4_MTP_VERIFY_GRAPH") != nullptr;
        const bool wide_mtp_graph = capture_verify
                                 && std::getenv("INFINILM_DSV4_MTP_LARGE_BATCH_GRAPH") != nullptr;
        const size_t verify_batch_limit = wide_mtp_graph ? std::min(max_batch_size, size_t{16}) : size_t{4};
        const size_t graph_table_rows = wide_mtp_graph ? std::max(max_batch_size, 2 * verify_batch_limit) : max_batch_size;
        const bool quantized_output = model_config && model_config->uses_int8_experts_and_projection();
        auto write_views = quantized_output
                             ? model_->paged_prepare_write_views(forward_context, max_batch_size)
                             : paged_prepare_views(
                                   runtime_, forward_context, nblocks, paged_config->block_size(),
                                   max_batch_size, capture_verify ? 2 : 1,
                                   uses_v4_decode_metadata ? models::deepseek_v4::w8a8::state_pool_blocks(nblocks) : 0);
        detail::append_recurrent_prepare_views(write_views, forward_context.conv_state_vec, max_batch_size);
        detail::append_recurrent_prepare_views(write_views, forward_context.ssm_state_vec, max_batch_size);
        detail::append_recurrent_prepare_views(write_views, model_pools, max_batch_size);
        PrepareStateGuard prepare_state{runtime_, forward_context, std::move(write_views)};
        decltype(compiled_map_decode_) candidate_decode;
        decltype(compiled_map_draft_) candidate_draft;
        decltype(compiled_map_selected_draft_) candidate_selected_draft;
        decltype(compiled_map_verify_) candidate_verify;
        decltype(compiled_map_packed_draft_) candidate_packed_draft;
        decltype(compiled_short_decode_b1_) candidate_short_decode;
        infinilm::runtime::Tensor candidate_short_holder;
        auto candidate_holder = infinilm::runtime::Tensor::empty(
            runtime_, {graph_blocks_per_request * graph_table_rows},
            infinilm::runtime::DataType::kInt32);
        const auto state_block_size = [](const char *name, size_t fallback) {
            const char *raw = std::getenv(name);
            if (raw == nullptr) {
                return fallback;
            }
            const size_t value = static_cast<size_t>(std::stoull(raw));
            if (value == 0) {
                throw std::invalid_argument(std::string(name) + " must be positive");
            }
            return value;
        };
        infinilm::runtime::Tensor candidate_ratio4_holder, candidate_ratio128_holder;
        infinilm::runtime::Tensor candidate_state4_holder, candidate_state128_holder;
        size_t state4_block_size = 0, state128_block_size = 0;
        if (uses_v4_decode_metadata) {
            state4_block_size = state_block_size(
                "INFINILM_DSV4_STATE4_BLOCK_SIZE", 4);
            state128_block_size = state_block_size(
                "INFINILM_DSV4_STATE128_BLOCK_SIZE", 8);
            if (paged_config->block_size() % state4_block_size != 0
                || paged_config->block_size() % state128_block_size != 0) {
                throw std::invalid_argument(
                    "DeepSeek V4 state block sizes must divide block_size");
            }
            const size_t state4_pool_blocks = nblocks * (paged_config->block_size() / state4_block_size);
            const size_t state128_pool_blocks = nblocks * (paged_config->block_size() / state128_block_size);
            candidate_ratio4_holder = infinilm::runtime::Tensor::empty(
                runtime_, {nblocks * graph_table_rows}, infinilm::runtime::DataType::kInt32);
            candidate_ratio128_holder = infinilm::runtime::Tensor::empty(
                runtime_, {nblocks * graph_table_rows}, infinilm::runtime::DataType::kInt32);
            candidate_state4_holder = infinilm::runtime::Tensor::empty(
                runtime_, {state4_pool_blocks * graph_table_rows}, infinilm::runtime::DataType::kInt32);
            candidate_state128_holder = infinilm::runtime::Tensor::empty(
                runtime_, {state128_pool_blocks * graph_table_rows}, infinilm::runtime::DataType::kInt32);
            for (auto *holder : {
                     &candidate_ratio4_holder,
                     &candidate_ratio128_holder,
                     &candidate_state4_holder,
                     &candidate_state128_holder}) {
                runtime_.setDeviceMemoryAsync(
                    (*holder)->data(), 0, (*holder)->nbytes(), runtime_.stream());
            }
        }
        auto make_decode_input = [&](const std::vector<int32_t> &total_sequence_lengths_vec,
                                     size_t block_per_req,
                                     const infinilm::runtime::Tensor &block_tables_holder,
                                     size_t logical_bound, size_t query_length) {
            const size_t b = total_sequence_lengths_vec.size();
            const size_t tokens = b * query_length;
            InfinilmModel::Input input;
            input.logical_kv_upper_bound = logical_bound;
            input.sample_all_positions = query_length == 2;
            input.input_ids = infinilm::runtime::Tensor::empty(runtime_, {1, tokens}, infinilm::runtime::DataType::kInt64);
            input.position_ids = infinilm::runtime::Tensor::empty(
                runtime_,
                position_id_axes > 1
                    ? std::vector<size_t>{position_id_axes, b}
                    : std::vector<size_t>{tokens},
                infinilm::runtime::DataType::kInt64);
            input.past_sequence_lengths = infinilm::runtime::Tensor::empty(
                runtime_, {b}, infinilm::runtime::DataType::kInt32);
            input.total_sequence_lengths = infinilm::runtime::Tensor::empty(runtime_, {b}, infinilm::runtime::DataType::kInt32);
            runtime_.setDeviceMemory(input.input_ids.value()->data(), 0, input.input_ids.value()->nbytes());
            runtime_.setDeviceMemory(input.position_ids.value()->data(), 0, input.position_ids.value()->nbytes());
            runtime_.setDeviceMemory(input.past_sequence_lengths.value()->data(), 0, input.past_sequence_lengths.value()->nbytes());
            runtime_.setDeviceMemory(input.total_sequence_lengths.value()->data(), 0, input.total_sequence_lengths.value()->nbytes());
            runtime_.memcpyH2D(input.total_sequence_lengths.value()->data(), total_sequence_lengths_vec.data(), b * sizeof(int32_t), false);
            input.input_offsets = infinilm::runtime::Tensor::empty(runtime_, {b + 1}, infinilm::runtime::DataType::kInt32);
            std::vector<int32_t> input_offsets_vec(b + 1, 0);
            for (size_t i = 0; i <= b; i++) {
                input_offsets_vec[i] = static_cast<int32_t>(i * query_length);
            }
            runtime_.memcpyH2D(input.input_offsets.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.cu_seqlens = infinilm::runtime::Tensor::empty(runtime_, {b + 1}, infinilm::runtime::DataType::kInt32);
            runtime_.memcpyH2D(input.cu_seqlens.value()->data(), input_offsets_vec.data(), (b + 1) * sizeof(int32_t), false);
            input.block_tables = block_tables_holder->as_strided(
                {b, block_per_req},
                {static_cast<ptrdiff_t>(block_per_req), 1});
            if (uses_v4_decode_metadata) {
                const size_t ratio4_width = std::max<size_t>(1, (block_per_req + 3) / 4);
                const size_t ratio128_width = std::max<size_t>(1, (block_per_req + 127) / 128);
                const size_t state4_width = block_per_req * (paged_config->block_size() / state4_block_size);
                const size_t state128_width = block_per_req * (paged_config->block_size() / state128_block_size);
                input.ratio4_block_tables = candidate_ratio4_holder->as_strided(
                    {b, ratio4_width}, {static_cast<ptrdiff_t>(ratio4_width), 1});
                input.ratio128_block_tables = candidate_ratio128_holder->as_strided(
                    {b, ratio128_width}, {static_cast<ptrdiff_t>(ratio128_width), 1});
                input.state4_block_tables = candidate_state4_holder->as_strided(
                    {b, state4_width}, {static_cast<ptrdiff_t>(state4_width), 1});
                input.state128_block_tables = candidate_state128_holder->as_strided(
                    {b, state128_width}, {static_cast<ptrdiff_t>(state128_width), 1});
            }
            input.slot_mapping = infinilm::runtime::Tensor::empty(runtime_, {tokens}, infinilm::runtime::DataType::kInt64);
            initialize_paged_prepare_metadata(
                runtime_, input.block_tables.value(), input.slot_mapping.value(),
                nblocks, paged_config->block_size(), query_length);

            forward_context.attn_metadata = {
                input.past_sequence_lengths,
                input.total_sequence_lengths,
                input.input_offsets,
                input.cu_seqlens,
                input.block_tables,
                input.slot_mapping,
            };
            forward_context.attn_metadata.ratio4_block_tables = input.ratio4_block_tables;
            forward_context.attn_metadata.ratio128_block_tables = input.ratio128_block_tables;
            forward_context.attn_metadata.state4_block_tables = input.state4_block_tables;
            forward_context.attn_metadata.state128_block_tables = input.state128_block_tables;
            forward_context.attn_metadata.logical_kv_upper_bound = logical_bound;
            if (query_length == 2) {
                forward_context.attn_metadata.max_query_length = query_length;
                forward_context.attn_metadata.max_sequence_length = block_per_req * paged_config->block_size();
            }
            if (uses_v4_decode_metadata) {
                // Paged graphs are decode-only. Keep the synthetic tensors at
                // slot zero while recording V4's decode-specific operator path.
                forward_context.attn_metadata.first_past_sequence_length = 1;
            }
            if (has_mamba_state) {
                input.mamba_init_state_indices = infinilm::runtime::Tensor::empty(
                    runtime_, {b}, infinilm::runtime::DataType::kInt32);
                input.mamba_final_state_indices = infinilm::runtime::Tensor::empty(
                    runtime_, {b}, infinilm::runtime::DataType::kInt32);
                std::vector<int32_t> warmup_rows(b);
                std::iota(warmup_rows.begin(), warmup_rows.end(), 1);
                runtime_.memcpyH2D(
                    input.mamba_init_state_indices.value()->data(),
                    warmup_rows.data(), b * sizeof(int32_t), false);
                runtime_.memcpyH2D(
                    input.mamba_final_state_indices.value()->data(),
                    warmup_rows.data(), b * sizeof(int32_t), false);
                forward_context.mamba_metadata = {
                    input.input_offsets,
                    input.mamba_init_state_indices,
                    input.mamba_final_state_indices,
                };
            } else {
                forward_context.mamba_metadata = {
                    input.input_offsets,
                    std::nullopt,
                    std::nullopt,
                };
            }
            return input;
        };

        auto capture_decode = [&](size_t b,
                                  size_t block_per_req,
                                  const infinilm::runtime::Tensor &block_tables_holder,
                                  size_t logical_bound, bool draft = false,
                                  size_t query_length = 1,
                                  bool selected_draft = false, bool exhaustive = false, bool state_only = false) {
            auto lengths = std::make_shared<std::vector<int32_t>>(
                b, static_cast<int32_t>(query_length));
            auto input = make_decode_input(*lengths, block_per_req,
                                           block_tables_holder, logical_bound, query_length);
            if (state_only) {
                // Keep both compressor state updates. No compressed group
                // completes, so the attention and index caches need no write.
                forward_context.attn_metadata.compressed_rows_ratio4 = 0;
                forward_context.attn_metadata.compressed_rows_ratio128 = 0;
            }
            auto &indices = forward_context.attn_metadata.exhaustive_indices;
            if (exhaustive) {
                indices = infinilm::runtime::Tensor::empty_parameter(
                    runtime_, {b * query_length, 1, model_config->get<size_t>("index_topk")},
                    infinilm::runtime::DataType::kInt32);
                runtime_.setDeviceMemoryAsync(indices->data(), 0xff, indices->nbytes(), runtime_.stream());
            }
            if (draft) {
                const auto width = model_config->get<size_t>("hidden_size") * model_config->get<size_t>("hc_mult");
                auto hidden = infinilm::runtime::Tensor::empty(
                    runtime_, {1, b * query_length, width}, model_config->get_dtype());
                runtime_.setDeviceMemoryAsync(hidden->data(), 0, hidden->nbytes(),
                                              runtime_.stream());
                input.target_hidden_states = std::move(hidden);
                if (selected_draft) {
                    std::vector<int32_t> indices(b * query_length / 2);
                    for (size_t row = 0; row < indices.size(); ++row) {
                        indices[row] = static_cast<int32_t>(2 * row + 1);
                    }
                    auto device_indices = infinilm::runtime::Tensor::empty(
                        runtime_, {indices.size()}, infinilm::runtime::DataType::kInt32);
                    runtime_.memcpyH2D(device_indices->data(), indices.data(),
                                       device_indices->nbytes(), /*async=*/false);
                    input.draft_logits_indices = std::move(device_indices);
                }
            }

            try {
                barrier_->wait();
                if (std::getenv("BW_LOAD") && runtime_.device().index()==0)
                    fprintf(stderr,"BW_CAPTURE warmup b=%zu\n",b);
                (void)model_->forward(input, forward_context_);
                runtime_.syncStream();
                const bool sync_dense = runtime_.device().type() == infinilm::runtime::Device::Type::kHygon
                                     && model_config && (model_config->get<std::string>("model_type") == "qwen2"
                                          || model_config->get<std::string>("model_type") == "qwen3_moe");
                // All TP peers must have completed their BLAS warm-up before recording.
                if (sync_dense) {
                    barrier_->wait();
                }
                GraphRecordingGuard recording{runtime_};
                // A single entry in the decode graph remaps the logical page IDs.
                // Keep the physical table live until all PA28 consumers have been recorded.
                struct PageScope { void (*clear)() = nullptr; ~PageScope(){if(clear)clear();} } scope;
                infinilm::runtime::Tensor shared_pages;
                if(std::getenv("BW_TP_PAGES") && sync_dense && !draft && query_length==1 &&
                    (paged_config->block_size()==256 || paged_config->block_size()==512)){
                    using Exp=int(*)(void*,int,void*,void*,int,int,int);
                    static Exp expand=reinterpret_cast<Exp>(dlsym(RTLD_DEFAULT,std::getenv("BW_SPLIT4")?"bw_expand4":"bw_expand"));
                    scope.clear=reinterpret_cast<void(*)()>(dlsym(RTLD_DEFAULT,"bw_clear"));
                    if(!expand || !scope.clear)throw std::runtime_error("Missing TP page provider");
                    const bool use_pa64=std::getenv("BW_PA64") && (b >= (std::getenv("BW_SPLIT4") ? 14u : 8u) || paged_config->block_size()==512);
                    const int ratio=paged_config->block_size()/(use_pa64 ? 64 : 128);
                    auto &rt=runtime_;
                    // Keep query offsets in the same graph-owned allocation as
                    // the physical page table. One expansion for all layers.
                    const size_t extra=std::getenv("BW_SPLIT4")?b+1:0;
                    shared_pages=infinilm::runtime::Tensor::empty(rt,{b*block_per_req*size_t(ratio)+extra},infinilm::runtime::DataType::kInt32);
                    infinilm::execution::graph::GraphTensor src(rt,input.block_tables.value()),dst(rt,shared_pages);
                    auto run=[src,dst,b,block_per_req,ratio,&rt]() mutable {
                        if(expand(reinterpret_cast<void*>(rt.stream()),rt.device().index(),src->data(),
                                  dst->data(),int(b),int(block_per_req),ratio))
                            throw std::runtime_error("TP decode page mapping failed");
                    };
                    rt.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(std::move(run),true,false));
                }
                auto output = model_->forward(input, forward_context_);
                // Complete setup on all ranks before the first HIP stream starts capture.
                if (sync_dense) {
                    barrier_->wait();
                }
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
                },
                                              runtime_.device().type() == infinilm::runtime::Device::Type::kHygon && model_config && model_config->get<std::string>("model_type") == "qwen3_moe");
                barrier_->wait();

                auto packed_qli = query_length == 2 && !draft
                                    ? forward_context.deepseek_v4_qli_metadata.at(global_state::kDeepseekV4PackedVerifyQliKey)
                                    : nullptr;
                return CompiledResult{std::move(input), std::make_tuple(std::move(graph), snapshot_output(output)),
                                      std::move(bound_lengths), std::move(packed_qli), indices};
            } catch (...) {
                try {
                    runtime_.syncStream();
                } catch (...) { std::terminate(); }
                throw;
            }
        };

        for (size_t b : batches) {
            candidate_decode.emplace(
                std::make_pair(b, size_t{0}),
                capture_decode(b, graph_blocks_per_request, candidate_holder, 0));
        }

        if (quantized_output
            && std::getenv("INFINILM_DSV4_FULL_PAGED")) {
            constexpr size_t c4_index_capacity = 4 * 512;
            for (const auto batch : decode_batch_sizes_) {
                candidate_decode.emplace(
                    std::make_pair(batch, c4_index_capacity),
                    capture_decode(batch, graph_blocks_per_request, candidate_holder,
                                   c4_index_capacity));
            }
        }

        const bool capture_draft = uses_v4_decode_metadata && graph_config_.pp_size == 1 && model_config->get_or<size_t>("num_nextn_predict_layers", 0) != 0 && std::getenv("INFINILM_DISABLE_MTP") == nullptr && std::getenv("INFINILM_DSV4_MTP_DRAFT_GRAPH") != nullptr;
        if (capture_draft) {
            std::vector<size_t> draft_batch_sizes;
            for (size_t batch : decode_batch_sizes_) {
                if (batch <= 8) {
                    draft_batch_sizes.push_back(batch);
                }
                if (wide_mtp_graph && batch <= verify_batch_limit) {
                    draft_batch_sizes.push_back(2 * batch);
                }
            }
            std::sort(draft_batch_sizes.begin(), draft_batch_sizes.end());
            draft_batch_sizes.erase(std::unique(draft_batch_sizes.begin(), draft_batch_sizes.end()), draft_batch_sizes.end());
            for (size_t b : draft_batch_sizes) {
                candidate_draft.emplace(
                    std::make_pair(b, size_t{0}),
                    capture_decode(b, graph_blocks_per_request, candidate_holder, 0, true));
                const auto *selected_logits = std::getenv("INFINILM_DSV4_MTP_SELECTED_DRAFT_LOGITS");
                if (b % 2 == 0 && selected_logits && std::string_view(selected_logits) == "1") {
                    candidate_selected_draft.emplace(
                        std::make_pair(b, size_t{0}),
                        capture_decode(b, graph_blocks_per_request, candidate_holder, 0,
                                       /*draft=*/true, /*query_length=*/1,
                                       /*selected_draft=*/true));
                }
            }
        }

        if (capture_draft && capture_verify && supports_packed_v4_draft(*model_config)) {
            for (size_t b : decode_batch_sizes_) {
                if (b <= verify_batch_limit) {
                    candidate_packed_draft.emplace(
                        std::make_pair(b, size_t{0}),
                        capture_decode(b, graph_blocks_per_request, candidate_holder, 0,
                                       /*draft=*/true, /*query_length=*/2,
                                       /*selected_draft=*/true));
                }
            }
        }

        if (capture_verify) {
            for (size_t b : decode_batch_sizes_) {
                if (b <= verify_batch_limit) {
                    candidate_verify.emplace(
                        std::make_pair(b, size_t{0}),
                        capture_decode(b, graph_blocks_per_request, candidate_holder, 0,
                                       /*draft=*/false, /*query_length=*/2));
                }
            }
        }

        // Decode often advances every row within its current group. Verify
        // batches advance unevenly and keep the general plan.
        if (uses_v4_decode_metadata && graph_config_.pp_size == 1 && !capture_verify
            && runtime_.device().type() == infinilm::runtime::Device::Type::kAscend
            && std::getenv("INFINILM_DSV4_DIRECT_HOST_DECODE")
            && std::getenv("INFINILM_DSV4_STATE_ONLY_GRAPH")) {
            for (size_t b : decode_batch_sizes_) {
                if (b > 1) {
                    candidate_decode.emplace(std::make_pair(b, kStateOnlyPlan),
                                             capture_decode(b, graph_blocks_per_request, candidate_holder, 0,
                                                            false, 1, false, false, /*state_only=*/true));
                }
            }
        }

        // Record an extra plan for short contexts. The ordinary graph is
        // always available when the batch grows beyond the top-k boundary.
        if (uses_v4_decode_metadata && graph_config_.pp_size == 1
            && runtime_.device().type() == infinilm::runtime::Device::Type::kAscend
            && model_config->get_or<size_t>("index_topk", 0) == 512
            && std::getenv(capture_verify ? "INFINILM_DSV4_DIRECT_HOST_VERIFY"
                                          : "INFINILM_DSV4_DIRECT_HOST_DECODE")
            && std::getenv("INFINILM_DSV4_EXHAUSTIVE_INDEX")) {
            for (size_t b : decode_batch_sizes_) {
                if (b > 1 && (!capture_verify || b <= verify_batch_limit)) {
                    auto &plans = capture_verify ? candidate_verify : candidate_decode;
                    plans.emplace(std::make_pair(b, kExhaustivePlan),
                                  capture_decode(b, graph_blocks_per_request, candidate_holder, 0,
                                                 /*draft=*/false, capture_verify ? 2 : 1,
                                                 /*selected_draft=*/false, /*exhaustive=*/true));
                }
            }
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

        if (uses_short_decode_graph(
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
        compiled_map_draft_.swap(candidate_draft);
        compiled_map_selected_draft_.swap(candidate_selected_draft);
        compiled_map_packed_draft_.swap(candidate_packed_draft);
        compiled_map_verify_.swap(candidate_verify);
        compiled_short_decode_b1_.swap(candidate_short_decode);
        block_tables_holder_ = std::move(candidate_holder);
        short_block_tables_holder_ = std::move(candidate_short_holder);
        ratio4_block_tables_holder_ = std::move(candidate_ratio4_holder);
        ratio128_block_tables_holder_ = std::move(candidate_ratio128_holder);
        state4_block_tables_holder_ = std::move(candidate_state4_holder);
        state128_block_tables_holder_ = std::move(candidate_state128_holder);
    }
}

PagedCompiler::Compiled PagedCompiler::get_compiled(
    const InfinilmModel::Input &input,
    const infinilm::runtime::Tensor &host_input_offsets,
    InfinilmModel::Input *captured_inputs) {
    const bool lookup_log = std::getenv("INFINILM_LOG_GRAPH_LOOKUP") != nullptr;
    const auto log_lookup = [&](const char *reason) {
        if (lookup_log) {
            std::fprintf(stderr,
                         "V4_GRAPH_LOOKUP reason=%s bound=%zu has_blocks=%d "
                         "has_ids=%d\n",
                         reason, input.logical_kv_upper_bound,
                         input.block_tables.has_value(),
                         input.input_ids.has_value());
        }
    };
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(
        model_->get_cache_config());
    if (paged_config == nullptr
        || !input.block_tables.has_value()
        || !input.block_tables.value()
        || input.block_tables.value()->ndim() != 2
        || !input.input_ids.has_value()
        || !input.input_ids.value()
        || input.input_ids.value()->ndim() != 2) {
        log_lookup("invalid_base");
        return {nullptr, nullptr};
    }

    const auto &runtime_block_tables = input.block_tables.value();
    const size_t batch_size = runtime_block_tables->size(0);
    const size_t block_per_req = runtime_block_tables->size(1);

    CompiledResult *selected_result = nullptr;
    bool use_short_decode_graph = false;
    size_t required_pages = 0;
    {
        // Prefer the caller's validated CPU metadata. The device tensor is
        // still the source for graph replay, so lookup never changes it.
        constexpr auto cpu_kind = infinilm::runtime::Device::Type::kCpu;
        const auto cpu = infinilm::runtime::Device{cpu_kind};
        const auto dtype = infinilm::runtime::DataType::kInt32;
        const auto &offsets = input.input_offsets;
        const auto shape = std::vector<size_t>{batch_size + 1};
        infinilm::runtime::Tensor offsets_for_check;
        if (is_cpu_contiguous_tensor(offsets, dtype, shape)) {
            offsets_for_check = offsets.value();
        } else if (offsets && offsets.value() && offsets.value()->is_contiguous()
                   && offsets.value()->shape() == shape && offsets.value()->dtype() == dtype) {
            auto host = host_input_offsets
                          ? std::optional<infinilm::runtime::Tensor>{host_input_offsets}
                          : std::nullopt;
            offsets_for_check = is_cpu_contiguous_tensor(host, dtype, shape)
                                  ? host_input_offsets
                                  : offsets.value()->to(runtime_, cpu);
        }
        const auto *offset_data = offsets_for_check
                                    ? reinterpret_cast<const int32_t *>(offsets_for_check->data())
                                    : nullptr;
        const auto &ids = input.input_ids.value();
        const bool verify = input.sample_all_positions && !input.target_hidden_states;
        bool valid_layout = offset_data != nullptr;
        if (valid_layout && input.sample_all_positions) {
            valid_layout = forward_context_.attn_metadata.first_past_sequence_length.value_or(0) > 0
                        && ids->size(0) == 1 && ids->size(1) == 2 * batch_size;
            for (size_t row = 0; valid_layout && row <= batch_size; ++row) {
                valid_layout = offset_data[row] == static_cast<int32_t>(2 * row);
            }
        } else if (valid_layout) {
            valid_layout = is_packed_paged_decode(ids->size(0), ids->size(1),
                                                  offset_data, batch_size + 1, batch_size);
        }
        if (!valid_layout) {
            log_lookup("not_packed_decode");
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
                log_lookup("finite_metadata_invalid");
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
        const bool packed_draft = input.sample_all_positions && input.target_hidden_states;
        auto &plans = packed_draft               ? compiled_map_packed_draft_
                    : verify                     ? compiled_map_verify_
                    : input.draft_logits_indices ? compiled_map_selected_draft_
                    : input.target_hidden_states ? compiled_map_draft_
                                                 : compiled_map_decode_;
        auto general_result = plans.find(
            std::make_pair(batch_size, logical_bound));
        if (general_result == plans.end()) {
            log_lookup("map_miss");
            return {nullptr, nullptr};
        }
        selected_result = &general_result->second;
        if (!input.target_hidden_states && logical_bound == 0
            && input.input_ids.value()->device().type() == cpu_kind
            && is_cpu_contiguous_tensor(input.total_sequence_lengths, dtype, {batch_size})) {
            const auto state_plan = plans.find(std::make_pair(batch_size, kStateOnlyPlan));
            if (!verify && state_plan != plans.end()
                && is_cpu_contiguous_tensor(input.past_sequence_lengths, dtype, {batch_size})) {
                const auto *past = reinterpret_cast<const int32_t *>(input.past_sequence_lengths.value()->data());
                const auto *total = reinterpret_cast<const int32_t *>(input.total_sequence_lengths.value()->data());
                // A ratio-128 boundary is also a ratio-4 boundary. A single
                // emitting row needs the full batch plan, even for mixed ages.
                bool state_only = true;
                for (size_t row = 0; row < batch_size; ++row) {
                    if (total[row] <= 0 || past[row] != total[row] - 1 || total[row] % 4 == 0) {
                        state_only = false;
                        break;
                    }
                }
                if (state_only) {
                    selected_result = &state_plan->second;
                }
            }
            const auto plan = plans.find(std::make_pair(batch_size, kExhaustivePlan));
            if (plan != plans.end()) {
                const auto *lengths = reinterpret_cast<const int32_t *>(input.total_sequence_lengths.value()->data());
                const auto topk = plan->second.exhaustive_indices->size(2);
                if (std::all_of(lengths, lengths + batch_size, [&](int32_t len) {
                        return len >= (verify ? 2 : 1) && static_cast<size_t>(len) / 4 <= topk;
                    })) {
                    selected_result = &plan->second;
                }
            }
        }

        constexpr size_t c4_index_capacity = 4 * 512;
        if (!verify && !input.target_hidden_states && logical_bound == 0
            && model_->get_model_config() && model_->get_model_config()->uses_int8_experts_and_projection()
            && is_cpu_contiguous_tensor(input.total_sequence_lengths,
                                        infinilm::runtime::DataType::kInt32, {batch_size})) {
            const auto short_plan = compiled_map_decode_.find(
                std::make_pair(batch_size, c4_index_capacity));
            if (short_plan != compiled_map_decode_.end()) {
                const auto *lengths = reinterpret_cast<const int32_t *>(
                    input.total_sequence_lengths.value()->data());
                if (std::all_of(lengths, lengths + batch_size, [](int32_t length) {
                        return length > 0 && static_cast<size_t>(length) <= c4_index_capacity;
                    })) {
                    selected_result = &short_plan->second;
                }
            }
        }

        if (!verify && !input.target_hidden_states && logical_bound == 0 && batch_size == 1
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

    // A tokens-only capture cannot satisfy a caller asking for full logits.
    if (!input.sampled_logits_only && std::getenv("INFINILM_DSV4_SHARD_TARGET")
        && std::get<1>(selected_result->compiled)->model_sampled_ids) {
        return {nullptr, nullptr};
    }
    auto &graph_input = selected_result->input;
    auto wider_runtime_table_compatible = [](
                                              const std::optional<infinilm::runtime::Tensor> &target,
                                              const std::optional<infinilm::runtime::Tensor> &source) {
        // Ordinary paged attention has no V4 auxiliary tables. Accept
        // absent pairs but never replay a V4 graph with missing tables.
        if (!target || !source) {
            return !target && !source;
        }
        return target.value()->ndim() == 2 && source.value()->ndim() == 2
            && target.value()->size(0) == source.value()->size(0)
            && target.value()->size(1) >= source.value()->size(1)
            && target.value()->dtype() == source.value()->dtype();
    };
    const size_t compiled_block_per_req = graph_input.block_tables.value()->size(1);
    if ((!use_short_decode_graph && block_per_req > compiled_block_per_req)
        || graph_input.block_tables.value()->dtype()
               != runtime_block_tables->dtype()
        || graph_input.block_tables.value()->size(0) != batch_size
        || !required_tensors_compatible(graph_input.input_ids, input.input_ids)
        || !optional_tensors_compatible(
            graph_input.target_hidden_states, input.target_hidden_states)
        || !optional_tensors_compatible(
            graph_input.draft_logits_indices, input.draft_logits_indices)
        || !required_tensors_compatible(
            graph_input.position_ids, input.position_ids)
        || !required_tensors_compatible(
            graph_input.past_sequence_lengths,
            input.past_sequence_lengths)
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
            input.mamba_final_state_indices)
        || !wider_runtime_table_compatible(
            graph_input.ratio4_block_tables,
            input.ratio4_block_tables)
        || !wider_runtime_table_compatible(
            graph_input.ratio128_block_tables,
            input.ratio128_block_tables)
        || !wider_runtime_table_compatible(
            graph_input.state4_block_tables,
            input.state4_block_tables)
        || !wider_runtime_table_compatible(
            graph_input.state128_block_tables,
            input.state128_block_tables)) {
        // Validate every input before mutating storage shared by a graph.
        log_lookup("input_incompatible");
        return {nullptr, nullptr};
    }
    // Basic graph inputs always change on decode and must be refreshed.

    if (selected_result->host_sequence_lengths) {
        runtime_.assertOwnerThread();
        if (!is_cpu_contiguous_tensor(input.total_sequence_lengths,
                                      infinilm::runtime::DataType::kInt32, {batch_size})) {
            return {nullptr, nullptr};
        }
        const auto *lengths = reinterpret_cast<const int32_t *>(input.total_sequence_lengths.value()->data());
        std::copy_n(lengths, batch_size, selected_result->host_sequence_lengths->begin());
    }

    const bool direct_host_upload = runtime_.device().type() == infinilm::runtime::Device::Type::kAscend
                                 && graph_input.ratio4_block_tables && graph_input.ratio128_block_tables
                                 && graph_input.state4_block_tables && graph_input.state128_block_tables
                                 && !input.target_hidden_states
                                 && input.input_ids.value()->device().type() == infinilm::runtime::Device::Type::kCpu
                                 && std::getenv(input.sample_all_positions ? "INFINILM_DSV4_DIRECT_HOST_VERIFY"
                                                                           : "INFINILM_DSV4_DIRECT_HOST_DECODE")
                                        != nullptr;
    if (selected_result->exhaustive_indices && !direct_host_upload) {
        return {nullptr, nullptr};
    }
    // For a single page table, pad on the host and queue the seven metadata
    // tensors and the table together, avoiding a stream wait for every copy.
    const bool single_table = std::getenv("INFINILM_DSV4_BATCH_GRAPH_UPLOAD")
                           && !graph_input.mamba_init_state_indices && !graph_input.mamba_final_state_indices
                           && !use_short_decode_graph && !graph_input.target_hidden_states
                           && !graph_input.draft_logits_indices && !graph_input.ratio4_block_tables
                           && !graph_input.ratio128_block_tables && !graph_input.state4_block_tables
                           && !graph_input.state128_block_tables && !selected_result->exhaustive_indices
                           && runtime_block_tables->dtype() == infinilm::runtime::DataType::kInt32
                           && runtime_block_tables->size(0) == graph_input.block_tables.value()->size(0);
    bool uploaded = false;
    if (direct_host_upload || single_table) {
        VerifyStaging *staging = nullptr;
        if (std::getenv("INFINILM_DSV4_PINNED_VERIFY_INPUTS")) {
            if (!verify_input_staging_) {
                verify_input_staging_ = std::make_shared<VerifyStaging>(runtime_);
            }
            staging = verify_input_staging_.get();
        }
        uploaded = single_table
                     ? upload_host_graph_inputs<1>(runtime_, graph_input, input, staging, {})
                     : upload_host_graph_inputs(runtime_, graph_input, input, staging, selected_result->exhaustive_indices);
        if (single_table && uploaded) {
            static thread_local bool reported = false;
            if (!reported) {
                spdlog::info("Batched single-table graph upload active, pinned={}", staging != nullptr);
                reported = true;
            }
        }
        if (!uploaded && direct_host_upload) {
            log_lookup("unsupported_host_graph_layout");
            return {nullptr, nullptr};
        }
    }
    if (!uploaded) {
        copy_paged_graph_inputs(runtime_, [&] {
            graph_input.input_ids.value()->copy_from(runtime_, input.input_ids.value(), /*async=*/true);
            if (graph_input.target_hidden_states) {
                graph_input.target_hidden_states.value()->copy_from(runtime_, input.target_hidden_states.value(), /*async=*/true);
            }
            if (graph_input.draft_logits_indices) {
                graph_input.draft_logits_indices.value()->copy_from(
                    runtime_, input.draft_logits_indices.value(), /*async=*/true);
            }
            graph_input.position_ids.value()->copy_from(runtime_, input.position_ids.value(), /*async=*/true);
            graph_input.past_sequence_lengths.value()->copy_from(
                runtime_, input.past_sequence_lengths.value(), /*async=*/true);
            graph_input.total_sequence_lengths.value()->copy_from(runtime_, input.total_sequence_lengths.value(), /*async=*/true);
            graph_input.input_offsets.value()->copy_from(runtime_, input.input_offsets.value(), /*async=*/true);
            graph_input.cu_seqlens.value()->copy_from(runtime_, input.cu_seqlens.value(), /*async=*/true);

            // Refresh the primary and DeepSeek V4 auxiliary block tables.
            {
                auto &graph_block_tables = graph_input.block_tables.value();
                if (use_short_decode_graph) {
                    runtime_.setDeviceMemoryAsync(graph_block_tables->data(), 0xFF,
                                                  graph_block_tables->nbytes(), runtime_.stream());
                    runtime_.memcpyH2D(
                        graph_block_tables->data(),
                        runtime_block_tables->data(),
                        required_pages * sizeof(int32_t),
                        true);
                } else if (graph_block_tables->data() != runtime_block_tables->data()
                           || graph_block_tables->strides() != runtime_block_tables->strides()) {
                    // Initialize only the active graph rows to -1, then overwrite the
                    // runtime logical region. Avoid clearing the full preallocated holder
                    // on every decode token.
                    runtime_.setDeviceMemoryAsync(graph_block_tables->data(), 0xFF,
                                                  graph_block_tables->nbytes(), runtime_.stream());
                    graph_block_tables->narrow({{1, 0, block_per_req}})
                        ->copy_from(runtime_, runtime_block_tables, /*async=*/true);
                }
            }
            auto copy_v4_block_table = [this](
                                           infinilm::runtime::Tensor &graph_table,
                                           const infinilm::runtime::Tensor &runtime_table) {
                if (graph_table->data() != runtime_table->data()
                    || graph_table->strides() != runtime_table->strides()) {
                    graph_table->narrow({{1, 0, runtime_table->size(1)}})
                        ->copy_from(runtime_, runtime_table, /*async=*/true);
                }
            };
            if (input.ratio4_block_tables) {
                copy_v4_block_table(
                    graph_input.ratio4_block_tables.value(), input.ratio4_block_tables.value());
            }
            if (input.ratio128_block_tables) {
                copy_v4_block_table(
                    graph_input.ratio128_block_tables.value(),
                    input.ratio128_block_tables.value());
            }
            if (input.state4_block_tables) {
                copy_v4_block_table(
                    graph_input.state4_block_tables.value(), input.state4_block_tables.value());
            }
            if (input.state128_block_tables) {
                copy_v4_block_table(
                    graph_input.state128_block_tables.value(),
                    input.state128_block_tables.value());
            }
            // All captured tables have been refreshed.
            graph_input.slot_mapping.value()->copy_from(runtime_, input.slot_mapping.value(), /*async=*/true);
            if (graph_input.mamba_init_state_indices && input.mamba_init_state_indices) {
                graph_input.mamba_init_state_indices.value()->copy_from(
                    runtime_, input.mamba_init_state_indices.value(), /*async=*/true);
            }
            if (graph_input.mamba_final_state_indices && input.mamba_final_state_indices) {
                graph_input.mamba_final_state_indices.value()->copy_from(
                    runtime_, input.mamba_final_state_indices.value(), /*async=*/true);
            }
        });
    }

    {
        const auto replay_key_length = forward_context_.attn_metadata.first_total_sequence_length.value_or(
            paged_config->block_size() * paged_config->num_blocks());
        if (selected_result->packed_qli && selected_result->packed_qli->refresh) {
            selected_result->packed_qli->refresh(forward_context_.attn_metadata.max_sequence_length);
        }
        // Packed verification has its own schedule above. The V4 draft
        // layer has no compressed attention and consumes no QLI metadata.
        if (!selected_result->packed_qli && !input.target_hidden_states) {
            for (auto &[layer, state] : forward_context_.deepseek_v4_qli_metadata) {
                if (layer != global_state::kDeepseekV4PackedVerifyQliKey && state && state->refresh) {
                    state->refresh(replay_key_length);
                }
            }
        }
        const auto replay_past_length = forward_context_.attn_metadata.first_past_sequence_length.value_or(0);
        const auto replay_tokens = input.input_ids.value()->numel();
        for (auto &[key, state] : forward_context_.deepseek_v4_rope) {
            if (key.second == replay_tokens && state && state->refresh && !state->device_gathered) {
                state->refresh(replay_past_length);
            }
        }
    }
    auto graph = std::get<0>(selected_result->compiled);
    const auto &compiled_output = std::get<1>(selected_result->compiled);
    auto shared_output = resume_output(*compiled_output);
    if (captured_inputs) {
        *captured_inputs = graph_input;
    }

    log_lookup("success");
    return std::make_tuple(graph, shared_output);
}

} // namespace infinilm::engine
