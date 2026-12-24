#include "infer_engine.hpp"
#include "../cache/kv_cache.hpp"
#include "../config/config_factory.hpp"
#include "../weights/weights.hpp"
#include "runtime/runtime.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <unordered_set>
#include <utility>

namespace infinilm::engine {
namespace {

// Checked value issuer only: no identities/leases/requests stored globally.
// Unique across live engines/resets in this native process; never wraps.
std::uint64_t issue_nsa_pool_epoch() {
    static std::atomic<std::uint64_t> next{1};
    auto value = next.load(std::memory_order_relaxed);
    for (;;) {
        if (value == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("NSA native pool epoch exhausted");
        }
        if (next.compare_exchange_weak(value, value + 1, std::memory_order_relaxed)) {
            return value;
        }
    }
}

std::string weight_key_error(const char *kind, std::vector<std::string> keys) {
    std::sort(keys.begin(), keys.end());
    std::string result = std::string(kind) + " key(s) in state_dict: ";
    for (size_t i = 0; i < keys.size(); ++i) {
        if (i) {
            result += ", ";
        }
        result += '"' + keys[i] + '"';
    }
    return result;
}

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

void validate_projected_media_input(
    const InferEngine::Input &input,
    infinilm::runtime::Device expected_device,
    bool check_device_index,
    const cache::CacheConfig *cache_config) {
    const bool has_features = input.projected_media_features.has_value();
    const bool has_positions = input.projected_media_positions.has_value();
    if (!has_features && !has_positions) {
        return;
    }
    if (!has_features || !has_positions
        || input.projected_media_features->size() != input.projected_media_positions->size()) {
        throw std::invalid_argument(
            "projected_media_features and projected_media_positions must be provided together with matching lengths");
    }
    if (!input.input_ids.has_value() || !input.input_ids.value()
        || input.input_ids.value()->ndim() != 2) {
        throw std::invalid_argument(
            "projected_media_features requires 2D input_ids for the current input");
    }
    const size_t batch_rows = input.input_ids.value()->size(0);
    const size_t seq_len = input.input_ids.value()->size(1);

    if (const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
        static_config != nullptr && input.total_sequence_lengths.has_value()) {
        const size_t max_cache_len = static_config->max_cache_len();
        if (max_cache_len > 0 && max_cache_len != std::numeric_limits<size_t>::max()) {
            auto cpu_totals = input.total_sequence_lengths.value();
            if (cpu_totals->device().type() != infinilm::runtime::Device::Type::kCpu) {
                cpu_totals = cpu_totals->to(
                    infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
            }
            if (cpu_totals->dtype() != infinilm::runtime::DataType::kInt32
                || cpu_totals->ndim() != 1) {
                throw std::invalid_argument(
                    "total_sequence_lengths must be a 1D int32 tensor for static cache validation");
            }
            const auto *totals = reinterpret_cast<const int32_t *>(cpu_totals->data());
            for (size_t i = 0; i < cpu_totals->size(0); ++i) {
                if (totals[i] < 0 || static_cast<size_t>(totals[i]) > max_cache_len) {
                    throw std::invalid_argument(
                        "projected media input exceeds static cache capacity");
                }
            }
        }
    }

    struct Span {
        size_t row;
        size_t start;
        size_t end;
    };
    std::vector<Span> spans;
    spans.reserve(input.projected_media_features->size());

    for (size_t i = 0; i < input.projected_media_features->size(); ++i) {
        const auto &feat = input.projected_media_features->at(i);
        if (!feat || feat->ndim() != 2 || feat->size(0) == 0) {
            throw std::invalid_argument(
                "each projected media feature block must be a non-empty 2D tensor");
        }
        const bool device_mismatch = check_device_index
                                       ? (feat->device() != expected_device)
                                       : (feat->device().type() != expected_device.type());
        if (device_mismatch) {
            throw std::invalid_argument(
                "projected_media_features must be on the same device as the engine");
        }
        const auto [row, start] = input.projected_media_positions->at(i);
        const size_t block_len = feat->size(0);
        if (row < 0 || start < 0
            || static_cast<size_t>(row) >= batch_rows
            || static_cast<size_t>(start) >= seq_len
            || block_len > seq_len - static_cast<size_t>(start)) {
            throw std::invalid_argument(
                "projected media block lies outside the current input sequence");
        }
        spans.push_back({static_cast<size_t>(row), static_cast<size_t>(start),
                         static_cast<size_t>(start) + block_len});
    }

    std::sort(spans.begin(), spans.end(), [](const Span &a, const Span &b) {
        return std::tie(a.row, a.start, a.end) < std::tie(b.row, b.start, b.end);
    });
    for (size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].row == spans[i - 1].row && spans[i].start < spans[i - 1].end) {
            throw std::invalid_argument(
                "projected media blocks must not overlap within the same row");
        }
    }
}

} // namespace

//------------------------------------------------------
// Constructor
//------------------------------------------------------
InferEngine::InferEngine(
    const std::string &config_str,
    const distributed::DistConfig &distributed_config,
    infinilm::runtime::Device::Type device_type,
    const cache::CacheConfig *cache_config,
    bool enable_graph_compiling,
    backends::AttentionBackend attention_backend,
    std::optional<infinilm::runtime::DataType> kv_cache_dtype,
    bool use_mla,
    const std::string &weight_load_mode,
    bool pre_transpose)
    : communication_group_(distributed_config, device_type),
      attention_backend_(attention_backend),
      weight_load_mode_(weight_load_mode),
      use_mla_(use_mla) {
    if (weight_load_mode_ != "async" && weight_load_mode_ != "sync") {
        throw std::invalid_argument("weight_load_mode must be either 'async' or 'sync'");
    }
    if (attention_backend_ == backends::AttentionBackend::FLASH_ATTN) {
        const auto *paged_cache_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
        if (paged_cache_config == nullptr) {
            throw std::invalid_argument(
                "flash-attn requires a paged KV cache configuration");
        }
        if (paged_cache_config->num_blocks() == 0) {
            throw std::invalid_argument(
                "flash-attn requires at least one paged KV cache block");
        }
        if (paged_cache_config->block_size() == 0) {
            throw std::invalid_argument("flash-attn requires a nonzero paged KV cache block size");
        }
    }
    if (cache_config != nullptr) {
        cache_config_ = cache_config->unique_copy();
    }

    // Load model config if model_path is provided, model_path must be valid, and config.json exists
    this->model_config_ = infinilm::config::ConfigFactory::createConfig(config_str);
    auto infinilm_config = std::make_shared<infinilm::global_state::InfinilmConfig>(
        attention_backend,
        this->model_config_,
        use_mla,
        distributed_config.moe_ep_backend,
        distributed_config.moe_ep_size,
        pre_transpose);

    // Only support offline int8 kv cache quantization in this version
    if (kv_cache_dtype.has_value()) {
        this->model_config_->set_kv_quant_scheme(kv_cache_dtype.value());
    }
    if (model_config_->get<std::string>("model_type") == "videonsa"
        && dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config_.get()) != nullptr) {
        nsa_pool_epoch_ = issue_nsa_pool_epoch();
    }
    // Create one RankWorker per rank
    int local_tp_size = communication_group_.tp_size();
    barrier_ = std::make_unique<RankBarrier>((size_t)local_tp_size);
    workers_.reserve(local_tp_size);
    try {
        for (int r = 0; r < local_tp_size; ++r) {
            workers_.emplace_back(std::make_unique<RankWorker>(
                infinilm_config,
                communication_group_.get_rank_info(r),
                cache_config_ != nullptr ? cache_config_.get() : nullptr,
                barrier_.get(),
                enable_graph_compiling,
                attention_backend_, nsa_pool_epoch_));
        }

        for (auto &worker : workers_) {
            worker->wait_for_init();
        }
    } catch (...) {
        const auto error = std::current_exception();
        for (auto &worker : workers_) {
            worker->request_stop();
        }
        barrier_->abort(error);
        for (auto &worker : workers_) {
            worker->join();
        }
        std::rethrow_exception(error);
    }
    // Graphs must be compiled after weights are loaded and post-processed.
    // Quantized models may replace their linear implementations during
    // process_weights_after_loading(), so compiling here would capture stale
    // fallback operators.
}

//------------------------------------------------------
// load_param
//------------------------------------------------------
void InferEngine::load_param(const std::string &name, const infinilm::runtime::Tensor &param) {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (weight_state_ != WeightState::Loading) {
        throw std::logic_error("weights can only be loaded while the engine is Loading");
    }
    weight_load_started_ = true;
    try {
        if (loaded_weight_keys_.count(name)) {
            throw std::runtime_error(weight_key_error("Duplicate", {name}));
        }
        for (auto &worker : workers_) {
            worker->load_param(name, param);
        }
        loaded_weight_keys_.insert(name);
    } catch (...) {
        weight_state_ = WeightState::Failed;
        throw;
    }
}

void InferEngine::load_params(const std::unordered_map<std::string, infinilm::runtime::Tensor> &params, bool strict) {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (weight_state_ != WeightState::Loading) {
        throw std::logic_error("weights can only be loaded while the engine is Loading");
    }
    if (!params.empty()) {
        weight_load_started_ = true;
    }
    try {
        std::vector<std::string> duplicates;
        for (const auto &[key, _] : params) {
            if (loaded_weight_keys_.count(key)) {
                duplicates.push_back(key);
            }
        }
        if (!duplicates.empty()) {
            throw std::runtime_error(weight_key_error("Duplicate", std::move(duplicates)));
        }
        if (workers_.size() <= 1 || weight_load_mode_ == "sync") {
            for (auto &worker : workers_) {
                worker->load_params(params, strict);
            }
        } else {
            std::vector<std::future<void>> futures;
            futures.reserve(workers_.size());
            for (auto &worker : workers_) {
                futures.emplace_back(std::async(std::launch::async, [worker_ptr = worker.get(), &params, strict] {
                    worker_ptr->load_params(params, strict);
                }));
            }
            for (auto &future : futures) {
                future.get();
            }
        }
        for (const auto &[key, _] : params) {
            loaded_weight_keys_.insert(key);
        }
    } catch (...) {
        weight_state_ = WeightState::Failed;
        throw;
    }
}

//------------------------------------------------------
// load_param
//------------------------------------------------------
void InferEngine::process_weights_after_loading() {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (weight_state_ != WeightState::Loading) {
        throw std::logic_error("weights can only be finalized once from Loading");
    }
    weight_state_ = WeightState::Finalizing;
    try {
        const auto expected_keys = state_dict_keys();
        const std::unordered_set<std::string> expected(expected_keys.begin(), expected_keys.end());
        std::vector<std::string> missing;
        std::vector<std::string> unexpected;
        std::unordered_set<std::string> required;
        for (auto &worker : workers_) {
            for (const auto &key : worker->state_required_keys()) {
                required.insert(key);
            }
        }
        for (const auto &key : required) {
            if (!loaded_weight_keys_.count(key)) {
                missing.push_back(key);
            }
        }
        for (const auto &key : loaded_weight_keys_) {
            if (!expected.count(key)) {
                unexpected.push_back(key);
            }
        }
        if (!missing.empty() || !unexpected.empty()) {
            std::string message = "Error(s) in loading state_dict";
            if (!unexpected.empty()) {
                message += "\n" + weight_key_error("Unexpected", std::move(unexpected));
            }
            if (!missing.empty()) {
                message += "\n" + weight_key_error("Missing", std::move(missing));
            }
            throw std::runtime_error(message);
        }
        const auto scheme = model_config_->get_quant_scheme();
        if (scheme == infinilm::quantization::QuantScheme::AWQ_W4A16 || scheme == infinilm::quantization::QuantScheme::GPTQ_W4A16) {
            // Every worker rejects unsupported/mixed coverage before ANY stage.
            for (auto &worker : workers_) {
                worker->validate_w4_weights();
            }
            for (auto &worker : workers_) {
                worker->prepare_w4_weights();
            }
            // All prepare calls acknowledge successful owner sync/trim/seal.
            for (auto &worker : workers_) {
                worker->commit_w4_weights();
            }
        } else {
            for (auto &worker : workers_) {
                worker->process_weights_after_loading();
            }
        }
        compile_workers();
        weight_state_ = WeightState::Ready;
    } catch (...) {
        weight_state_ = WeightState::Failed;
        throw;
    }
}

//------------------------------------------------------
// state_dict
//------------------------------------------------------
std::vector<std::unordered_map<std::string, infinilm::weights::Weight>> InferEngine::state_dict() {
    std::vector<std::unordered_map<std::string, infinilm::weights::Weight>> results;
    if (0 == workers_.size()) {
        throw std::runtime_error(" Model object not found. ");
    }

    for (auto &worker : workers_) {
        results.push_back(worker->state_dict());
    }
    return results;
}

std::vector<std::string> InferEngine::state_dict_keys() {
    if (0 == workers_.size()) {
        throw std::runtime_error(" Model object not found. ");
    }
    std::vector<std::string> ordered_keys;
    std::unordered_set<std::string> seen_keys;
    for (auto &worker : workers_) {
        for (const auto &key : worker->state_dict_keys()) {
            // Preserve first-seen worker order while removing duplicate TP keys.
            if (seen_keys.emplace(key).second) {
                ordered_keys.push_back(key);
            }
        }
    }
    return ordered_keys;
}

//------------------------------------------------------
// forward
//------------------------------------------------------
infinilm::InfinilmModel::Input
InferEngine::Input::to_model_input(
    infinilm::runtime::Device device,
    ForwardContext &forward_context,
    bool snapshot_static_sequence_lengths,
    bool preserve_target_hidden_device,
    size_t logical_kv_upper_bound,
    std::shared_ptr<const nsa::Proof> nsa_owner) const {

    forward_context.nsa_owner = std::move(nsa_owner);
    auto &runtime = forward_context.require_runtime();
    if (device.type() != infinilm::runtime::Device::Type::kCpu && runtime.device() != device) {
        throw std::invalid_argument("input transfer Runtime and target device differ");
    }
    auto to_device = [&](const std::optional<infinilm::runtime::Tensor> &t)
        -> std::optional<infinilm::runtime::Tensor> {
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
    input.diffusion_preview = diffusion_preview;
    input.diffusion_expert_budget = diffusion_expert_budget;
    input.audio_features = to_device_vec(audio_features);
    input.audio_positions = audio_positions;
    if (projected_media_features.has_value() || projected_media_positions.has_value()) {
        if (!projected_media_features.has_value() || !projected_media_positions.has_value()
            || projected_media_features->size() != projected_media_positions->size()) {
            throw std::invalid_argument(
                "projected_media_features and projected_media_positions must be provided together with matching lengths");
        }
        for (const auto &feat : *projected_media_features) {
            if (!feat || feat->device() != device) {
                throw std::invalid_argument(
                    "projected_media_features must be on the same device as the model worker");
            }
        }
        input.projected_media_features = projected_media_features;
        input.projected_media_positions = projected_media_positions;
    }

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

InferEngine::Output InferEngine::forward(const InferEngine::Input &input) {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (weight_state_ == WeightState::Failed
        || weight_state_ == WeightState::Finalizing
        || (weight_state_ == WeightState::Loading && weight_load_started_)) {
        throw std::logic_error("cannot execute an incomplete or failed weight load");
    }
    if (input.audio_features || input.audio_positions) {
        const auto &config = model_config_->get_config_json();
        if (!config.contains("audio_config") || config.at("audio_config").is_null()) {
            throw std::invalid_argument("Audio inputs require a model checkpoint with audio_config");
        }
        if (!input.audio_features || !input.audio_positions || input.audio_features->empty()
            || input.audio_features->size() != input.audio_positions->size()
            || std::any_of(input.audio_features->begin(), input.audio_features->end(),
                           [](const auto &clip) { return !clip; })) {
            throw std::invalid_argument("Audio inputs require one nonnull clip per (row, start, end) token span");
        }
    }
    if (input.random_values.has_value()) {
        if (input.sample_all_positions || !input.input_offsets.has_value()
            || input.input_offsets.value()->ndim() != 1
            || input.input_offsets.value()->size(0) < 2
            || input.random_values->size() != input.input_offsets.value()->size(0) - 1) {
            throw std::invalid_argument(
                "random_values requires one value per request and last-token sampling");
        }
        for (float value : *input.random_values) {
            if (!std::isfinite(value) || value < 0.0f || value >= 1.0f) {
                throw std::invalid_argument("random_values must be finite values in [0, 1)");
            }
        }
    }
    if (input.sampling_rows.has_value()) {
        if (input.sample_all_positions || !input.input_offsets.has_value()
            || input.input_offsets.value()->ndim() != 1
            || input.input_offsets.value()->size(0) < 2
            || input.sampling_rows->size() != input.input_offsets.value()->size(0) - 1) {
            throw std::invalid_argument(
                "sampling_rows requires one value per request and last-token sampling");
        }
        for (const auto &[temperature, top_p, top_k] : *input.sampling_rows) {
            if (!std::isfinite(temperature) || temperature < 0.0f
                || !std::isfinite(top_p) || top_p < 0.0f || top_p > 1.0f
                || top_k <= 0) {
                throw std::invalid_argument("sampling_rows contains invalid parameters");
            }
        }
    }
    if (input.projected_media_features.has_value() || input.projected_media_positions.has_value()) {
        validate_projected_media_input(
            input,
            communication_group_.get_rank_info(0).device,
            workers_.size() == 1,
            cache_config_.get());
    }
    // Trigger each worker to run inference
    for (auto &worker : workers_) {
        worker->run(input);
    }
    // Wait for all workers
    for (auto &worker : workers_) {
        worker->wait();
    }

    auto output = workers_[0]->get_output();
    // Completed worker output remains a mutable borrowed view, not a snapshot.
    const auto completed_view = [](infinilm::runtime::Tensor tensor) {
        if (!tensor) {
            return tensor;
        }
        return infinilm::runtime::Tensor::strided_from_blob(
            tensor->data(), tensor->shape(), tensor->strides(),
            tensor->dtype(), tensor->device(), tensor->shared_from_this());
    };
    output.output_ids = completed_view(output.output_ids);
    output.logits = completed_view(output.logits);
    output.hidden_states = completed_view(output.hidden_states);
    return output;
}

void InferEngine::compile() {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (nsa_pool_epoch_) {
        throw std::invalid_argument("NSA owner slice excludes COMPILE before state mutation");
    }
    if (weight_state_ == WeightState::Loading) {
        return;
    }
    if (weight_state_ != WeightState::Ready) {
        throw std::logic_error("cannot compile an incomplete or failed weight load");
    }
    try {
        compile_workers();
    } catch (...) {
        weight_state_ = WeightState::Failed;
        throw;
    }
}

void InferEngine::compile_workers() {
    if (nsa_pool_epoch_) {
        return; // weight finalization/reset must not enter COMPILE
    }
    for (auto &worker : workers_) {
        worker->compile();
    }
    // Wait for all workers
    for (auto &worker : workers_) {
        worker->wait();
    }
}

//------------------------------------------------------
// Destructor
//------------------------------------------------------
InferEngine::~InferEngine() {
    // Close all workers
    for (auto &worker : workers_) {
        worker->request_stop();
    }
    if (barrier_ != nullptr) {
        barrier_->abort(nullptr);
    }
    for (auto &worker : workers_) {
        worker->join();
    }
    // Workers retain models and recorded calls that can refer to communicators.
    // Destroy them while communication_group_ is still alive; member destruction
    // alone would run in the opposite order of these declarations.
    workers_.clear();
}

const distributed::DistConfig &InferEngine::get_dist_config() const {
    return communication_group_.get_dist_config();
}

std::unique_ptr<cache::CacheConfig> InferEngine::get_cache_config() const {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    return cache_config_ ? cache_config_->unique_copy() : nullptr;
}

//------------------------------------------------------
// reset_cache (overloaded with CacheConfig)
//------------------------------------------------------
void InferEngine::reset_cache(const cache::CacheConfig *new_config) {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (new_config == nullptr) {
        throw std::invalid_argument("reset_cache requires a cache configuration");
    }
    if (weight_state_ != WeightState::Loading
        && weight_state_ != WeightState::Ready) {
        throw std::logic_error("cannot reset cache during an incomplete or failed weight load");
    }
    if (nsa_pool_epoch_) {
        const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(new_config);
        if (!paged || !paged->block_size() || paged->block_size() % 64 || !paged->num_blocks()
            || paged->block_size() > 2147483647u || paged->num_blocks() > 2147483647u
            || (attention_backend_ == backends::AttentionBackend::FLASH_ATTN && paged->block_size() % 256)) {
            throw std::invalid_argument("NSA reset requires supported paged geometry before owner mutation");
        }
    }
    const auto replacement_epoch = nsa_pool_epoch_ ? issue_nsa_pool_epoch() : 0;
    try {
        for (auto &worker : workers_) {
            worker->reset_cache(new_config, replacement_epoch);
        }
        for (auto &worker : workers_) {
            worker->wait();
        }
        cache_config_ = new_config->unique_copy();
        nsa_pool_epoch_ = replacement_epoch; // publish only after all workers succeeded
        if (weight_state_ == WeightState::Loading) {
            return;
        }
        compile_workers();
    } catch (...) {
        weight_state_ = WeightState::Failed;
        throw;
    }
}

std::uint64_t InferEngine::get_nsa_pool_epoch() {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (!nsa_pool_epoch_ || workers_.empty() || weight_state_ == WeightState::Failed) {
        throw std::logic_error("NSA pool query requires a live VideoNSA engine");
    }
    for (const auto &worker : workers_) {
        if (worker->get_nsa_pool_epoch() != nsa_pool_epoch_) {
            throw std::logic_error("NSA engine/worker pool epoch mismatch");
        }
    }
    return nsa_pool_epoch_;
}

std::vector<std::vector<infinilm::runtime::Tensor>> InferEngine::get_kv_cache() {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (nsa_pool_epoch_) {
        throw std::invalid_argument("NSA borrowed KV writers are outside owner slice");
    }
    std::vector<std::vector<infinilm::runtime::Tensor>> kv_cache_list;
    if (workers_.empty()) {
        throw std::runtime_error("InferEngine::get_cache_vec: no workers");
    }

    kv_cache_list.reserve(workers_.size());
    for (auto &worker : workers_) {
        kv_cache_list.push_back(std::move(worker->get_kv_cache()));
    }

    for (auto &worker : workers_) {
        worker->wait();
    }

    return kv_cache_list;
}

void InferEngine::copy_mamba_state(size_t src_row, size_t dst_row) {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    // Fan out to every rank: TP shards the state heads, so each rank must
    // copy the same row pair on its own device.
    for (auto &worker : workers_) {
        worker->copy_mamba_state(src_row, dst_row);
    }
    for (auto &worker : workers_) {
        worker->wait();
    }
}

} // namespace infinilm::engine
