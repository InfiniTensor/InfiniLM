#include "model_engine.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../weights/weights.hpp"
#include "execution_ticket.hpp"
#include "runtime/runtime.hpp"
#include "sparse/dispatch.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace infinilm::v2::engine {
using namespace ::infinilm::engine;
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

std::vector<int64_t> read_ids(const runtime::Tensor &ids, size_t rows) {
    if (!ids || ids->device().type() != runtime::Device::Type::kCpu || ids->dtype() != runtime::DataType::kInt64 || ids->numel() != rows) {
        throw std::logic_error("invalid V2 completion");
    }
    auto *data = reinterpret_cast<const int64_t *>(ids->data());
    return {data, data + rows};
}

// CommunicationGroup already bootstraps a second, node-major world. Only
// the transport sees these topology fields; no layer or KV pool is staged.
distributed::DistConfig bootstrap_layout(distributed::DistConfig layout, const NodeConfig &nodes) {
    if (nodes.count > 1) {
        layout.pp_size = static_cast<int>(nodes.count);
        layout.pp_stage = static_cast<int>(nodes.rank);
        layout.master_addr = nodes.address;
        layout.master_port = nodes.port;
    }
    return layout;
}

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

} // namespace

//------------------------------------------------------
// Constructor
//------------------------------------------------------
ThreadRankGroup::ThreadRankGroup(
    std::shared_ptr<config::ModelConfig> model_config,
    const distributed::DistConfig &distributed_config,
    infinilm::runtime::Device::Type device_type,
    const cache::CacheConfig *cache_config,
    bool enable_graph_compiling,
    backends::AttentionBackend attention_backend,
    std::optional<infinilm::runtime::DataType> kv_cache_dtype,
    bool use_mla,
    const std::string &weight_load_mode,
    bool pre_transpose, GraphCaptureOptions graphs, size_t dp_size, bool grouped_experts, const NodeConfig &nodes)
    : communication_group_(bootstrap_layout(distributed_config, nodes), device_type),
      model_config_(std::move(model_config)),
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

    auto infinilm_config = std::make_shared<infinilm::global_state::InfinilmConfig>(
        attention_backend,
        this->model_config_,
        use_mla,
        // Only the sparse blocks see EP. The model factory and KV cache use attention TP.
        "disabled", 1,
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
    if (!dp_size || local_tp_size % dp_size) {
        throw std::invalid_argument("attention DP must divide the number of devices");
    }
    const size_t tp = local_tp_size / dp_size;
    const auto &devices = distributed_config.tp_device_ids;
    const bool replicas = dp_size > 1 || nodes.count > 1;
    if (nodes.count > 1 && enable_graph_compiling) {
        // Bootstrap sequentially on the same rendezvous endpoint. Captured
        // network collectives must not share the eager EP submission queue.
        graph_expert_group_ = std::make_unique<distributed::CommunicationGroup>(
            bootstrap_layout(distributed_config, nodes), device_type);
    }
    if (replicas) {
        for (size_t dp = 0; dp < dp_size; ++dp) {
            auto first = devices.begin() + dp * tp;
            distributed::DistConfig group(std::vector<int>(first, first + tp));
            attention_groups_.push_back(std::make_unique<distributed::CommunicationGroup>(group, device_type));
        }
        spdlog::info("V2 parallel groups: attention TP={} DP={}, expert EP={} ({}) exchange={}", tp, nodes.count * dp_size, nodes.count * local_tp_size, distributed_config.moe_ep_backend, model_config_->get_or<std::string>("v2_dp_comm_strategy", "gather"));
    }
    barrier_ = std::make_unique<RankBarrier>((size_t)local_tp_size);
    workers_.reserve(local_tp_size);
    try {
        for (int r = 0; r < local_tp_size; ++r) {
            auto world = communication_group_.get_rank_info(r);
            if (nodes.count > 1) {
                world.tp_size = world.world_size;
                world.tp_rank = world.world_rank;
                world.comm = world.world_comm;
                world.pp_size = 1;
                world.pp_stage = 0;
            }
            std::optional<ExpertParallel> experts;
            if (distributed_config.moe_ep_size > 1) {
                const bool sparse_prefill = distributed_config.moe_ep_backend == "sparse-prefill";
                const bool sparse = sparse_prefill || distributed_config.moe_ep_backend == "sparse";
                auto placement = layers::moe::make_ep_config(sparse ? "local_allreduce" : distributed_config.moe_ep_backend,
                                                             distributed_config.moe_ep_size, world.tp_size, world.tp_rank);
                experts.emplace(ExpertParallel{world, placement, nodes.rank * dp_size + r / tp, tp, model_config_->get<size_t>("hidden_size"), model_config_->get_dtype(), {}, {}, {}});
                if (model_config_->get_or<std::string>("v2_dp_comm_strategy", "gather") == "sum-len") {
                    experts->exchange = ExpertParallel::Exchange::SumLen;
                }
                if (graph_expert_group_) {
                    experts->graph_comm = graph_expert_group_->get_rank_info(r).world_comm;
                }
                if (sparse) {
                    experts->sparse_prefill_only = sparse_prefill;
                    experts->sparse = std::make_shared<SparseDispatch>(
                        barrier_.get(), attention_groups_.at(r / tp)->get_rank_info(r % tp).comm,
                        model_config_->get<size_t>("num_experts") / world.tp_size,
                        model_config_->get<size_t>("num_experts_per_tok"), experts->hidden_size,
                        model_config_->get<size_t>("moe_intermediate_size"), model_config_->get_or<size_t>("moe_align_block_size", 16), grouped_experts);
                }
            }
            workers_.emplace_back(std::make_unique<RankWorker>(
                infinilm_config,
                replicas ? attention_groups_[r / tp]->get_rank_info(r % tp) : world,
                cache_config_ != nullptr ? cache_config_.get() : nullptr,
                barrier_.get(),
                enable_graph_compiling,
                attention_backend_, nsa_pool_epoch_, graphs, std::move(experts)));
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
void ThreadRankGroup::load_param(const std::string &name, const infinilm::runtime::Tensor &param) {
    if (get_dist_config().moe_ep_size > 1) {
        return load_params({{name, param}}, true);
    }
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

void ThreadRankGroup::load_params(const std::unordered_map<std::string, infinilm::runtime::Tensor> &params, bool strict) {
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
        if (get_dist_config().moe_ep_size > 1) {
            // Non-owners omit the parameter entirely. Validate against the union
            // before per-rank loading; finalization still checks exact coverage.
            if (strict) {
                const auto keys = state_dict_keys();
                const std::unordered_set<std::string> expected(keys.begin(), keys.end());
                for (const auto &[key, _] : params) {
                    if (!expected.count(key)) {
                        throw std::runtime_error("Unexpected EP parameter: " + key);
                    }
                }
            }
            strict = false;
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
void ThreadRankGroup::process_weights_after_loading() {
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
        finalize_cache_before_compile();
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
std::vector<std::unordered_map<std::string, infinilm::weights::Weight>> ThreadRankGroup::state_dict() {
    std::vector<std::unordered_map<std::string, infinilm::weights::Weight>> results;
    if (0 == workers_.size()) {
        throw std::runtime_error(" Model object not found. ");
    }

    for (auto &worker : workers_) {
        results.push_back(worker->state_dict());
    }
    return results;
}

std::vector<std::string> ThreadRankGroup::state_dict_keys() {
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
    v2::RankTicket::Fields fields{&input_ids, &position_ids, &past_sequence_lengths, &total_sequence_lengths, &input_offsets, &cu_seqlens, &block_tables, &slot_mapping};
    std::array<runtime::Tensor, 8> staged;
    if (v2_ticket) {
        staged = v2_ticket->ranks.at(tp_rank).stage(runtime, fields, previous_ids, v2_ticket->source_rows, v2_ticket->source_table);
    }
    auto to_device = [&](const std::optional<infinilm::runtime::Tensor> &t)
        -> std::optional<infinilm::runtime::Tensor> {
        if (v2_ticket) {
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

ThreadRankGroup::Input ThreadRankGroup::materialize(StepPlan plan) {
    Input input;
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

Submission ThreadRankGroup::submit(StepPlan plan) {
    Submission submitted;
    submitted.handle = ring_.submit(plan, [&](Slot &slot) {
        const bool async = plan.asynchronous;
        slot.rows = plan.total_lengths.size();
        if (async) {
            if (!slot.ticket) {
                slot.ticket = std::make_shared<ExecutionTicket>(workers_.size());
            }
            slot.ticket->source_rows = std::move(plan.source_rows);
        }
        auto input = materialize(std::move(plan));
        if (async) {
            input.v2_ticket = slot.ticket;
            slot.ticket->source_table = input.block_tables.value();
        }
        slot.ids = forward(input).output_ids;
        if (async) {
            auto &first = slot.ticket->ranks.front();
            submitted.full_graph = first.full_graph;
            submitted.piecewise_graph = first.piecewise_graph;
            submitted.padded_prefill_graph = first.padded_prefill_graph;
            for (auto &rank : slot.ticket->ranks) {
                submitted.table_hits += rank.reused_table;
                submitted.upload_bytes += rank.upload_bytes;
            }
        }
    });
    return submitted;
}

std::vector<int64_t> ThreadRankGroup::collect(ExecutionHandle handle) {
    return ring_.collect(handle, [](Slot &slot) {
        if (slot.ticket) {
            slot.ticket->wait();
        }
        auto result = read_ids(slot.ids, slot.rows);
        slot.ids.reset();
        return result;
    });
}

ThreadRankGroup::Output ThreadRankGroup::forward(const ThreadRankGroup::Input &input) {
    if (!attention_groups_.empty()) {
        throw std::logic_error("DP attention requires a coordinated replica batch");
    }
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (weight_state_ == WeightState::Failed
        || weight_state_ == WeightState::Finalizing
        || (weight_state_ == WeightState::Loading && weight_load_started_)) {
        throw std::logic_error("cannot execute an incomplete or failed weight load");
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

void ThreadRankGroup::compile() {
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

void ThreadRankGroup::compile_workers() {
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
ThreadRankGroup::~ThreadRankGroup() {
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

const distributed::DistConfig &ThreadRankGroup::get_dist_config() const {
    return communication_group_.get_dist_config();
}

std::unique_ptr<cache::CacheConfig> ThreadRankGroup::get_cache_config() const {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    return cache_config_ ? cache_config_->unique_copy() : nullptr;
}

//------------------------------------------------------
// reset_cache (overloaded with CacheConfig)
//------------------------------------------------------
void ThreadRankGroup::reset_cache(const cache::CacheConfig *new_config) {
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

std::uint64_t ThreadRankGroup::get_nsa_pool_epoch() {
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

std::vector<std::vector<infinilm::runtime::Tensor>> ThreadRankGroup::get_kv_cache() {
    std::lock_guard<std::mutex> submission_lock(submission_mutex_);
    if (nsa_pool_epoch_) {
        throw std::invalid_argument("NSA borrowed KV writers are outside owner slice");
    }
    std::vector<std::vector<infinilm::runtime::Tensor>> kv_cache_list;
    if (workers_.empty()) {
        throw std::runtime_error("ThreadRankGroup::get_cache_vec: no workers");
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

void ThreadRankGroup::configure_kv_budget(double fraction, size_t max_pages) {
    std::lock_guard<std::mutex> lock(submission_mutex_);
    const auto *bootstrap = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config_.get());
    if (!(fraction > 0 && fraction < 1) || !max_pages || max_pages >= INT32_MAX
        || weight_state_ != WeightState::Loading || weight_load_started_ || !bootstrap || bootstrap->num_blocks() != 1) {
        throw std::invalid_argument("V2 KV sizing requires a one-page bootstrap pool before loading and 0 < fraction < 1");
    }
    static_fraction_ = fraction;
    max_pages_ = max_pages;
}

void ThreadRankGroup::finalize_cache_before_compile() {
    if (!max_pages_) {
        return;
    }
    size_t pages = max_pages_;
    for (const auto &worker : workers_) {
        pages = std::min(pages, worker->kv_page_budget(static_fraction_));
    }
    if (!pages) {
        throw std::runtime_error("V2 KV budget cannot fit a page after weights and memory reserve");
    }
    const auto &bootstrap = static_cast<const cache::PagedKVCacheConfig &>(*cache_config_);
    auto cfg = std::make_unique<cache::PagedKVCacheConfig>(pages, bootstrap.block_size(), bootstrap.max_batch_size());
    for (auto &worker : workers_) {
        worker->reset_cache(cfg.get());
    }
    for (auto &worker : workers_) {
        worker->wait();
    }
    cache_config_ = std::move(cfg);
}
void ThreadRankGroup::check_start() const {
    std::lock_guard<std::mutex> lock(submission_mutex_);
    if (max_pages_ && weight_state_ != WeightState::Ready) {
        throw std::logic_error("V2 automatic KV sizing requires finalized model weights");
    }
}

ThreadRankGroup::ReplicaResults ThreadRankGroup::run_replicas(std::vector<StepPlan> plans) {
    std::lock_guard lock(submission_mutex_);
    if (weight_state_ != WeightState::Ready && (weight_state_ != WeightState::Loading || weight_load_started_)) {
        throw std::logic_error("cannot execute an incomplete or failed weight load");
    }
    const size_t dp = attention_groups_.size();
    const size_t tp = workers_.size() / dp;
    if (plans.size() != dp) {
        throw std::logic_error("invalid replica plan count");
    }
    std::vector<Input> inputs(dp);
    while (replica_tickets_.size() < dp) {
        replica_tickets_.push_back(std::make_shared<ExecutionTicket>(tp));
    }
    for (size_t i = 0; i < dp; ++i) {
        auto &input = inputs[i];
        input = materialize(std::move(plans[i]));
        input.v2_ticket = replica_tickets_[i];
        input.v2_ticket->source_table = input.block_tables.value_or(runtime::Tensor{});
    }
    for (size_t rank = 0; rank < workers_.size(); ++rank) {
        workers_[rank]->run(inputs[rank / tp]);
    }
    for (auto &worker : workers_) {
        worker->wait();
    }
    ReplicaResults outputs;
    outputs.ids.resize(dp);
    for (size_t i = 0; i < dp; ++i) {
        replica_tickets_[i]->wait();
        if (inputs[i].total_sequence_lengths) {
            outputs.ids[i] = read_ids(workers_[i * tp]->get_output().output_ids, inputs[i].total_sequence_lengths.value()->numel());
        }
    }
    outputs.full_graph = replica_tickets_.front()->ranks.front().full_graph;
    return outputs;
}

} // namespace infinilm::v2::engine
