#include "native_serving_engine.hpp"

#include "../runtime/device.hpp"
#include "../runtime/dtype.hpp"
#include "../runtime/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <spdlog/spdlog.h>

namespace infinilm::serving_v2 {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

template <typename T>
runtime::Tensor tensor_from_vector(
    const std::shared_ptr<void> &owner,
    std::vector<T> &values,
    runtime::Shape shape,
    runtime::DataType dtype) {
    return runtime::Tensor::from_blob(
        values.data(),
        shape,
        dtype,
        runtime::Device{runtime::Device::Type::kCpu},
        owner);
}

} // namespace

struct NativeServingEngine::Request {
    std::string request_id;
    std::vector<std::int64_t> prompt_token_ids;
    std::vector<std::int64_t> generated_token_ids;
    std::vector<std::int64_t> eos_token_ids;
    std::vector<std::int32_t> block_table;
    std::size_t max_new_tokens{0};
    float temperature{0.0f};
    float top_p{1.0f};
    int top_k{1};
    bool ignore_eos{false};
    bool prefilled{false};
    bool finished{false};
    std::atomic<bool> aborted{false};

    std::size_t total_length() const {
        return prompt_token_ids.size() + generated_token_ids.size();
    }
};

struct NativeServingEngine::BatchStorage {
    std::vector<std::int64_t> input_ids;
    std::vector<std::int64_t> position_ids;
    std::vector<std::int64_t> slot_mapping;
    std::vector<std::int32_t> past_lengths;
    std::vector<std::int32_t> total_lengths;
    std::vector<std::int32_t> input_offsets;
    std::vector<std::int32_t> cu_seqlens;
    std::vector<std::int32_t> block_tables;
};

struct NativeServingEngine::Batch {
    std::vector<std::shared_ptr<Request>> requests;
    std::size_t num_decode_requests{0};
    std::size_t input_token_count{0};

    bool empty() const { return requests.empty(); }
    bool has_prefill() const { return requests.size() != num_decode_requests; }
};

NativeServingEngine::NativeServingEngine(
    const std::string &config_str,
    const engine::distributed::DistConfig &distributed_config,
    runtime::Device::Type device_type,
    const cache::PagedKVCacheConfig *cache_config,
    bool enable_graph_compiling,
    backends::AttentionBackend attention_backend,
    std::optional<runtime::DataType> kv_cache_dtype,
    bool use_mla,
    const std::string &weight_load_mode,
    bool pre_transpose,
    std::size_t max_num_batched_tokens)
    : InferEngine(
        config_str,
        distributed_config,
        device_type,
        cache_config,
        enable_graph_compiling,
        attention_backend,
        kv_cache_dtype,
        use_mla,
        weight_load_mode,
        pre_transpose),
      num_blocks_(cache_config == nullptr ? 0 : cache_config->num_blocks()),
      block_size_(cache_config == nullptr ? 0 : cache_config->block_size()),
      max_batch_size_(cache_config == nullptr ? 0 : cache_config->max_batch_size()),
      max_num_batched_tokens_(max_num_batched_tokens) {
    if (cache_config == nullptr || num_blocks_ == 0 || block_size_ == 0 || max_batch_size_ == 0) {
        throw std::invalid_argument("NativeServingEngine requires a nonempty paged KV cache");
    }
    if (max_num_batched_tokens_ == 0) {
        throw std::invalid_argument("max_num_batched_tokens must be positive");
    }
    if (distributed_config.pp_size != 1) {
        throw std::invalid_argument("NativeServingEngine V2 does not support pipeline parallelism yet");
    }
    if (model_config_->get<std::size_t>("position_id_axes") != 1) {
        throw std::invalid_argument("NativeServingEngine V2 currently supports one-dimensional position IDs");
    }
    for (std::size_t block = 0; block < num_blocks_; ++block) {
        free_blocks_.push_back(static_cast<std::int32_t>(block));
    }
}

NativeServingEngine::~NativeServingEngine() {
    close();
}

void NativeServingEngine::start() {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    rethrow_failure_locked();
    if (scheduler_started_) {
        return;
    }
    stopping_ = false;
    scheduler_started_ = true;
    scheduler_start_time_ = Clock::now();
    previous_step_end_ = scheduler_start_time_;
    last_log_time_ = scheduler_start_time_;
    scheduler_thread_ = std::thread(&NativeServingEngine::scheduler_loop, this);
    spdlog::info(
        "Native scheduler V2 started: max_batch_size={}, max_batched_tokens={}, "
        "paged_blocks={}, block_size={}",
        max_batch_size_,
        max_num_batched_tokens_,
        num_blocks_,
        block_size_);
}

void NativeServingEngine::close() {
    {
        std::lock_guard<std::mutex> lock(scheduler_mutex_);
        if (!scheduler_started_) {
            return;
        }
        stopping_ = true;
    }
    scheduler_cv_.notify_all();
    event_cv_.notify_all();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    scheduler_started_ = false;
}

void NativeServingEngine::submit(
    std::string request_id,
    std::vector<std::int64_t> prompt_token_ids,
    std::size_t max_new_tokens,
    std::vector<std::int64_t> eos_token_ids,
    bool ignore_eos,
    float temperature,
    float top_p,
    int top_k) {
    if (request_id.empty() || prompt_token_ids.empty()) {
        throw std::invalid_argument("request_id and prompt_token_ids must be nonempty");
    }
    if (max_new_tokens == 0 || prompt_token_ids.size() > max_num_batched_tokens_) {
        throw std::invalid_argument("request token limits exceed the V2 scheduler budget");
    }
    if (!std::isfinite(temperature) || temperature < 0.0f || !std::isfinite(top_p)
        || top_p < 0.0f || top_p > 1.0f || top_k <= 0) {
        throw std::invalid_argument("invalid sampling parameters");
    }
    const std::size_t maximum_blocks = (prompt_token_ids.size() + max_new_tokens + block_size_ - 1) / block_size_;
    if (maximum_blocks > num_blocks_) {
        throw std::invalid_argument("request maximum sequence length exceeds the paged cache");
    }

    auto request = std::make_shared<Request>();
    request->request_id = std::move(request_id);
    request->prompt_token_ids = std::move(prompt_token_ids);
    request->max_new_tokens = max_new_tokens;
    request->eos_token_ids = std::move(eos_token_ids);
    request->ignore_eos = ignore_eos;
    request->temperature = temperature;
    request->top_p = top_p;
    request->top_k = top_k;

    {
        std::lock_guard<std::mutex> lock(scheduler_mutex_);
        rethrow_failure_locked();
        if (!scheduler_started_ || stopping_) {
            throw std::logic_error("NativeServingEngine is not running");
        }
        if (requests_.count(request->request_id) != 0) {
            throw std::invalid_argument("duplicate native scheduler request ID");
        }
        requests_.emplace(request->request_id, request);
        waiting_queue_.push_back(std::move(request));
    }
    scheduler_cv_.notify_one();
}

bool NativeServingEngine::abort(const std::string &request_id) {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    auto iterator = requests_.find(request_id);
    if (iterator == requests_.end()) {
        return false;
    }
    iterator->second->aborted.store(true, std::memory_order_relaxed);
    scheduler_cv_.notify_one();
    return true;
}

std::vector<NativeServingEngine::Event>
NativeServingEngine::poll(std::size_t max_events, std::size_t timeout_ms) {
    if (max_events == 0) {
        throw std::invalid_argument("max_events must be positive");
    }
    std::unique_lock<std::mutex> lock(scheduler_mutex_);
    event_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return !events_.empty() || scheduler_failure_ != nullptr || stopping_;
    });
    if (events_.empty()) {
        rethrow_failure_locked();
    }
    std::vector<Event> result;
    result.reserve(std::min(max_events, events_.size()));
    while (!events_.empty() && result.size() < max_events) {
        result.push_back(std::move(events_.front()));
        events_.pop_front();
    }
    return result;
}

std::unordered_map<std::string, double> NativeServingEngine::stats() const {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    const double elapsed = scheduler_started_
                             ? std::chrono::duration<double>(Clock::now() - scheduler_start_time_).count()
                             : 0.0;
    return {
        {"waiting_requests", static_cast<double>(waiting_queue_.size())},
        {"running_requests", static_cast<double>(running_batch_.size())},
        {"free_blocks", static_cast<double>(free_blocks_.size())},
        {"forward_steps", static_cast<double>(forward_steps_)},
        {"prefill_tokens", static_cast<double>(prefill_tokens_)},
        {"generated_tokens", static_cast<double>(generated_tokens_)},
        {"output_throughput", elapsed > 0.0 ? static_cast<double>(generated_tokens_) / elapsed : 0.0},
    };
}

void NativeServingEngine::scheduler_loop() noexcept {
    try {
        for (;;) {
            bool woke_from_idle = false;
            {
                std::unique_lock<std::mutex> lock(scheduler_mutex_);
                woke_from_idle = waiting_queue_.empty() && running_batch_.empty();
                scheduler_cv_.wait(lock, [&] {
                    return stopping_ || !waiting_queue_.empty() || !running_batch_.empty();
                });
                if (stopping_) {
                    break;
                }
                if (woke_from_idle) {
                    previous_step_end_ = Clock::now();
                    last_log_time_ = previous_step_end_;
                    last_log_generated_tokens_ = generated_tokens_;
                    decode_steps_since_log_ = 0;
                }
            }

            const auto preparation_start = Clock::now();
            auto batch = get_next_batch_to_run();
            if (batch.empty()) {
                std::this_thread::yield();
                continue;
            }
            auto input = build_model_input(batch);
            const auto forward_start = Clock::now();
            const auto scheduling_gap = forward_start - previous_step_end_;
            auto output = forward(input);
            const auto forward_end = Clock::now();
            process_batch_result(
                batch,
                output,
                forward_start - preparation_start,
                forward_end - forward_start,
                scheduling_gap);
            previous_step_end_ = Clock::now();
        }
    } catch (...) {
        const auto failure = std::current_exception();
        {
            std::lock_guard<std::mutex> lock(scheduler_mutex_);
            scheduler_failure_ = failure;
            stopping_ = true;
        }
        event_cv_.notify_all();
        scheduler_cv_.notify_all();
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception &error) {
            spdlog::error("Native scheduler V2 stopped after failure: {}", error.what());
        } catch (...) {
            spdlog::error("Native scheduler V2 stopped after an unknown failure");
        }
    }
}

NativeServingEngine::Batch NativeServingEngine::get_next_batch_to_run() {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    finish_aborted_locked();

    Batch batch;
    batch.requests.reserve(max_batch_size_);
    for (const auto &request : running_batch_) {
        if (batch.requests.size() == max_batch_size_) {
            break;
        }
        const std::size_t total_length = request->total_length();
        if (!ensure_blocks_locked(request, total_length)) {
            break;
        }
        batch.requests.push_back(request);
        ++batch.num_decode_requests;
        ++batch.input_token_count;
    }

    while (!waiting_queue_.empty() && batch.requests.size() < max_batch_size_) {
        const auto &request = waiting_queue_.front();
        const std::size_t prompt_length = request->prompt_token_ids.size();
        if (batch.input_token_count + prompt_length > max_num_batched_tokens_) {
            break;
        }
        if (!ensure_blocks_locked(request, prompt_length)) {
            break;
        }
        batch.input_token_count += prompt_length;
        batch.requests.push_back(request);
        waiting_queue_.pop_front();
    }

    if (batch.empty() && !waiting_queue_.empty() && running_batch_.empty()) {
        throw std::runtime_error("Native scheduler V2 cannot allocate cache for the next request");
    }
    return batch;
}

engine::InferEngine::Input NativeServingEngine::build_model_input(const Batch &batch) const {
    auto storage = std::make_shared<BatchStorage>();
    storage->input_offsets.push_back(0);
    storage->cu_seqlens.push_back(0);

    std::size_t table_width = 0;
    for (const auto &request : batch.requests) {
        table_width = std::max(table_width, request->block_table.size());
    }
    if (table_width == 0) {
        throw std::logic_error("native scheduler produced an empty block table");
    }

    storage->past_lengths.reserve(batch.requests.size());
    storage->total_lengths.reserve(batch.requests.size());
    storage->input_offsets.reserve(batch.requests.size() + 1);
    storage->cu_seqlens.reserve(batch.requests.size() + 1);
    storage->block_tables.reserve(batch.requests.size() * table_width);

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        const bool decode = row < batch.num_decode_requests;
        const std::size_t total_length = request->total_length();
        const std::size_t past_length = decode ? total_length - 1 : 0;

        if (decode) {
            const auto token = request->generated_token_ids.empty()
                                 ? request->prompt_token_ids.back()
                                 : request->generated_token_ids.back();
            storage->input_ids.push_back(token);
            storage->position_ids.push_back(static_cast<std::int64_t>(total_length - 1));
            const std::size_t position = total_length - 1;
            const std::size_t block_index = position / block_size_;
            storage->slot_mapping.push_back(
                static_cast<std::int64_t>(request->block_table.at(block_index))
                    * static_cast<std::int64_t>(block_size_)
                + static_cast<std::int64_t>(position % block_size_));
        } else {
            storage->input_ids.insert(
                storage->input_ids.end(),
                request->prompt_token_ids.begin(),
                request->prompt_token_ids.end());
            for (std::size_t position = 0; position < request->prompt_token_ids.size(); ++position) {
                storage->position_ids.push_back(static_cast<std::int64_t>(position));
                const std::size_t block_index = position / block_size_;
                storage->slot_mapping.push_back(
                    static_cast<std::int64_t>(request->block_table.at(block_index))
                        * static_cast<std::int64_t>(block_size_)
                    + static_cast<std::int64_t>(position % block_size_));
            }
        }

        storage->past_lengths.push_back(static_cast<std::int32_t>(past_length));
        storage->total_lengths.push_back(static_cast<std::int32_t>(total_length));
        storage->input_offsets.push_back(static_cast<std::int32_t>(storage->input_ids.size()));
        storage->cu_seqlens.push_back(storage->cu_seqlens.back() + static_cast<std::int32_t>(total_length));
        storage->block_tables.insert(
            storage->block_tables.end(), request->block_table.begin(), request->block_table.end());
        storage->block_tables.insert(
            storage->block_tables.end(), table_width - request->block_table.size(), -1);
    }

    const auto owner = std::static_pointer_cast<void>(storage);
    engine::InferEngine::Input input;
    input.input_ids = tensor_from_vector(
        owner,
        storage->input_ids,
        {1, storage->input_ids.size()},
        runtime::DataType::kInt64);
    input.position_ids = tensor_from_vector(
        owner,
        storage->position_ids,
        {storage->position_ids.size()},
        runtime::DataType::kInt64);
    input.past_sequence_lengths = tensor_from_vector(
        owner,
        storage->past_lengths,
        {storage->past_lengths.size()},
        runtime::DataType::kInt32);
    input.total_sequence_lengths = tensor_from_vector(
        owner,
        storage->total_lengths,
        {storage->total_lengths.size()},
        runtime::DataType::kInt32);
    input.input_offsets = tensor_from_vector(
        owner,
        storage->input_offsets,
        {storage->input_offsets.size()},
        runtime::DataType::kInt32);
    input.cu_seqlens = tensor_from_vector(
        owner,
        storage->cu_seqlens,
        {storage->cu_seqlens.size()},
        runtime::DataType::kInt32);
    input.block_tables = tensor_from_vector(
        owner,
        storage->block_tables,
        {batch.requests.size(), table_width},
        runtime::DataType::kInt32);
    input.slot_mapping = tensor_from_vector(
        owner,
        storage->slot_mapping,
        {storage->slot_mapping.size()},
        runtime::DataType::kInt64);
    input.temperature = 0.0f;
    input.top_p = 1.0f;
    input.top_k = 1;
    input.sampling_rows.emplace();
    input.sampling_rows->reserve(batch.requests.size());
    for (const auto &request : batch.requests) {
        input.sampling_rows->emplace_back(
            request->temperature, request->top_p, request->top_k);
    }
    return input;
}

void NativeServingEngine::process_batch_result(
    const Batch &batch,
    const engine::InferEngine::Output &output,
    Clock::duration preparation_time,
    Clock::duration forward_time,
    Clock::duration scheduling_gap) {
    if (!output.output_ids || output.output_ids->device().type() != runtime::Device::Type::kCpu
        || output.output_ids->dtype() != runtime::DataType::kInt64
        || output.output_ids->numel() != batch.requests.size()) {
        throw std::runtime_error("Native scheduler V2 received an invalid sampled-token output");
    }
    const auto *token_ids = reinterpret_cast<const std::int64_t *>(output.output_ids->data());

    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    ++forward_steps_;
    if (batch.has_prefill()) {
        prefill_tokens_ += batch.input_token_count - batch.num_decode_requests;
    }

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        if (request->finished) {
            continue;
        }
        if (request->aborted.load(std::memory_order_relaxed)) {
            publish_event_locked(Event{
                request->request_id,
                -1,
                true,
                "abort",
                request->prompt_token_ids.size(),
                request->generated_token_ids.size()});
            retire_request_locked(request);
            continue;
        }

        const auto token_id = token_ids[row];
        request->generated_token_ids.push_back(token_id);
        ++generated_tokens_;
        const bool hit_eos = !request->ignore_eos
                          && std::find(
                                 request->eos_token_ids.begin(),
                                 request->eos_token_ids.end(),
                                 token_id)
                                 != request->eos_token_ids.end();
        const bool hit_length = request->generated_token_ids.size() >= request->max_new_tokens;
        const bool finished = hit_eos || hit_length;
        publish_event_locked(Event{
            request->request_id,
            token_id,
            finished,
            hit_eos ? "stop" : (hit_length ? "length" : ""),
            request->prompt_token_ids.size(),
            request->generated_token_ids.size()});

        if (finished) {
            retire_request_locked(request);
        } else if (row >= batch.num_decode_requests) {
            request->prefilled = true;
            running_batch_.push_back(request);
        }
    }

    running_batch_.erase(
        std::remove_if(
            running_batch_.begin(),
            running_batch_.end(),
            [](const auto &request) { return request->finished; }),
        running_batch_.end());

    const double cache_usage = 1.0 - static_cast<double>(free_blocks_.size()) / static_cast<double>(num_blocks_);
    if (batch.has_prefill()) {
        const auto new_tokens = batch.input_token_count - batch.num_decode_requests;
        const double step_seconds = std::chrono::duration<double>(preparation_time + forward_time).count();
        spdlog::info(
            "V2 Prefill batch, #new-seq: {}, #new-token: {}, #cached-token: 0, "
            "token usage: {:.2f}, #running-req: {}, #queue-req: {}, "
            "input throughput: {:.2f} token/s, prepare: {:.3f} ms, "
            "forward: {:.3f} ms, scheduler gap: {:.3f} ms",
            batch.requests.size() - batch.num_decode_requests,
            new_tokens,
            cache_usage,
            running_batch_.size(),
            waiting_queue_.size(),
            step_seconds > 0.0 ? static_cast<double>(new_tokens) / step_seconds : 0.0,
            milliseconds(preparation_time),
            milliseconds(forward_time),
            milliseconds(scheduling_gap));
        last_log_time_ = Clock::now();
        last_log_generated_tokens_ = generated_tokens_;
        decode_steps_since_log_ = 0;
    } else if (++decode_steps_since_log_ >= 32 || running_batch_.empty()) {
        const auto now = Clock::now();
        const double log_seconds = std::chrono::duration<double>(now - last_log_time_).count();
        const auto interval_tokens = generated_tokens_ - last_log_generated_tokens_;
        spdlog::info(
            "V2 Decode batch, #running-req: {}, token usage: {:.2f}, "
            "gen throughput: {:.2f} token/s, #queue-req: {}, prepare: {:.3f} ms, "
            "forward: {:.3f} ms, scheduler gap: {:.3f} ms",
            running_batch_.size(),
            cache_usage,
            log_seconds > 0.0 ? static_cast<double>(interval_tokens) / log_seconds : 0.0,
            waiting_queue_.size(),
            milliseconds(preparation_time),
            milliseconds(forward_time),
            milliseconds(scheduling_gap));
        last_log_time_ = now;
        last_log_generated_tokens_ = generated_tokens_;
        decode_steps_since_log_ = 0;
    }
    event_cv_.notify_all();
}

bool NativeServingEngine::ensure_blocks_locked(
    const std::shared_ptr<Request> &request,
    std::size_t token_count) {
    const std::size_t required_blocks = (token_count + block_size_ - 1) / block_size_;
    if (required_blocks <= request->block_table.size()) {
        return true;
    }
    const std::size_t additional = required_blocks - request->block_table.size();
    if (additional > free_blocks_.size()) {
        return false;
    }
    for (std::size_t index = 0; index < additional; ++index) {
        request->block_table.push_back(free_blocks_.front());
        free_blocks_.pop_front();
    }
    return true;
}

void NativeServingEngine::retire_request_locked(const std::shared_ptr<Request> &request) {
    if (request->finished) {
        return;
    }
    request->finished = true;
    for (const auto block : request->block_table) {
        free_blocks_.push_back(block);
    }
    request->block_table.clear();
    requests_.erase(request->request_id);
}

void NativeServingEngine::finish_aborted_locked() {
    auto finish = [&](const std::shared_ptr<Request> &request) {
        publish_event_locked(Event{
            request->request_id,
            -1,
            true,
            "abort",
            request->prompt_token_ids.size(),
            request->generated_token_ids.size()});
        retire_request_locked(request);
    };

    for (auto iterator = waiting_queue_.begin(); iterator != waiting_queue_.end();) {
        if ((*iterator)->aborted.load(std::memory_order_relaxed)) {
            auto request = *iterator;
            iterator = waiting_queue_.erase(iterator);
            finish(request);
        } else {
            ++iterator;
        }
    }
    for (const auto &request : running_batch_) {
        if (request->aborted.load(std::memory_order_relaxed) && !request->finished) {
            finish(request);
        }
    }
    running_batch_.erase(
        std::remove_if(
            running_batch_.begin(),
            running_batch_.end(),
            [](const auto &request) { return request->finished; }),
        running_batch_.end());
}

void NativeServingEngine::publish_event_locked(Event event) {
    events_.push_back(std::move(event));
    event_cv_.notify_all();
}

void NativeServingEngine::rethrow_failure_locked() const {
    if (scheduler_failure_ != nullptr) {
        std::rethrow_exception(scheduler_failure_);
    }
}

} // namespace infinilm::serving_v2
