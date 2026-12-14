#include "infer_engine.hpp"
#include "../../config/config_factory.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

namespace infinilm::v2 {
namespace {
bool use_tickets() {
    const char *disable = std::getenv("INFINILM_V2_DISABLE_TICKETS");
    return !disable || std::string_view(disable) != "1";
}
std::shared_ptr<config::ModelConfig> checked_config(
    const std::string &json, const engine::distributed::DistConfig &dist, runtime::Device::Type device,
    bool graph, backends::AttentionBackend attention, const cache::PagedKVCacheConfig *cache_config) {
    auto cfg = config::ConfigFactory::createConfig(json);
    const auto type = cfg->get<std::string>("model_type");
    const bool moe = type == "qwen3_moe";
    if (!moe && type != "qwen3" && type != "llama" && type != "qwen2") {
        throw std::invalid_argument("V2 has no optimized execution path for model_type=" + type
                                    + "; supported model types: llama, qwen2, qwen3, qwen3_moe");
    }
    const auto tp = dist.tp_device_ids.size();
    const bool supported_device = device == runtime::Device::Type::kNvidia || device == runtime::Device::Type::kHygon;
    if (moe) {
        if (!use_tickets()) {
            throw std::invalid_argument("V2 Qwen3 MoE requires execution tickets");
        }
        if (graph && device != runtime::Device::Type::kHygon) {
            throw std::invalid_argument("V2 Qwen3 MoE decode graphs require the Hygon MoE provider");
        }
        if (dist.moe_ep_size != 1 || dist.moe_ep_backend != "disabled") {
            throw std::invalid_argument("V2 Qwen3 MoE uses tensor-sharded experts; EP is not supported");
        }
        const auto heads = cfg->get<size_t>("num_attention_heads");
        const auto kv = cfg->get<size_t>("num_key_value_heads");
        if (!tp || !kv || heads % tp || cfg->get<size_t>("moe_intermediate_size") % tp
            || (kv >= tp ? kv % tp : tp % kv)) {
            throw std::invalid_argument("V2 Qwen3 MoE cannot partition the attention heads or expert intermediate dimension across TP");
        }
    }
    if (dist.pp_size != 1 || !(tp == 1 || (tp > 1 && (type == "qwen2" || moe))) || !supported_device
        || attention == backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument("V2 optimized execution requires NVIDIA or Hygon, TP=1 (or tensor-parallel Qwen2/Qwen3 MoE), PP=1 and paged attention");
    }
    if (device == runtime::Device::Type::kHygon
        && (attention == backends::AttentionBackend::FLASH_ATTN || attention == backends::AttentionBackend::PAGED_ATTN)
        && cache_config && cache_config->block_size() != 64) {
        throw std::invalid_argument("Hygon V2 paged decode requires a KV page size of 64 tokens");
    }
    if (graph && !use_tickets()) {
        throw std::invalid_argument("V2 CUDA graphs require execution tickets");
    }
    if (cfg->get<std::size_t>("position_id_axes") != 1) {
        throw std::invalid_argument("V2 optimized execution requires one-dimensional position IDs");
    }
    return cfg;
}
} // namespace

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
    std::size_t max_num_batched_tokens, bool prefix_cache, const std::string &policy, std::size_t chunk_size,
    std::optional<size_t> cuda_graph_max_bs, std::vector<size_t> prefill_graph_tokens, bool padded_full)
    : InferEngine(
          checked_config(config_str, distributed_config, device_type, enable_graph_compiling, attention_backend, cache_config),
          distributed_config,
          device_type,
          cache_config,
          enable_graph_compiling,
          attention_backend,
          kv_cache_dtype,
          use_mla,
          weight_load_mode,
          pre_transpose, cuda_graph_max_bs, std::move(prefill_graph_tokens), padded_full),
      scheduler_(cache_config ? cache_config->num_blocks() : 0, cache_config ? cache_config->block_size() : 0, cache_config ? cache_config->max_batch_size() : 0, max_num_batched_tokens, prefix_cache, policy, chunk_size),
      loop_(
          scheduler_, [this](const Input &input) { return forward(input); },
          use_tickets(), distributed_config.tp_device_ids.size()) {}

NativeServingEngine::~NativeServingEngine() {
    close();
}

void NativeServingEngine::configure_kv_budget(double fraction, size_t max_pages) {
    std::lock_guard<std::mutex> lock(submission_mutex_);
    std::lock_guard<std::mutex> scheduler_lock(scheduler_.scheduler_mutex_);
    if (!(fraction > 0 && fraction < 1) || !max_pages || max_pages >= INT32_MAX
        || weight_state_ != WeightState::Loading || weight_load_started_ || scheduler_.scheduler_started_ || scheduler_.num_blocks_ != 1) {
        throw std::invalid_argument("V2 KV sizing requires a one-page bootstrap pool before loading and 0 < fraction < 1");
    }
    static_fraction_ = fraction;
    max_pages_ = max_pages;
}

void NativeServingEngine::finalize_cache_before_compile() {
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
    auto cfg = std::make_unique<cache::PagedKVCacheConfig>(pages, scheduler_.block_size_, scheduler_.max_batch_size_);
    for (auto &worker : workers_) {
        worker->reset_cache(cfg.get());
    }
    for (auto &worker : workers_) {
        worker->wait();
    }
    cache_config_ = std::move(cfg);
    std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
    scheduler_.cache_.resize_unused_pool(pages);
    scheduler_.num_blocks_ = pages;
}

size_t NativeServingEngine::kv_pages() const {
    std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
    return scheduler_.num_blocks_;
}

void NativeServingEngine::start() {
    std::lock_guard<std::mutex> lock(submission_mutex_);
    if (max_pages_ && weight_state_ != WeightState::Ready) {
        throw std::logic_error("V2 automatic KV sizing requires finalized model weights");
    }
    loop_.start();
}
void NativeServingEngine::close() { loop_.close(); }
bool NativeServingEngine::abort(const std::string &id) { return scheduler_.abort(id); }
std::vector<NativeServingEngine::Event> NativeServingEngine::poll(std::size_t n, std::size_t ms) { return scheduler_.poll(n, ms); }
std::unordered_map<std::string, double> NativeServingEngine::stats() const { return scheduler_.stats(); }
void NativeServingEngine::submit(
    std::string request_id,
    std::vector<std::int64_t> prompt_token_ids,
    std::size_t max_new_tokens,
    std::vector<std::int64_t> eos_token_ids,
    bool ignore_eos,
    float temperature,
    float top_p,
    int top_k,
    double server_pre_submit_ms, std::string cache_salt) {
    const auto context = model_config_->get<std::size_t>("max_position_embeddings");
    if (prompt_token_ids.size() > context || max_new_tokens > context - prompt_token_ids.size()) {
        throw std::invalid_argument("request maximum sequence length exceeds model context");
    }
    const auto vocab = model_config_->get<int64_t>("vocab_size");
    if (std::any_of(prompt_token_ids.begin(), prompt_token_ids.end(), [vocab](int64_t id) { return id < 0 || id >= vocab; })) {
        throw std::invalid_argument("prompt token ID outside model vocabulary");
    }
    scheduler_.submit(std::move(request_id), std::move(prompt_token_ids), max_new_tokens, std::move(eos_token_ids), ignore_eos, temperature, top_p, top_k, server_pre_submit_ms, std::move(cache_salt));
}

} // namespace infinilm::v2
