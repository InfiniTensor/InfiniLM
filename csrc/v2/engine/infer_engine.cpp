#include "infer_engine.hpp"
#include "../../config/config_factory.hpp"
#include "../sampling/sampler.hpp"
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
    bool graph, backends::AttentionBackend attention, const cache::PagedKVCacheConfig *cache_config, size_t dp_size, bool grouped_experts, const engine::NodeConfig &nodes) {
    auto cfg = config::ConfigFactory::createConfig(json);
    const auto type = cfg->get<std::string>("model_type");
    const bool moe = type == "qwen3_moe";
    const bool hybrid = type == "qwen3_5";
    if (!moe && !hybrid && type != "qwen3" && type != "llama" && type != "qwen2") {
        throw std::invalid_argument("V2 has no optimized execution path for model_type=" + type
                                    + "; supported model types: llama, qwen2, qwen3, qwen3_moe, qwen3_5");
    }
    const auto local = dist.tp_device_ids.size();
    if (!nodes.count || nodes.rank >= nodes.count || !local || nodes.count > INT_MAX / local
        || (nodes.count > 1 && (nodes.address.empty() || nodes.port <= 0 || nodes.port > 65535 || nodes.step_peers.size() != (nodes.rank ? 1 : nodes.count - 1) || dist.moe_ep_size <= 1 || !dp_size || local % dp_size))) {
        throw std::invalid_argument("invalid V2 multi-node EP layout");
    }
    const auto world = local * nodes.count;
    dp_size *= nodes.count;
    const bool ep = dist.moe_ep_size > 1;
    const auto exchange = cfg->get_or<std::string>("v2_dp_comm_strategy", "gather");
    if (exchange != "gather" && exchange != "sum-len") {
        throw std::invalid_argument("unknown V2 DP communication strategy");
    }
    if (exchange == "sum-len" && (dp_size < 2 || dist.moe_ep_backend == "sparse" || cfg->get_or<bool>("attention_output_bias", false))) {
        throw std::invalid_argument("SUM_LEN requires dense DP exchange and bias-free attention output");
    }
    if (!dp_size || !world || world % dp_size || (!ep && dp_size != 1)) {
        throw std::invalid_argument("V2 attention DP must divide TP world size and requires EP");
    }
    const bool sparse = dist.moe_ep_backend == "sparse" || dist.moe_ep_backend == "sparse-prefill";
    if (grouped_experts && !sparse) {
        throw std::invalid_argument("grouped BF16 requires sparse EP dispatch");
    }
    if (sparse && (dp_size < 2 || device != runtime::Device::Type::kHygon || cfg->get_dtype() != runtime::DataType::kBFloat16)) {
        throw std::invalid_argument("sparse EP requires BF16 Hygon DP attention");
    }
    if (ep && graph && (dp_size < 2 || dist.moe_ep_backend == "sparse" || std::getenv("INFINILM_V2_GRAPH_SHAPES"))) {
        throw std::invalid_argument("V2 EP graphs require DP attention and dense decode without graph shape overrides");
    }
    if (ep && (!moe || dist.moe_ep_size != world || (!sparse && dist.moe_ep_backend != "local_allreduce") || cfg->get<size_t>("num_experts") % world)) {
        throw std::invalid_argument("V2 EP requires Qwen3 MoE, local_allreduce, sparse or sparse-prefill, EP=world and evenly divisible experts");
    }
    if (!ep && (dist.moe_ep_size != 1 || dist.moe_ep_backend != "disabled")) {
        throw std::invalid_argument("EP=1 requires the disabled backend");
    }
    const auto tp = world / dp_size;
    const bool supported_device = device == runtime::Device::Type::kNvidia || device == runtime::Device::Type::kHygon;
    if (moe) {
        if (!use_tickets()) {
            throw std::invalid_argument("V2 Qwen3 MoE requires execution tickets");
        }
        if (graph && device != runtime::Device::Type::kHygon) {
            throw std::invalid_argument("V2 Qwen3 MoE decode graphs require the Hygon MoE provider");
        }
        const auto heads = cfg->get<size_t>("num_attention_heads");
        const auto kv = cfg->get<size_t>("num_key_value_heads");
        if (!tp || !kv || heads % tp || (!ep && cfg->get<size_t>("moe_intermediate_size") % tp)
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
    if (cfg->get<std::size_t>("position_id_axes") != (hybrid ? 3u : 1u)) {
        throw std::invalid_argument("V2 position axes do not match the text model");
    }
    return cfg;
}

std::vector<StateGroup> state_plan(const config::ModelConfig &model, const cache::PagedKVCacheConfig *cache) {
    if (model.get<std::string>("model_type") != "qwen3_5") {
        return {};
    }
    if (!cache) {
        throw std::invalid_argument("Qwen3.5 requires a paged cache");
    }
    // Match qwen3_next_allocate_cache_tensors. Physical row zero is read-only.
    const auto slots = std::max<size_t>(2, cache->num_blocks() / 4) - 1;
    return {{StateGroup::Kind::RequestSlot, slots}};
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
    GraphCaptureOptions graphs, size_t dp_size, bool grouped_experts, const engine::NodeConfig &nodes, const engine::ProcessOptions &process)
    : device_type_(device_type), model_config_(checked_config(config_str, distributed_config, device_type, enable_graph_compiling, attention_backend, cache_config, dp_size, grouped_experts, nodes)),
      group_([&]() -> std::unique_ptr<engine::RankGroup> {
          if (!process.sockets.empty()) {
              if (!use_tickets() || grouped_experts || (distributed_config.moe_ep_size > 1 && distributed_config.moe_ep_backend != "local_allreduce") || kv_cache_dtype || use_mla || pre_transpose || weight_load_mode != "async") {
                  throw std::invalid_argument("process ranks require ticketed V2 without sparse dispatch or weight overrides");
              }
              return std::make_unique<engine::ProcessRankGroup>(process, config_str, distributed_config, device_type, *cache_config, enable_graph_compiling, attention_backend, graphs, dp_size, nodes);
          }
          return std::make_unique<engine::ThreadRankGroup>(model_config_,
                                                           distributed_config,
                                                           device_type,
                                                           cache_config,
                                                           enable_graph_compiling,
                                                           attention_backend,
                                                           kv_cache_dtype,
                                                           use_mla,
                                                           weight_load_mode,
                                                           pre_transpose, std::move(graphs), dp_size, grouped_experts, nodes);
      }()),
      scheduler_(cache_config ? cache_config->num_blocks() : 0, cache_config ? cache_config->block_size() : 0, cache_config ? cache_config->max_batch_size() : 0, max_num_batched_tokens, prefix_cache, policy, chunk_size, state_plan(*model_config_, cache_config)),
      loop_(scheduler_, *group_, use_tickets()) {
    if (auto *workers = dynamic_cast<engine::ProcessRankGroup *>(group_.get())) {
        if (workers->pages() != scheduler_.num_blocks_) {
            scheduler_.cache_.resize_unused_pool(workers->pages());
            scheduler_.num_blocks_ = workers->pages();
        }
    }
    scheduler_.dp_size_ = dp_size;
    if (nodes.count > 1) {
        loop_.connect_nodes(nodes, dp_size);
    }
    if (dp_size > 1 || nodes.count > 1) {
        loop_.set_replica_forward([this](const ScheduleBatch &batch) { return forward_replicas(batch); });
    }
}

NativeServingEngine::~NativeServingEngine() {
    close();
}

void NativeServingEngine::configure_kv_budget(double fraction, size_t max_pages) {
    if (model_config_->get<std::string>("model_type") == "qwen3_5") {
        throw std::invalid_argument("Qwen3.5 requires an explicit token budget for its recurrent pool");
    }

    std::lock_guard guard(startup_mutex_);
    std::lock_guard lock(scheduler_.scheduler_mutex_);
    if (scheduler_.scheduler_started_) {
        throw std::logic_error("cannot resize a running scheduler");
    }
    threads().configure_kv_budget(fraction, max_pages);
}

void NativeServingEngine::process_weights_after_loading() {
    std::lock_guard guard(startup_mutex_);
    threads().process_weights_after_loading();
    auto cfg = threads().get_cache_config();
    const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(cfg.get());
    std::lock_guard lock(scheduler_.scheduler_mutex_);
    if (paged && scheduler_.num_blocks_ != paged->num_blocks()) {
        scheduler_.cache_.resize_unused_pool(paged->num_blocks());
        scheduler_.num_blocks_ = paged->num_blocks();
    }
}

size_t NativeServingEngine::kv_pages() const {
    std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
    return scheduler_.num_blocks_;
}

void NativeServingEngine::start() {
    std::lock_guard guard(startup_mutex_);
    if (auto *local = dynamic_cast<engine::ThreadRankGroup *>(group_.get())) {
        local->check_start();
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
    double server_pre_submit_ms, std::string cache_salt, std::optional<int64_t> seed, int top_logprobs, bool sampling_mask) {
    const auto context = model_config_->get<std::size_t>("max_position_embeddings");
    if (prompt_token_ids.size() > context || max_new_tokens > context - prompt_token_ids.size()) {
        throw std::invalid_argument("request maximum sequence length exceeds model context");
    }
    const auto vocab = model_config_->get<int64_t>("vocab_size");
    if (std::any_of(prompt_token_ids.begin(), prompt_token_ids.end(), [vocab](int64_t id) { return id < 0 || id >= vocab; })) {
        throw std::invalid_argument("prompt token ID outside model vocabulary");
    }
    if (top_logprobs > vocab || (sampling_mask && top_k > vocab) || (top_logprobs >= 0 && !sampling::available(device_type_))) {
        throw std::invalid_argument("invalid candidate count or unavailable logprob provider");
    }
    scheduler_.submit(std::move(request_id), std::move(prompt_token_ids), max_new_tokens, std::move(eos_token_ids), ignore_eos, temperature, top_p, top_k, server_pre_submit_ms, std::move(cache_salt), seed, top_logprobs, sampling_mask);
    loop_.notify_submission();
}

} // namespace infinilm::v2
