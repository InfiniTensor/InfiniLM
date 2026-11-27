#include "infer_engine.hpp"
#include <cstdlib>

namespace infinilm::v2 {
namespace {
bool supports_decode_tickets(const std::string &model_type) {
    return model_type == "qwen3" || model_type == "llama";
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
    std::size_t max_num_batched_tokens, bool prefix_cache, const std::string &policy, std::size_t chunk_size)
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
      scheduler_(cache_config ? cache_config->num_blocks() : 0, cache_config ? cache_config->block_size() : 0, cache_config ? cache_config->max_batch_size() : 0, max_num_batched_tokens, prefix_cache, policy, chunk_size),
      loop_(
          scheduler_, [this](const Input &input) { return forward(input); },
          !std::getenv("INFINILM_V2_DISABLE_TICKETS") && !enable_graph_compiling
              && attention_backend != backends::AttentionBackend::STATIC_ATTN
              && distributed_config.tp_device_ids.size() == 1 && device_type == runtime::Device::Type::kNvidia
              && supports_decode_tickets(model_config_->get<std::string>("model_type"))) {
    if (distributed_config.pp_size != 1) {
        throw std::invalid_argument("NativeServingEngine V2 does not support pipeline parallelism yet");
    }
    if (model_config_->get<std::size_t>("position_id_axes") != 1) {
        throw std::invalid_argument("NativeServingEngine V2 currently supports one-dimensional position IDs");
    }
}

NativeServingEngine::~NativeServingEngine() {
    close();
}

void NativeServingEngine::start() { loop_.start(); }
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
    scheduler_.submit(std::move(request_id), std::move(prompt_token_ids), max_new_tokens, std::move(eos_token_ids), ignore_eos, temperature, top_p, top_k, server_pre_submit_ms, std::move(cache_salt));
}

} // namespace infinilm::v2
