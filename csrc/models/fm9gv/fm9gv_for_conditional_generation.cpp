#include "fm9gv_for_conditional_generation.hpp"
#include "global_state/forward_context.hpp"
#include "runtime/runtime.hpp"

namespace infinilm::models::fm9gv {

FM9GVForConditionalGeneration::FM9GVForConditionalGeneration(
    runtime::Runtime &, std::shared_ptr<config::ModelConfig> config,
    const engine::distributed::RankInfo &rank, backends::AttentionBackend,
    const layers::moe::EPConfig &) {
    if (rank.device.type() != runtime::Device::Type::kAscend || rank.tp_size != 1 || rank.pp_size != 1) {
        throw std::invalid_argument("FM9GVText requires a single Ascend device");
    }
    model_config_ = std::move(config);
}

void FM9GVForConditionalGeneration::reset_cache(
    const cache::CacheConfig *config, global_state::ForwardContext &,
    backends::AttentionBackend, const engine::distributed::RankInfo &) {
    if (graph_) {
        graph_->reset_cache();
    }
    cache_config_ = config ? config->unique_copy() : nullptr;
}

void FM9GVForConditionalGeneration::process_weights_after_loading(runtime::Runtime &, bool) {
    auto &cfg = model_config_->get_config_json();
    graph_ = make_batch_graph(cfg.at("checkpoint_file").get<std::string>(),
                              cfg.at("fm_factors").get<std::vector<float>>());
}

InfinilmModel::Output FM9GVForConditionalGeneration::forward(
    const Input &input, global_state::ForwardContext &context) const {
    const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(get_cache_config());
    if (!graph_ || !paged || paged->block_size() != 128) {
        throw std::invalid_argument("FM9GVText requires an Ascend backend and 128-token pages");
    }
    return graph_->forward(context.require_runtime(), input, paged->num_blocks());
}

std::unique_ptr<engine::PagedPlan> FM9GVForConditionalGeneration::prepare_paged_plan(
    runtime::Runtime &runtime, size_t batch) const {
    const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(get_cache_config());
    if (!graph_ || !paged || paged->block_size() != 128 || (batch != 1 && batch != 4 && batch != 16)) {
        throw std::invalid_argument("Unsupported FM9GVText paged graph configuration");
    }
    return graph_->prepare(runtime, static_cast<int>(batch), paged->num_blocks());
}

std::shared_ptr<config::ModelConfig> create_config(std::shared_ptr<config::ModelConfig> config) {
    auto &cfg = config->get_config_json();
    if (cfg.at("num_hidden_layers") != 62 || cfg.at("vocab_size") != 73448
        || cfg.at("hidden_size") != 2560 || cfg.at("fm_factors").size() != 16) {
        throw std::invalid_argument("Incompatible FM9GVText checkpoint");
    }
    return config;
}
} // namespace infinilm::models::fm9gv

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    fm9gv, infinilm::models::fm9gv::FM9GVForConditionalGeneration,
    infinilm::models::fm9gv::create_config);
} // namespace
