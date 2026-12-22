#pragma once

#include "../models_registry.hpp"

namespace infinilm::models::deepseek_v4 {

std::shared_ptr<config::ModelConfig> configure_channel(std::shared_ptr<config::ModelConfig> config);
std::shared_ptr<InfinilmModel> create_channel(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                              engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                              layers::moe::EPConfig ep, bool use_mla);

std::shared_ptr<config::ModelConfig> configure_quantized_attention(std::shared_ptr<config::ModelConfig> config);
std::shared_ptr<InfinilmModel> create_quantized_attention(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                                          engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                                          layers::moe::EPConfig ep, bool use_mla);

std::shared_ptr<config::ModelConfig> configure_dspark(std::shared_ptr<config::ModelConfig> config);
std::shared_ptr<InfinilmModel> create_dspark(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                             engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                             layers::moe::EPConfig ep, bool use_mla);

} // namespace infinilm::models::deepseek_v4
