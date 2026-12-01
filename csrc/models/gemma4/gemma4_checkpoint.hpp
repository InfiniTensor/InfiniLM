#pragma once

// Gemma 4 权重键名契约与严格完整性校验（确保零缺失、零多余 key）

#include "gemma4_config.hpp"
#include <string>
#include <unordered_set>
#include <vector>

namespace infinilm::models::gemma4 {

std::unordered_set<std::string> expected_text_weight_keys(const Gemma4Config &cfg);
std::unordered_set<std::string> expected_vision_weight_keys(const Gemma4Config &cfg);
std::unordered_set<std::string> expected_audio_weight_keys(const Gemma4Config &cfg);
std::unordered_set<std::string> expected_all_weight_keys(const Gemma4Config &cfg);

void validate_checkpoint_keys(const Gemma4Config &cfg,
                              const std::unordered_set<std::string> &actual_keys,
                              bool text_only = false);

} // namespace infinilm::models::gemma4
