// Model registration for gemma4_unified (and the nested gemma4_unified_text).
// Pattern copied from qwen3_vl: config-only registration for the nested type
// plus an explicit causal-LM registration for the top-level type.

#include "../../models/models_registry.hpp"
#include "gemma4_config.hpp"
#include "gemma4_for_conditional_generation.hpp"

namespace infinilm::models::gemma4_unified {

using Gemma4ForCausalLM = Gemma4UnifiedForConditionalGeneration;

} // namespace infinilm::models::gemma4_unified

namespace {
const bool g_gemma4_unified_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_unified_text",
        infinilm::models::gemma4_unified::create_gemma4_unified_text_model_config);
    return true;
}();

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4ForCausalLM,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);
} // namespace
