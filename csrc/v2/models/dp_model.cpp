#include "dp_model.hpp"
#include "layers/attention/attention.hpp"
#include "models/qwen3_moe/qwen3_moe_for_causal_lm.hpp"
#include "v2/engine/dp_decoder_layer.hpp"

namespace infinilm::v2 {
namespace {
// Reuse the Qwen3 weights and cache. The partial path stops before the
// row-parallel projection's collective. V2 uses packed paged attention.
class Qwen3DpAttention : public models::qwen3::Qwen3Attention {
public:
    using Qwen3Attention::Qwen3Attention;

    runtime::Tensor forward_partial(const runtime::Tensor &positions, runtime::Tensor hidden,
                                    global_state::ForwardContext &ctx) const {
        auto &rt = ctx.require_runtime();
        const auto rows = hidden->size(1);
        auto [q, k, v] = qkv_proj_->forward_split(rt, hidden);
        q = q_norm_->forward(rt, q->view({rows, num_attention_heads_, head_dim_}));
        k = k_norm_->forward(rt, k->view({rows, num_key_value_heads_, head_dim_}));
        auto ids = positions->ndim() == 2 ? positions->narrow({{0, 0, 1}})->view({rows}) : positions;
        rotary_emb_->forward(rt, q, ids, true);
        rotary_emb_->forward(rt, k, ids, true);
        v = v->view({rows, num_key_value_heads_, head_dim_});
        auto out = attn_->forward(q, k, v, ctx);
        return o_proj_->BaseLinear::forward(rt, out);
    }
};

using Decoder = DpDecoderLayer<Qwen3DpAttention, models::qwen3_moe::Qwen3MoeSparseMoeBlock>;
using Body = layers::causal_lm_templates::TextModel<Decoder, true>;
using Qwen3DpModel = layers::causal_lm_templates::TextCausalLM<Body>;
} // namespace

std::shared_ptr<InfinilmModel> create_dp_model(
    const std::shared_ptr<config::ModelConfig> &cfg, runtime::Runtime &rt,
    const ::infinilm::engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
    const layers::moe::EPConfig &ep, const cache::CacheConfig *cache, global_state::ForwardContext &ctx) {
    if (cfg->get<std::string>("model_type") != "qwen3_moe" || &ctx.require_runtime() != &rt || !cache) {
        throw std::invalid_argument("unsupported V2 DP model or cache context");
    }
    std::shared_ptr<InfinilmModel> model;
    try {
        model = std::make_shared<Qwen3DpModel>(rt, cfg, rank, backend, ep);
        model->reset_cache(cache, ctx, backend, rank);
        rt.syncStream();
        return model;
    } catch (...) {
        try {
            rt.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}
} // namespace infinilm::v2
