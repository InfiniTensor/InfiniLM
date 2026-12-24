#include "gemma4_attention.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../models/models_registry.hpp"
#include "../../utils.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <infini/rt.h>
#include <limits>
#include <tuple>
#include <vector>

namespace infinilm::models::gemma4_unified {

Gemma4Attention::Gemma4Attention(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<config::ModelConfig> model_config,
                                 size_t layer_idx,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend,
                                 const layers::moe::EPConfig & /*ep_config*/) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        Gemma4TextConfig cfg(model_config);
        layer_idx_ = layer_idx;
        hidden_size_ = cfg.hidden_size();
        const auto geom = cfg.geometry(layer_idx);
        head_dim_ = geom.head_dim;
        sliding_ = geom.sliding;
        k_eq_v_ = geom.k_eq_v;
        cfg_sliding_window_ = cfg.sliding_window();
        num_attention_heads_ = cfg.num_heads() / static_cast<size_t>(rank_info.tp_size);
        num_key_value_heads_ = geom.num_kv_heads < static_cast<size_t>(rank_info.tp_size)
                                 ? 1
                                 : geom.num_kv_heads / static_cast<size_t>(rank_info.tp_size);
        const size_t q_dim = num_attention_heads_ * head_dim_;
        const size_t kv_dim = num_key_value_heads_ * head_dim_;
        const auto dtype = model_config->get_dtype();
        const double eps = cfg.rms_norm_eps();
        device_ = runtime.device();
        attention_backend_ = attention_backend;

        auto quantization = model_config->get_quantization_method();
        // k_eq_v layers have no v_proj checkpoint tensor. The framework's
        // QKVParallelLinear requires a nonzero v geometry, so we mirror the k
        // slice geometry for v and skip binding the synthetic v weight. The
        // forward pass reuses k as v, matching HF's attention_k_eq_v.
        auto register_fn = [this](const std::string &n, infinilm::weights::Weight w) {
            if (k_eq_v_ && n == "v_proj.weight") {
                return;
            }
            this->bind_weight(n, std::move(w));
        };
        // QKVParallelLinear takes a PER-HEAD dimension (q_dim/k_dim/v_dim)
        // and head counts; multiplying them again would 16x the weights.
        qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
            runtime, hidden_size_, head_dim_, head_dim_, head_dim_,
            num_attention_heads_, num_key_value_heads_, num_key_value_heads_,
            false, false, false,
            "q_proj", "k_proj", "v_proj",
            register_fn, quantization, dtype, rank_info);

        o_proj_ = this->bind_child(
            "o_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, q_dim, hidden_size_, quantization, false, dtype,
                rank_info.tp_rank, rank_info.tp_size, rank_info.comm));

        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, eps, dtype));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, eps, dtype));

        // HF Gemma4UnifiedTextAttention applies v_norm, an RMSNorm with
        // with_scale=False (no checkpoint weight, no +1 offset), to the value
        // states.  A plain RMSNorm whose weight is initialised to all ones is
        // numerically identical.  It is intentionally NOT registered as a
        // child: the checkpoint has no v_norm tensor.
        v_norm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, eps, dtype);
        {
            auto vw = v_norm_->weight();
            if (dtype == infinilm::runtime::DataType::kFloat32) {
                std::vector<float> ones(head_dim_, 1.0f);
                runtime.memcpyH2D(vw->data(), ones.data(), head_dim_ * sizeof(float), true);
            } else {
                std::vector<uint16_t> ones(head_dim_);
                const uint16_t one_bits = infini::rt::BFloat16::FromFloat(1.0f).bits;
                for (auto &b : ones) { b = one_bits; }
                runtime.memcpyH2D(vw->data(), ones.data(), head_dim_ * sizeof(uint16_t), true);
            }
            runtime.syncStream();
        }

        // RoPE: both layer types rotate the FULL head dimension.  Measured from
        // HF (transformers 5.24.1) on the real checkpoint:
        //   sliding: inv_freq len 128 -> rotary_dim 256 == head_dim, theta 1e4
        //   full:    inv_freq len 256 -> rotary_dim 512 == head_dim, theta 1e6
        // "proportional" only changes the exponent denominator (head_dim is
        // used directly, i.e. inv_freq = theta^(-2i/head_dim)); it does NOT
        // shrink the rotated slice.  partial_rotary_factor=0.25 is what makes
        // 2i/head_dim == 2i/(head_dim*0.25) * 0.25 and is already baked into
        // the frequency table, so no partial rotation and no theta rescaling
        // are applied here.
        const size_t rotary_dim = head_dim_;
        const double rope_theta = cfg.rope_theta(layer_idx);
        rotary_emb_ = std::make_shared<infinilm::layers::RoPE>(
            runtime, head_dim_, rotary_dim,
            model_config->get<size_t>("max_position_embeddings"),
            rope_theta,
            infinilm::layers::RoPE::Algo::GPT_NEOX,
            dtype, device_);

        // HF attention scaling is 1.0 (NOT 1/sqrt(head_dim)).
        const float scaling = 1.0f;
        // sliding layers get a window_size of 1024; full layers use -1.
        // Gemma4 sliding attention is a causal *left* window of W tokens.
        // The framework encodes that as {W, 0} (left window, zero right
        // context); {W, W} is rejected by AttentionLayer validation.
        std::vector<int64_t> window = sliding_
                                        ? std::vector<int64_t>{static_cast<int64_t>(cfg.sliding_window()), 0}
                                        : std::vector<int64_t>{-1, -1};
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, scaling, num_key_value_heads_,
            layer_idx_, infinilm::runtime::Tensor(), infinilm::runtime::Tensor(),
            attention_backend_, model_config->get_kv_quant_scheme(), window);

        if (device_.type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("Gemma4Attention forward requires an explicit Runtime");
    }
    auto &runtime = *forward_context.runtime;
    const auto shape = hidden_states->shape();
    const size_t batch = shape[0], seq = shape[1];
    const size_t tokens = batch * seq;

    auto hidden_mutable = hidden_states;
    auto [q, k, v] = qkv_proj_->forward_split(runtime, hidden_mutable);
    // k_eq_v: v from QKV is empty; reuse k as v (matches HF).
    if (k_eq_v_) {
        v = k;
    }

    q = q_norm_->forward(runtime, q->view({tokens, num_attention_heads_, head_dim_}));
    k = k_norm_->forward(runtime, k->view({tokens, num_key_value_heads_, head_dim_}));
    // HF applies v_norm to value states after k_norm; for k_eq_v layers v is
    // the raw k_proj output (before k_norm and before RoPE).
    v = v_norm_->forward(runtime, v->view({tokens, num_key_value_heads_, head_dim_}));

    auto q_reshaped = q->view({batch, seq, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({batch, seq, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({batch, seq, num_key_value_heads_, head_dim_});

    infinilm::runtime::Tensor pos_ids = positions;
    const auto pos_shape = positions->shape();
    if (pos_shape.size() == 2) {
        pos_ids = positions->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        if (batch != 1) {
            throw std::runtime_error("Gemma4Attention: 1-D positions need batch=1");
        }
        pos_ids = positions->contiguous(runtime)->view({1, seq});
    } else {
        throw std::runtime_error("Gemma4Attention: unexpected position_ids shape");
    }
    // Apply RoPE to Q and K with a single fused RotaryEmbedding call (in
    // place: q_out/k_out alias q_reshaped/k_reshaped, so no copies are issued).
    rotary_emb_->forward(runtime, q_reshaped, k_reshaped, q_reshaped, k_reshaped, pos_ids);

#if defined(GEMMA4_CUSTOM_ATTN)
    // Use the explicit Gemm/Softmax attention for every layer (sliding gets
    // the extra window mask). This avoids relying on the framework static
    // attention / FlashAttnVarlenFunc path being numerically consistent on
    // every backend (kMetax had no native provider; kMars is verified here).
    auto attn_out = forward_custom_attention(runtime, q_reshaped, k_reshaped, v_reshaped, forward_context);
#else
    auto attn_out = attn_->forward(q_reshaped, k_reshaped, v_reshaped, forward_context);
#endif
    return o_proj_->forward(runtime, attn_out);
}

#if defined(GEMMA4_CUSTOM_ATTN)
// Hand-written causal (+ sliding-window) attention for MetaX C500, where the
// framework's FlashAttnVarlenFunc has no native kMetax provider and the
// finite_window path in static_attn.cpp skips the CanMake() check.
// Uses only basic ops (Gemm/Fill/Triu/Add/Softmax) with native MetaX
// implementations. HF Gemma4 uses scaling=1.0 because q_norm already
// normalizes by sqrt(head_dim); we therefore do NOT divide by sqrt(d) again.
infinilm::runtime::Tensor Gemma4Attention::forward_custom_attention(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_reshaped,
    const infinilm::runtime::Tensor &k_reshaped,
    const infinilm::runtime::Tensor &v_reshaped,
    infinilm::global_state::ForwardContext &fc) const {
    using namespace infinilm::runtime;
    using infinilm::execution::RecordingPolicy;
    using infinilm::execution::submit;
    const auto qs = q_reshaped->shape(); // [batch, seq, n_heads, head_dim]
    const size_t batch = qs[0], seq = qs[1];
    const size_t nq = num_attention_heads_, nkv = num_key_value_heads_;
    const size_t ng = nq / nkv;
    const size_t hd = head_dim_;
    const auto dtype = q_reshaped->dtype();
    const auto dev = runtime.device().type();
    constexpr auto pol = RecordingPolicy::DeviceOnly;

    // ---- KV-cache decode (single-token) path ---------------------------------
    const size_t past = fc.attn_metadata.first_past_sequence_length.value_or(0);
    const bool has_cache = layer_idx_ < fc.kv_cache_vec.size() && fc.kv_cache_vec[layer_idx_];
    if (seq == 1 && has_cache && past > 0) {
        auto kv_cache = fc.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        auto k_dst = k_cache_layer->narrow({{2, past, 1}});
        auto v_dst = v_cache_layer->narrow({{2, past, 1}});
        submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(dev),
                                  k_reshaped->permute({0, 2, 1, 3}), false, k_dst);
        submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(dev),
                                  v_reshaped->permute({0, 2, 1, 3}), false, v_dst);
        // Decode is a short chain of stream-ordered ops: the copy, the two GEMMs
        // and the in-place softmax all run on the same stream, so there is no
        // host-side synchronization point between them (a per-op syncStream made
        // the host wait for each kernel and cost ~10% of the decode time).
        const size_t total = past + 1;
        size_t start = 0;
        if (sliding_ && cfg_sliding_window_ > 0 && total > cfg_sliding_window_) {
            start = total - cfg_sliding_window_;
        }
        const size_t len = total - start;
        auto K = k_cache_layer->narrow({{2, start, len}})
                     ->view({batch * nkv, len, hd});
        auto V = v_cache_layer->narrow({{2, start, len}})
                     ->view({batch * nkv, len, hd});
        auto KT = K->permute({0, 2, 1});
        // batch==1 decode: the [1,1,nq,hd] view is memory-identical to the
        // permuted+contiguous [1,nq,1,hd] layout, so skip that copy.
        auto Q = batch == 1 ? q_reshaped->view({nkv, ng, hd})
                            : q_reshaped->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch * nkv, ng, hd});
        auto score = Tensor::empty(runtime, {batch * nkv, ng, len}, dtype);
        infini::ops::GemmConfig gcfg_dec;
        gcfg_dec.set_implementation_index(
            infini::ops::Gemm::DefaultConfig(dev).implementation_index());
        submit<infini::ops::Gemm>(runtime, pol, gcfg_dec, Q, KT,
                                  std::optional<Tensor>{}, std::optional<float>{1.0f},
                                  std::optional<float>{0.0f}, std::optional<int>{},
                                  std::optional<int>{}, score);
        auto sc_dec = score->view({batch * nq, size_t{1}, len});
        submit<infini::ops::Softmax>(runtime, pol, infini::ops::Softmax::DefaultConfig(dev),
                                     sc_dec, int64_t{-1},
                                     std::optional<infini::ops::DataType>{}, sc_dec);
        auto out = Tensor::empty(runtime, {batch * nkv, ng, hd}, dtype);
        submit<infini::ops::Gemm>(runtime, pol, gcfg_dec, score, V,
                                  std::optional<Tensor>{}, std::optional<float>{1.0f},
                                  std::optional<float>{0.0f}, std::optional<int>{},
                                  std::optional<int>{}, out);
        if (batch == 1) {
            // [nkv, ng, hd] already flattens to the q-head order; skip the
            // permute+contiguous copy as well.
            return out->view({size_t{1}, size_t{1}, nq * hd});
        }
        return out->view({batch, nkv, ng, size_t{1}, hd})
            ->permute({0, 3, 1, 2, 4})
            ->contiguous(runtime)
            ->view({batch, size_t{1}, nq * hd});
    }

    // ---- Prefill: also populate the static KV cache for later decode --------
    if (seq > 1 && has_cache) {
        auto kv_cache = fc.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        auto k_dst = k_cache_layer->narrow({{2, past, seq}});
        auto v_dst = v_cache_layer->narrow({{2, past, seq}});
        submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(dev),
                                  k_reshaped->permute({0, 2, 1, 3}), false, k_dst);
        submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(dev),
                                  v_reshaped->permute({0, 2, 1, 3}), false, v_dst);
    }

    // Q: [batch*nkv, ng*seq, hd]; K/V: [batch*nkv, seq, hd]; KT: [batch*nkv, hd, seq]
    auto Q = q_reshaped->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch * nkv, ng * seq, hd});
    auto K = k_reshaped->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch * nkv, seq, hd});
    auto V = v_reshaped->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch * nkv, seq, hd});
    auto KT = K->permute({0, 2, 1});

    auto score = Tensor::empty(runtime, {batch * nkv, ng * seq, seq}, dtype);
    infini::ops::GemmConfig gcfg;
    gcfg.set_implementation_index(infini::ops::Gemm::DefaultConfig(dev).implementation_index());
    submit<infini::ops::Gemm>(runtime, pol, gcfg, Q, KT,
                              std::optional<Tensor>{}, std::optional<float>{1.0f},
                              std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, score);

    // Reinterpret as [batch*nq, seq, seq] for the 2-D mask add and softmax.
    auto sc = score->view({batch * nq, seq, seq});

    // Mask construction.  One -inf template feeds both the causal mask and (when
    // the sequence exceeds the window) the sliding-window mask, and the two masks
    // are folded into a single add before touching the scores.  Previously each
    // mask allocated its own -inf template and its own seq x seq result, i.e. six
    // seq x seq passes per sliding layer; this does five.
    //
    // The arithmetic is unchanged: both masks only ever write -inf, so adding
    // them together equals adding them one at a time (-inf + -inf = -inf,
    // -inf + 0 = -inf, 0 + 0 = 0).
    const bool use_window =
        sliding_ && seq > 1 &&
        static_cast<int64_t>(seq) > static_cast<int64_t>(cfg_sliding_window_);

    auto mask = Tensor::empty(runtime, {seq, seq}, dtype);
    submit<infini::ops::Fill>(runtime, pol, infini::ops::Fill::DefaultConfig(dev),
                              mask, -std::numeric_limits<double>::infinity(), mask);

    // causal: -inf where j > i  ->  Triu(mask, 1)
    auto combined = Tensor::empty(runtime, {seq, seq}, dtype);
    submit<infini::ops::Triu>(runtime, pol, infini::ops::Triu::DefaultConfig(dev),
                              mask, int64_t{1}, combined);

    if (use_window) {
        // sliding window: -inf where j <= i - W  ->  Tril(mask, -W)
        const int64_t W = static_cast<int64_t>(cfg_sliding_window_);
        auto wtril = Tensor::empty(runtime, {seq, seq}, dtype);
        submit<infini::ops::Tril>(runtime, pol, infini::ops::Tril::DefaultConfig(dev),
                                  mask, -W, wtril);
        submit<infini::ops::Add>(runtime, pol, infini::ops::Add::DefaultConfig(dev),
                                 combined, wtril, combined);
    }

    submit<infini::ops::Add>(runtime, pol, infini::ops::Add::DefaultConfig(dev),
                             sc, combined, sc);

    submit<infini::ops::Softmax>(runtime, pol, infini::ops::Softmax::DefaultConfig(dev),
                                 sc, int64_t{-1}, std::optional<infini::ops::DataType>{}, sc);

    // P @ V: use the original [batch*nkv, ng*seq, seq] view with V.
    auto out = Tensor::empty(runtime, {batch * nkv, ng * seq, hd}, dtype);
    submit<infini::ops::Gemm>(runtime, pol, gcfg, score, V,
                              std::optional<Tensor>{}, std::optional<float>{1.0f},
                              std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, out);

    return out->view({batch, nkv, ng, seq, hd})
        ->permute({0, 3, 1, 2, 4}) // [b, seq, nkv, ng, hd] so the flattened heads are in q-head order
        ->contiguous(runtime)
        ->view({batch, seq, nq * hd});
}
#endif // GEMMA4_CUSTOM_ATTN

} // namespace infinilm::models::gemma4_unified
