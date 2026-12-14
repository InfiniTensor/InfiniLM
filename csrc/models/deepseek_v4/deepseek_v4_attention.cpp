#include "deepseek_v4_attention.hpp"

#include "layers/linear/dense.hpp"
#include <base/combine_topk_swa_indices.h>
#include <base/fill.h>
#include <base/flash_mla_sparse_fwd.h>
#include <base/fused_compress_single_kv.h>
#include <base/gather_paged_kv_cache.h>
#include <base/masked_indexer_select_paged_kv.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>
#include <base/scatter_paged_kv_cache.h>
#include <base/single_query_cached_kv_attn.h>
#include <base/sliding_window_mla.h>
#include <cmath>
#include <cstdlib>
#include <string>

namespace infinilm::models::deepseek_v4 {

RotaryTables make_rotary_tables(Runtime &runtime, const config::ModelConfig &cfg,
                                bool compress_layer) {
    const auto dim = cfg.get<size_t>("head_dim");
    const auto rotary = cfg.get<size_t>("qk_rope_head_dim");
    const auto max_positions = cfg.get<size_t>("max_position_embeddings");
    const auto theta = cfg.get<double>(compress_layer ? "compress_rope_theta" : "rope_theta");
    std::shared_ptr<layers::RopeScalingConfig> scaling;
    if (compress_layer) {
        const auto &yarn = cfg.get_config_json().at("rope_scaling");
        scaling = std::make_shared<layers::YarnRopeScalingConfig>(
            yarn.at("factor").get<double>(), yarn.at("original_max_position_embeddings").get<size_t>(),
            rotary, theta, yarn.value("beta_fast", 32), yarn.value("beta_slow", 1), 0.0f, 0.0f);
    }
    std::vector<double> frequencies(rotary / 2);
    for (size_t pair = 0; pair < frequencies.size(); ++pair) {
        const float freq = 1.0f / std::pow(static_cast<float>(theta), 2.0f * pair / rotary);
        frequencies[pair] = scaling ? freq * scaling->get_freq_scale(0, pair, freq) : freq;
    }
    return {std::make_shared<layers::RoPE>(runtime, dim, rotary, max_positions, theta,
                                           layers::RoPE::Algo::GPT_J, kActivation, runtime.device(),
                                           std::move(scaling)),
            std::move(frequencies), dim - rotary};
}

Attention::Attention(Runtime &runtime, const config::ModelConfig &cfg,
                     const engine::distributed::RankInfo &rank, RotaryTables rotary, size_t compress_ratio)
    : hidden_(cfg.get<size_t>("hidden_size")),
      heads_(cfg.get<size_t>("num_attention_heads") / rank.tp_size),
      dim_(cfg.get<size_t>("head_dim")), q_rank_(cfg.get<size_t>("q_lora_rank")),
      o_rank_(cfg.get<size_t>("o_lora_rank")), window_(cfg.get<size_t>("sliding_window")),
      epsilon_(cfg.get<float>("rms_norm_eps")), comm_(rank.comm), rotary_(std::move(rotary)),
      sink_(bind_weight("attn_sink", Weight(runtime, {heads_ * static_cast<size_t>(rank.tp_size)}, kScale, 0, rank.tp_rank, rank.tp_size))),
      unit_norm_(empty(runtime, {dim_})), compress_ratio_(compress_ratio) {
    if (compress_ratio_ == 0) {
        wq_a_ = bind_weight("wq_a.weight", Weight(runtime, {q_rank_, hidden_}, kActivation));
        wkv_ = bind_weight("wkv.weight", Weight(runtime, {dim_, hidden_}, kActivation));
    } else {
        const bool csa = compress_ratio_ == 4;
        const auto comp_width = (csa ? 2 : 1) * dim_;
        const auto kv_offset = q_rank_;
        const auto comp_offset = kv_offset + dim_;
        const auto index_offset = comp_offset + 2 * comp_width;
        if (csa && (cfg.get<size_t>("index_head_dim") != 128 || cfg.get<size_t>("index_n_heads") != 64 || cfg.get<size_t>("index_topk") != 512)) {
            throw std::invalid_argument("Unsupported DeepSeek V4 C4 indexer configuration");
        }
        compression_projection_ = empty(runtime, {index_offset + (csa ? 576 : 0), hidden_});
        auto bind_slice = [&](const char *name, size_t start, size_t width) {
            bind_weight(name, Weight(compression_projection_->narrow({{0, start, width}})));
        };
        bind_slice("wq_a.weight", 0, q_rank_);
        bind_slice("wkv.weight", kv_offset, dim_);
        bind_slice("compressor.wkv.weight", comp_offset, comp_width);
        bind_slice("compressor.wgate.weight", comp_offset + comp_width, comp_width);
        compression_ape_ = bind_weight("compressor.ape", Weight(runtime, {compress_ratio_, comp_width}, kScale));
        compression_gamma_ = bind_weight("compressor.norm.weight", Weight(runtime, {dim_}, kActivation));
        if (csa) {
            bind_slice("indexer.compressor.wkv.weight", index_offset, 256);
            bind_slice("indexer.compressor.wgate.weight", index_offset + 256, 256);
            bind_slice("indexer.weights_proj.weight", index_offset + 512, 64);
            index_ape_ = bind_weight("indexer.compressor.ape", Weight(runtime, {4, 256}, kScale));
            index_gamma_ = bind_weight("indexer.compressor.norm.weight", Weight(runtime, {128}, kActivation));
            index_query_ = bind_weight("indexer.wq_b.weight", Weight(runtime, {8192, q_rank_}, kActivation));
        }
    }
    run<infini::ops::Fill>(runtime, unit_norm_, 1.0, unit_norm_);
    wq_b_ = bind_child("wq_b", std::make_shared<SmoothProjection>(
                                   runtime, q_rank_, heads_ * dim_ * rank.tp_size, 0, rank.tp_rank, rank.tp_size));
    wo_a_ = bind_child("wo_a", std::make_shared<SmoothProjection>(
                                   runtime, heads_ * dim_, o_rank_ * rank.tp_size, 0, rank.tp_rank, rank.tp_size));
    wo_b_ = bind_child("wo_b", std::make_shared<SmoothProjection>(
                                   runtime, o_rank_ * rank.tp_size, hidden_, 1, rank.tp_rank, rank.tp_size));
    q_norm_ = bind_child("q_norm", std::make_shared<layers::RMSNorm>(runtime, q_rank_, epsilon_, kActivation));
    kv_norm_ = bind_child("kv_norm", std::make_shared<layers::RMSNorm>(runtime, dim_, epsilon_, kActivation));
}

Tensor Attention::reset_cache(Runtime &runtime, size_t pages, size_t page_size) {
    compression_state_.reset();
    compressed_kv_.reset();
    sparse_kv_.reset();
    index_kv_.reset();
    index_state_.reset();
    if (!pages) {
        compression_rope_ = {};
        return {};
    }
    if (!compression_projection_) {
        return empty(runtime, {pages, page_size, dim_});
    }
    const bool csa = compress_ratio_ == 4;
    const size_t ring = csa ? 2 : 1;
    // Keep the preceding C4 window intact when a speculative group crosses a boundary.
    const auto *mtp = std::getenv("INFINILM_DSV4_MTP");
    const size_t state_ring = csa && runtime.device().type() == runtime::Device::Type::kCambricon && mtp && std::string(mtp) == "1" ? 4 : ring;
    if (page_size % (ring * compress_ratio_) != 0 || dim_ != 512) {
        throw std::invalid_argument("DeepSeek V4 needs whole compressor rings per KV page");
    }
    const auto compressed_page = page_size / compress_ratio_;
    const auto raw_rows = pages * page_size;
    const auto compressed_rows = pages * compressed_page;
    sparse_kv_ = empty(runtime, {raw_rows + compressed_rows, 1, dim_});
    compressed_kv_ = sparse_kv_->narrow({{0, raw_rows, compressed_rows}})->view({pages, compressed_page, dim_});
    compression_state_ = empty(runtime, {pages * state_ring, compress_ratio_, 2 * ring * dim_}, kScale);
    if (csa) {
        index_state_ = empty(runtime, {pages * state_ring, compress_ratio_, 512}, kScale);
        index_kv_ = empty(runtime, {pages, compressed_page, 128});
    }
    return sparse_kv_->narrow({{0, 0, raw_rows}})->view({pages, page_size, dim_});
}

Tensor Attention::forward(Runtime &runtime, const Tensor &hidden, const Tensor &positions,
                          const Tensor &slots, const Tensor &blocks, const Tensor &cache,
                          const Tensor &input_offsets, const CompressedBatch &compressed,
                          const std::optional<Tensor> &context_lens,
                          const std::vector<RequestRange> &requests) const {
    const auto rows = hidden->size(0);
    Tensor fused;
    if (compression_projection_) {
        fused = layers::linear::dense_projection(runtime, hidden, compression_projection_, std::nullopt);
    }
    const auto low_rank = fused ? fused->narrow({{1, 0, q_rank_}})
                                : layers::linear::dense_projection(runtime, hidden, wq_a_, std::nullopt);
    const auto normalized_q = q_norm_->forward(runtime, low_rank);
    auto raw_q = wq_b_->forward(runtime, normalized_q)->view({rows * heads_, dim_});
    auto q = empty(runtime, raw_q->shape());
    run<infini::ops::RmsNorm>(runtime, raw_q, unit_norm_, epsilon_, q);
    q = q->view({rows, heads_, dim_});
    const auto rotary_dim = dim_ - rotary_.offset;
    rotary_.rope->forward(runtime, q->narrow({{2, rotary_.offset, rotary_dim}}), positions, true);

    const auto kv_input = fused ? fused->narrow({{1, q_rank_, dim_}})
                                : layers::linear::dense_projection(runtime, hidden, wkv_, std::nullopt);
    auto kv = kv_norm_->forward(runtime, kv_input);
    rotary_.rope->forward(runtime, kv->view({rows, 1, dim_})->narrow({{2, rotary_.offset, rotary_dim}}),
                          positions, true);
    run<infini::ops::ScatterPagedKvCache>(runtime, kv, slots, cache);

    auto output = empty(runtime, {rows, heads_, dim_});
    const double softmax_scale = 1.0 / std::sqrt(static_cast<double>(dim_));
    if (compressed_kv_) {
        const auto ratio = static_cast<int64_t>(compress_ratio_);
        const bool csa = compress_ratio_ == 4;
        const size_t main_width = (csa ? 2 : 1) * dim_;
        const size_t main_offset = q_rank_ + dim_;
        const auto pages = static_cast<int64_t>(cache->size(0));
        const auto page_size = static_cast<int64_t>(cache->size(1));
        const size_t topk_width = csa ? 512 : blocks->size(1) * page_size / ratio;
        const auto sparse_width = (window_ + topk_width + 31) / 32 * 32;
        const auto offsets = requests.empty() ? std::optional<Tensor>{} : std::optional<Tensor>{input_offsets};
        const std::optional<Tensor> none;
        const auto state_table = std::optional<Tensor>{compressed.state_blocks};
        auto compress = [&](size_t offset, size_t width, const Tensor &ape, const Tensor &gamma,
                            const Tensor &destination, const Tensor &state) {
            auto keys = fused->narrow({{1, offset, width}});
            auto scores = fused->narrow({{1, offset + width, width}});
            if (runtime.device().type() != runtime::Device::Type::kCambricon) {
                keys = keys->contiguous(runtime);
                scores = scores->contiguous(runtime);
            }
            run<infini::ops::FusedCompressSingleKv>(
                runtime, keys, scores, positions, ape, gamma,
                compression_rope_.sin, compression_rope_.cos, none,
                compressed.slots, destination, none, static_cast<double>(epsilon_),
                csa, false, state, state_table, static_cast<int64_t>(width),
                ratio, offsets, compressed.speculative_tokens);
        };
        compress(main_offset, main_width, compression_ape_, compression_gamma_,
                 compressed_kv_, compression_state_);

        std::optional<Tensor> topk;
        if (csa) {
            const auto index_offset = main_offset + 2 * main_width;
            compress(index_offset, 256, index_ape_, index_gamma_, index_kv_, index_state_);
        }
        if (csa && !compressed.use_all_compressed_rows) {
            const auto index_offset = main_offset + 2 * main_width;
            auto index_q = layers::linear::dense_projection(runtime, normalized_q, index_query_, std::nullopt)->view({rows, 64, 128});
            run<infini::ops::RotaryEmbedding>(
                runtime, positions, index_q, none, compression_rope_.packed,
                int64_t{128}, false, int64_t{64}, false);
            // The orthogonal Hadamard factors in the BF16 indexer cancel in QK.
            const auto weights = fused->narrow({{1, index_offset + 512, 64}})->contiguous(runtime);
            topk = empty(runtime, {rows, topk_width}, DataType::kInt32);
            auto index_lengths = empty(runtime, {rows}, DataType::kInt32);
            run<infini::ops::MaskedIndexerSelectPagedKv>(
                runtime, index_q, index_kv_, weights, blocks, offsets, positions,
                static_cast<int64_t>(topk_width), 1.0 / std::sqrt(128.0), *topk,
                index_lengths, ratio);
        }
        auto indices = compressed.shared_indices;
        auto lengths = compressed.shared_lengths;
        if (!indices) {
            indices = empty(runtime, {rows, 1, sparse_width}, DataType::kInt32);
            lengths = empty(runtime, {rows}, DataType::kInt32);
            auto unused_slots = empty(runtime, {rows}, DataType::kInt32);
            run<infini::ops::CombineTopkSwaIndices>(
                runtime, positions, topk, offsets, blocks, pages, page_size,
                static_cast<int64_t>(window_), ratio, indices, lengths, unused_slots);
        }
        if (requests.empty()) {
            const auto pages_of_tokens = sparse_kv_->view({sparse_kv_->size(0), 1, 1, dim_});
            const auto tables = indices->view({rows, sparse_width});
            execution::submit<infini::ops::SingleQueryCachedKvAttn, true>(
                runtime, infini::ops::SingleQueryCachedKvAttn::DefaultConfig(runtime.device().type()),
                q->view({rows, 1, heads_, dim_}), pages_of_tokens, pages_of_tokens, tables,
                lengths, int64_t{-1}, softmax_scale, std::optional<Tensor>{sink_},
                std::vector<double>{}, output->view({rows, 1, heads_, dim_}));
        } else {
            auto max_logits = empty(runtime, {rows, heads_}, kScale);
            auto lse = empty(runtime, {rows, heads_}, kScale);
            run<infini::ops::FlashMlaSparseFwd>(
                runtime, q, sparse_kv_, indices, softmax_scale, static_cast<int64_t>(dim_),
                std::optional<Tensor>{sink_}, std::optional<Tensor>{lengths}, output, max_logits, lse);
        }
        run<infini::ops::RotaryEmbedding>(
            runtime, positions, output, none, compression_rope_.packed,
            static_cast<int64_t>(dim_), false, static_cast<int64_t>(rotary_.offset), true);
    } else if (!requests.empty() && compressed.window_rope) {
        auto max_logits = empty(runtime, {rows, heads_}, kScale);
        auto lse = empty(runtime, {rows, heads_}, kScale);
        auto raw_cache = cache->view({cache->size(0) * cache->size(1), 1, dim_});
        run<infini::ops::FlashMlaSparseFwd>(
            runtime, q, raw_cache, compressed.shared_indices, softmax_scale, static_cast<int64_t>(dim_),
            std::optional<Tensor>{sink_}, std::optional<Tensor>{compressed.shared_lengths}, output, max_logits, lse);
        run<infini::ops::RotaryEmbedding>(
            runtime, positions, output, std::optional<Tensor>{}, compressed.window_rope,
            static_cast<int64_t>(dim_), false, static_cast<int64_t>(rotary_.offset), true);
    } else if (requests.empty() && context_lens && (*context_lens)->device() == runtime.device() && window_ > 0 && window_ <= 256 && window_ <= cache->size(1) && blocks->dtype() == DataType::kInt32) {
        const auto paged = cache->view({cache->size(0), cache->size(1), 1, dim_});
        run<infini::ops::SingleQueryCachedKvAttn>(
            runtime, q->view({rows, 1, heads_, dim_}), paged, paged, blocks,
            *context_lens, static_cast<int64_t>(window_ - 1), softmax_scale,
            std::optional<Tensor>{sink_}, rotary_.frequencies,
            output->view({rows, 1, heads_, dim_}));
    } else if (requests.empty()) {
        // Decode uses a fixed-width buffer per request. The live positions and
        // block table identify valid rows on-device, including during replay.
        auto keys = empty(runtime, {rows, window_, dim_});
        run<infini::ops::GatherPagedKvCache>(
            runtime, cache, blocks, int64_t{0}, keys, std::optional<Tensor>{positions});
        run<infini::ops::SlidingWindowMla>(
            runtime, q->view({rows, 1, heads_, dim_}),
            keys->view({rows, window_, 1, dim_}), sink_, positions->view({rows, 1}),
            std::optional<Tensor>{}, static_cast<int64_t>(window_), softmax_scale,
            rotary_.frequencies, output->view({rows, 1, heads_, dim_}));
    } else {
        for (size_t i = 0; i < requests.size();) {
            const auto first = requests[i];
            size_t end = i + 1;
            while (end < requests.size() && requests[end].length == first.length && requests[end].past == first.past) {
                ++end;
            }
            const auto batch = end - i;
            const auto start = first.past >= window_ ? first.past - window_ + 1 : 0;
            const auto key_len = first.past + first.length - start;
            auto key = first.past == 0
                         ? kv->narrow({{0, first.token, batch * first.length}})->view({batch, key_len, 1, dim_})
                         : empty(runtime, {batch, key_len, dim_});
            if (first.past != 0) {
                const auto table = blocks->narrow({{0, i, batch}});
                run<infini::ops::GatherPagedKvCache>(runtime, cache, table, static_cast<int64_t>(start), key, std::optional<Tensor>{});
                key = key->view({batch, key_len, 1, dim_});
            }
            const auto query = q->narrow({{0, first.token, batch * first.length}})
                                   ->view({batch, first.length, heads_, dim_});
            const auto out = output->narrow({{0, first.token, batch * first.length}})
                                 ->view({batch, first.length, heads_, dim_});
            run<infini::ops::SlidingWindowMla>(
                runtime, query, key, sink_, positions->narrow({{0, first.token, first.length}}),
                std::optional<Tensor>{}, static_cast<int64_t>(window_),
                softmax_scale, rotary_.frequencies, out);
            i = end;
        }
    }

    auto projected = wo_b_->forward(runtime, wo_a_->forward(runtime, output->view({rows, heads_ * dim_})));
    if (comm_) {
        engine::distributed::allreduce_(runtime, projected, projected, infinicclSum, comm_);
    }
    return projected;
}

} // namespace infinilm::models::deepseek_v4
