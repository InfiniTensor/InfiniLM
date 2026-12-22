#include "deepseek_v4_attention.hpp"
#include "deepseek_v4_decoder.hpp"
#include "deepseek_v4_moe.hpp"
#include "model_factory.hpp"

#include "global_state/forward_context.hpp"
#include "layers/embedding/embedding.hpp"
#include "layers/linear/dense.hpp"
#include "models/infinilm_model.hpp"
#include "models/models_registry.hpp"
#include <algorithm>
#include <array>
#include <base/add.h>
#include <base/argmax.h>
#include <base/build_compressed_slot_mapping.h>
#include <base/combine_topk_swa_indices.h>
#include <base/flash_mla_sparse_fwd.h>
#include <base/fused_compress_single_kv.h>
#include <base/fused_mhc.h>
#include <base/hc_head_reduce_from_mix.h>
#include <base/mhc_post.h>
#include <base/mhc_pre_from_mix.h>
#include <base/mhc_rms_scale.h>
#include <base/paged_indexer_metadata.h>
#include <base/select_mtp_rows.h>
#include <base/vocab_parallel_argmax_infinilm.h>
#include <cmath>
#include <cstdlib>

namespace infinilm::models::deepseek_v4 {
namespace {

CompressionRope make_compression_rope(Runtime &runtime, size_t rows, const std::vector<double> &frequencies) {
    if (frequencies.size() != 32) {
        throw std::invalid_argument("C128 compressor requires 64 rotary channels");
    }
    auto sin = empty(runtime, {rows, 32}, kScale);
    auto cos = empty(runtime, {rows, 32}, kScale);
    auto packed = empty(runtime, {rows, 64}, kScale);
    std::vector<float> sin_host(rows * 32), cos_host(rows * 32), packed_host(rows * 64);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t j = 0; j < 32; ++j) {
            const auto angle = static_cast<float>(row) * static_cast<float>(frequencies[j]);
            sin_host[row * 32 + j] = packed_host[row * 64 + 32 + j] = std::sin(angle);
            cos_host[row * 32 + j] = packed_host[row * 64 + j] = std::cos(angle);
        }
    }
    runtime.memcpyH2D(sin->data(), sin_host.data(), sin->nbytes(), false);
    runtime.memcpyH2D(cos->data(), cos_host.data(), cos->nbytes(), false);
    runtime.memcpyH2D(packed->data(), packed_host.data(), packed->nbytes(), false);
    return {sin, cos, packed};
}

std::vector<int64_t> read_indices(Runtime &runtime, const Tensor &tensor) {
    const auto host = tensor->device().type() == runtime::Device::Type::kCpu
                        ? tensor
                        : tensor->contiguous(runtime)->to(runtime, runtime::Device{runtime::Device::Type::kCpu});
    if (host->dtype() == DataType::kInt32) {
        const auto *data = reinterpret_cast<const int32_t *>(host->data());
        return {data, data + host->numel()};
    }
    if (host->dtype() == DataType::kInt64) {
        const auto *data = reinterpret_cast<const int64_t *>(host->data());
        return {data, data + host->numel()};
    }
    throw std::invalid_argument("DeepSeek V4 request metadata requires integer indices");
}

struct HcState {
    Tensor residual, output, post, comb;

    Tensor materialize(Runtime &runtime) const {
        if (!output) {
            return residual;
        }
        auto result = empty(runtime, residual->shape());
        run<infini::ops::MhcPost>(
            runtime, output->view({1, output->size(0), output->size(1)}),
            residual, post, comb, result);
        return result;
    }
};

struct HcInput {
    Tensor normalized, residual, post, comb;
};

class HcMixer final {
public:
    HcMixer(Tensor base, Tensor fn, Tensor scale, double norm_epsilon,
            double hc_epsilon, size_t sinkhorn_iterations)
        : base_(std::move(base)), fn_(std::move(fn)), scale_(std::move(scale)),
          norm_epsilon_(norm_epsilon), hc_epsilon_(hc_epsilon),
          sinkhorn_iterations_(sinkhorn_iterations) {}

    Tensor projection(Runtime &runtime, const Tensor &streams) const {
        const auto rows = streams->size(1);
        const auto flat = streams->view({rows, streams->size(2) * streams->size(3)});
        const auto raw = layers::linear::dense_projection(runtime, flat, fn_, std::nullopt)
                             ->view({1, rows, fn_->size(0)});
        auto normalized = empty(runtime, raw->shape());
        run<infini::ops::MhcRmsScale>(runtime, streams, raw, norm_epsilon_, normalized);
        return normalized;
    }

    HcInput prepare(Runtime &runtime, const HcState &state,
                    const layers::RMSNorm &norm, bool fused) const {
        const auto rows = state.residual->size(1), hidden = state.residual->size(3);
        const auto mix_type = fused ? kScale : kActivation;
        auto post = empty(runtime, {1, rows, 4, 1}, mix_type);
        auto comb = empty(runtime, {1, rows, 4, 4}, mix_type);
        if (fused && state.output) {
            auto residual = empty(runtime, state.residual->shape());
            auto normalized = empty(runtime, {rows, hidden});
            run<infini::ops::FusedMhc>(
                runtime, state.output, state.residual->view({rows, 4, hidden}),
                state.post->view({rows, 4}), state.comb->view({rows, 4, 4}),
                fn_, scale_, base_, norm.weight(), static_cast<int64_t>(sinkhorn_iterations_),
                hc_epsilon_, normalized, residual->view({rows, 4, hidden}),
                post->view({rows, 4}), comb->view({rows, 4, 4}));
            return {normalized, residual, post, comb};
        }
        auto streams = state.materialize(runtime);
        auto collapsed = empty(runtime, {1, rows, hidden});
        run<infini::ops::MhcPreFromMix>(
            runtime, streams, projection(runtime, streams), scale_, base_,
            hc_epsilon_, hc_epsilon_, 2.0, static_cast<int64_t>(sinkhorn_iterations_),
            post, comb, collapsed);
        return {norm.forward(runtime, collapsed->view({rows, hidden})), streams, post, comb};
    }

    Tensor head(Runtime &runtime, const Tensor &streams) const {
        auto head = empty(runtime, {1, streams->size(1), streams->size(3)});
        run<infini::ops::HcHeadReduceFromMix>(
            runtime, streams, projection(runtime, streams), base_, scale_, hc_epsilon_, head);
        return head;
    }

private:
    Tensor base_, fn_, scale_;
    double norm_epsilon_, hc_epsilon_;
    size_t sinkhorn_iterations_;
};

class Block final : public ModelWeights {
public:
    Block(Runtime &runtime, const config::ModelConfig &cfg, size_t layer,
          const engine::distributed::RankInfo &rank, RotaryTables rotary, size_t compress_ratio)
        : attn_(bind_child("attn", std::make_shared<Attention>(runtime, cfg, rank, std::move(rotary), compress_ratio))),
          experts_(bind_child("ffn", std::make_shared<Moe>(runtime, cfg, layer, rank))),
          attn_norm_(bind_child("attn_norm", std::make_shared<layers::RMSNorm>(
                                                 runtime, cfg.get<size_t>("hidden_size"), cfg.get<double>("rms_norm_eps"), kActivation))),
          ffn_norm_(bind_child("ffn_norm", std::make_shared<layers::RMSNorm>(
                                               runtime, cfg.get<size_t>("hidden_size"), cfg.get<double>("rms_norm_eps"), kActivation))),
          attn_mix_(bind_mixer(runtime, cfg, "hc_attn")),
          ffn_mix_(bind_mixer(runtime, cfg, "hc_ffn")) {}

    Tensor reset_cache(Runtime &runtime, size_t pages, size_t page_size, CompressionRope tables) {
        attn_->set_compression_rope(std::move(tables));
        return attn_->reset_cache(runtime, pages, page_size);
    }

    HcState forward(Runtime &runtime, const HcState &state, const Tensor &tokens,
                    const Tensor &positions, const Tensor &slots, const Tensor &blocks,
                    const Tensor &cache, const Tensor &input_offsets, const CompressedBatch &compressed,
                    const std::optional<Tensor> &context_lens, const std::vector<RequestRange> &requests,
                    bool fused_mhc) const {
        return forward_decoder_layer(
            state,
            [&](Sublayer branch, const HcState &input) {
                if (branch == Sublayer::Attention) {
                    return attn_mix_.prepare(runtime, input, *attn_norm_, fused_mhc);
                }
                return ffn_mix_.prepare(runtime, input, *ffn_norm_, fused_mhc);
            },
            [&](const HcInput &input) {
                return attn_->forward(runtime, input.normalized, positions, slots, blocks, cache,
                                      input_offsets, compressed, context_lens, requests);
            },
            [&](const HcInput &input) {
                return experts_->forward(runtime, input.normalized, tokens);
            },
            // Carry post coefficients into the next pre step to preserve fused mHC.
            [](Sublayer, const HcState &, const HcInput &input, const Tensor &output) {
                return HcState{input.residual, output, input.post, input.comb};
            });
    }

private:
    HcMixer bind_mixer(Runtime &runtime, const config::ModelConfig &cfg, const std::string &prefix) {
        auto base = bind_weight(prefix + "_base", Weight(runtime, {24}, kScale));
        auto fn = bind_weight(prefix + "_fn", Weight(runtime, {24, 4 * cfg.get<size_t>("hidden_size")}, kActivation));
        auto scale = bind_weight(prefix + "_scale", Weight(runtime, {3}, kScale));
        return HcMixer(std::move(base), std::move(fn), std::move(scale),
                       cfg.get<double>("rms_norm_eps"), cfg.get<double>("hc_eps"),
                       cfg.get<size_t>("hc_sinkhorn_iters"));
    }

    std::shared_ptr<Attention> attn_;
    std::shared_ptr<Moe> experts_;
    std::shared_ptr<layers::RMSNorm> attn_norm_, ffn_norm_;
    HcMixer attn_mix_, ffn_mix_;
};

class DeepseekV4ForCausalLM final : public InfinilmModel {
public:
    DeepseekV4ForCausalLM(Runtime &runtime, std::shared_ptr<config::ModelConfig> cfg,
                          const engine::distributed::RankInfo &rank,
                          backends::AttentionBackend backend,
                          const layers::moe::EPConfig &ep) {
        models::validate_runtime_construction(cfg, runtime, rank);
        model_config_ = std::move(cfg);
        const auto &config = *model_config_;
        hidden_ = config.get<size_t>("hidden_size");
        window_ = config.get<size_t>("sliding_window");
        dim_ = config.get<size_t>("head_dim");
        vocab_ = config.get<size_t>("vocab_size");
        tp_size_ = rank.tp_size;
        tp_rank_ = rank.tp_rank;
        tp_comm_ = rank.comm;
        const auto layers = config.get<size_t>("num_hidden_layers");
        const auto ratios = config.get<std::vector<int>>("compress_ratios");
        const auto target = runtime.device().type();
        if (infini::ops::FlashMlaSparseFwd::active_implementation_indices(target).empty()
            || infini::ops::FusedCompressSingleKv::active_implementation_indices(target).empty()
            || backend != backends::AttentionBackend::PAGED_ATTN || rank.pp_size != 1 || rank.tp_size != 8 || config.get<size_t>("o_groups") != 8 || config.get<size_t>("n_routed_experts") % rank.tp_size != 0 || config.get<size_t>("num_attention_heads") % rank.tp_size != 0 || (ep.backend != layers::moe::EPBackend::Disabled && (ep.backend != layers::moe::EPBackend::LocalAllReduce || ep.ep_size != static_cast<size_t>(rank.tp_size))) || config.get_dtype() != kActivation || config.get<size_t>("hc_mult") != 4 || hidden_ != 4096 || dim_ != 512 || config.get<size_t>("num_key_value_heads") != 1 || layers == 0 || ratios.size() < layers || vocab_ % tp_size_ != 0 || !tp_comm_) {
            throw std::invalid_argument("DeepSeek V4 W8A8 requires sparse FlashMLA, KV compression, TP8, paged attention and four HC streams");
        }

        try {
            embed_ = bind_child("embed", std::make_shared<layers::Embedding>(
                                             runtime, vocab_, hidden_, std::nullopt, kActivation));
            norm_ = bind_child("norm", std::make_shared<layers::RMSNorm>(
                                           runtime, hidden_, config.get<double>("rms_norm_eps"), kActivation));
            lm_head_ = bind_weight("head.weight", Weight(runtime, {vocab_, hidden_}, kActivation,
                                                         0, rank.tp_rank, tp_size_));
            auto base = bind_weight("hc_head_base", Weight(runtime, {4}, kScale));
            auto fn = bind_weight("hc_head_fn", Weight(runtime, {4, 4 * hidden_}, kActivation));
            auto scale = bind_weight("hc_head_scale", Weight(runtime, {1}, kScale));
            head_mix_.emplace(std::move(base), std::move(fn), std::move(scale), config.get<double>("hc_eps"),
                              config.get<double>("hc_eps"), 1);
            const auto rotary = make_rotary_tables(runtime, config, false);
            const auto yarn = make_rotary_tables(runtime, config, true);
            if (std::getenv("INFINILM_DSV4_SPARSE_WINDOW")) {
                window_frequencies_ = rotary.frequencies;
            }
            if (const auto *mtp = std::getenv("INFINILM_DSV4_MTP"); mtp && std::string(mtp) == "1") {
                if (const char *enabled = std::getenv("INFINILM_DSV4_RECURRENT"); enabled && std::string(enabled) == "1") {
                    recurrent_ = !infini::ops::SelectMtpRows::active_implementation_indices(target).empty();
                    if (!recurrent_) {
                        throw std::invalid_argument("Recurrent MTP requires the SelectMtpRows operator");
                    }
                }
                if (const auto *pairs = std::getenv("INFINILM_DSV4_SINGLE_DRAFT"); pairs && std::string(pairs) == "1") {
                    if (recurrent_) {
                        throw std::invalid_argument("Single-draft and recurrent MTP are mutually exclusive");
                    }
                    single_draft_ = true;
                }
                draft_ = bind_child("mtp.0", std::make_shared<Block>(runtime, config, layers, rank, rotary, 0));
                auto norm = [&](const std::string &name) {
                    return bind_child("mtp.0." + name, std::make_shared<layers::RMSNorm>(
                                                           runtime, hidden_, config.get<double>("rms_norm_eps"), kActivation));
                };
                draft_enorm_ = norm("enorm");
                draft_hnorm_ = norm("hnorm");
                draft_norm_ = norm("norm");
                draft_e_ = bind_child("mtp.0.e_proj", std::make_shared<SmoothProjection>(runtime, hidden_, hidden_, -1, 0, 1));
                draft_h_ = bind_child("mtp.0.h_proj", std::make_shared<SmoothProjection>(runtime, hidden_, hidden_, -1, 0, 1));
                auto dbase = bind_weight("mtp.0.hc_head_base", Weight(runtime, {4}, kScale));
                auto dfn = bind_weight("mtp.0.hc_head_fn", Weight(runtime, {4, 4 * hidden_}, kActivation));
                auto dscale = bind_weight("mtp.0.hc_head_scale", Weight(runtime, {1}, kScale));
                draft_mix_.emplace(dbase, dfn, dscale, config.get<double>("hc_eps"), config.get<double>("hc_eps"), 1);
            }
            const bool full = std::getenv("INFINILM_DSV4_FULL_PAGED") != nullptr;
            if (full || std::getenv("INFINILM_DSV4_C128_PAGED")) {
                compression_frequencies_ = yarn.frequencies;
            }
            for (size_t i = 0; i < layers; ++i) {
                const size_t ratio = !compression_frequencies_.empty() && (ratios[i] == 128 || (full && ratios[i] == 4))
                                       ? static_cast<size_t>(ratios[i])
                                       : 0;
                active_ratios_.push_back(ratio);
                blocks_.push_back(bind_child("layers." + std::to_string(i),
                                             std::make_shared<Block>(runtime, config, i, rank, ratios[i] > 1 ? yarn : rotary, ratio)));
            }
        } catch (...) {
            runtime.syncStream();
            throw;
        }
    }

    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &ctx,
                     backends::AttentionBackend backend,
                     const engine::distributed::RankInfo &rank) override {
        auto &runtime = ctx.require_runtime();
        const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(config);
        if (!config) {
            for (const auto &block : blocks_) {
                block->reset_cache(runtime, 0, 0, {});
            }
            draft_cache_.reset();
            window_rope_.reset();
            cache_config_.reset();
            ctx.kv_cache_vec.clear();
            return;
        }
        if (!paged || backend != backends::AttentionBackend::PAGED_ATTN || rank.device != runtime.device()) {
            throw std::invalid_argument("DeepSeek V4 requires the worker's paged KV cache");
        }
        if (draft_) {
            draft_cache_ = draft_->reset_cache(runtime, paged->num_blocks(), paged->block_size(), {});
        }
        if (!window_frequencies_.empty()) {
            window_rope_ = make_compression_rope(runtime, paged->num_blocks() * paged->block_size(), window_frequencies_).packed;
        }
        std::vector<Tensor> caches;
        const auto tables = compression_frequencies_.empty()
                              ? CompressionRope{}
                              : make_compression_rope(runtime, paged->num_blocks() * paged->block_size(), compression_frequencies_);
        for (const auto &block : blocks_) {
            caches.push_back(block->reset_cache(runtime, paged->num_blocks(), paged->block_size(), tables));
        }
        ctx.kv_cache_vec = std::move(caches);
        cache_config_ = config->unique_copy();
    }

    bool supports_kv_only_prepare() const override { return true; }

    std::vector<Tensor> paged_prepare_write_views(
        const global_state::ForwardContext &context, size_t prepare_blocks) const override {
        const auto &runtime = context.require_runtime();
        const auto *config = dynamic_cast<const cache::PagedKVCacheConfig *>(get_cache_config());
        if (!config || prepare_blocks == 0 || prepare_blocks > config->num_blocks() || context.kv_cache_vec.size() != blocks_.size()) {
            throw std::invalid_argument("DeepSeek V4 graph preparation requires the paged latent cache");
        }
        std::vector<Tensor> views;
        views.reserve(context.kv_cache_vec.size());
        const Shape expected{config->num_blocks(), config->block_size(), dim_};
        for (const auto &kv : context.kv_cache_vec) {
            if (!kv || kv->device() != runtime.device() || kv->shape() != expected || kv->dtype() != kActivation || !kv->is_contiguous()) {
                throw std::invalid_argument("DeepSeek V4 has an invalid paged latent cache");
            }
            views.push_back(kv->narrow({{0, 0, prepare_blocks}, {1, 0, 1}}));
        }
        return views;
    }

    Output forward(const Input &input, global_state::ForwardContext &ctx) const override {
        auto &runtime = ctx.require_runtime();
        if (!input.input_ids || !input.position_ids || !input.slot_mapping || !input.block_tables || !input.input_offsets || ctx.kv_cache_vec.size() != blocks_.size()) {
            throw std::invalid_argument("DeepSeek V4 requires paged input metadata");
        }
        const size_t rows = (*input.input_ids)->numel();
        const auto tokens = (*input.input_ids)->view({rows});
        const auto positions = (*input.position_ids)->view({rows});
        const auto slots = (*input.slot_mapping)->view({rows});
        const auto &tables = *input.block_tables;
        const auto batch = tables->size(0);
        if (tables->ndim() != 2 || batch == 0 || batch > rows || (*input.input_offsets)->numel() != batch + 1) {
            throw std::invalid_argument("DeepSeek V4 packed input lengths are inconsistent");
        }

        // The scheduler gives each active request at least one packed token.
        // Equal token and request counts therefore describe one token per row.
        const bool decode = rows == batch;
        std::vector<RequestRange> requests;
        if (!decode) {
            if (!input.past_sequence_lengths) {
                throw std::invalid_argument("DeepSeek V4 prefill requires past sequence lengths");
            }
            const auto offsets = read_indices(runtime, *input.input_offsets);
            const auto past = read_indices(runtime, *input.past_sequence_lengths);
            if (past.size() != batch || offsets.front() != 0 || offsets.back() != static_cast<int64_t>(rows)) {
                throw std::invalid_argument("DeepSeek V4 packed input lengths are inconsistent");
            }
            requests.reserve(batch);
            for (size_t i = 0; i < batch; ++i) {
                if (past[i] < 0 || offsets[i] < 0 || offsets[i + 1] <= offsets[i] || offsets[i + 1] > static_cast<int64_t>(rows)) {
                    throw std::invalid_argument("DeepSeek V4 packed request range is invalid");
                }
                requests.push_back({static_cast<size_t>(offsets[i]),
                                    static_cast<size_t>(offsets[i + 1] - offsets[i]),
                                    static_cast<size_t>(past[i])});
            }
        }

        std::array<CompressedBatch, 3> compressed_batches;
        if (!compression_frequencies_.empty()) {
            const auto pages = static_cast<int64_t>(ctx.kv_cache_vec.front()->size(0));
            const auto page_size = static_cast<int64_t>(ctx.kv_cache_vec.front()->size(1));
            const auto offsets = decode ? std::optional<Tensor>{} : input.input_offsets;
            if (!decode && window_rope_ && window_ == 128 && page_size % 4 == 0) {
                // With an output width equal to the window, no compressed rows
                // are appended. All plain attention layers share this table.
                auto &window = compressed_batches[0];
                window.shared_indices = empty(runtime, {rows, 1, window_}, DataType::kInt32);
                window.shared_lengths = empty(runtime, {rows}, DataType::kInt32);
                window.window_rope = window_rope_;
                auto slots_unused = empty(runtime, {rows}, DataType::kInt32);
                run<infini::ops::CombineTopkSwaIndices>(
                    runtime, positions, std::optional<Tensor>{}, offsets, tables,
                    pages, page_size, static_cast<int64_t>(window_), int64_t{4},
                    window.shared_indices, window.shared_lengths, slots_unused);
            }
            for (const size_t ratio : {size_t{4}, size_t{128}}) {
                if (std::find(active_ratios_.begin(), active_ratios_.end(), ratio) == active_ratios_.end()) {
                    continue;
                }
                auto &metadata = compressed_batches[ratio == 4 ? 1 : 2];
                // Keep all writes for one request on the same task. When the
                // scheduler guarantees aligned pairs, independent requests can
                // update the compressor state concurrently.
                if (draft_) {
                    metadata.speculative_tokens = single_draft_ ? 1 : (recurrent_ ? 2 : 3);
                }
                // Below the indexer's capacity every emitted C4 row is selected.
                const size_t index_capacity = 4 * 512;
                metadata.use_all_compressed_rows = ratio == 4 && (decode ? input.logical_kv_upper_bound != 0 && input.logical_kv_upper_bound <= index_capacity : std::all_of(requests.begin(), requests.end(), [index_capacity](const auto &request) {
                                                       return request.past + request.length <= index_capacity;
                                                   }));
                // Every indexed decode layer sees the same logical page layout
                // and visible lengths. Regenerate them once per graph replay.
                if (decode && ratio == 4 && !metadata.use_all_compressed_rows && page_size == 256 && !infini::ops::PagedIndexerMetadata::active_implementation_indices(runtime.device().type()).empty()) {
                    metadata.index_pages = empty(runtime, {rows, tables->size(1)}, DataType::kInt32);
                    metadata.index_contexts = empty(runtime, {rows}, DataType::kInt32);
                    run<infini::ops::PagedIndexerMetadata>(runtime, positions,
                                                           *metadata.index_pages, *metadata.index_contexts);
                }
                // With one query per owner the per-row tables can be partitioned
                // along with Q. Every rank still updates its full replica of KV.
                if (decode && metadata.index_pages && tp_size_ > 1 && rows >= 2 * tp_size_ && rows % tp_size_ == 0 && std::getenv("INFINILM_V4_SHARD_DECODE_INDEX")) {
                    metadata.index_rows = rows / tp_size_;
                    metadata.index_first = tp_rank_ * metadata.index_rows;
                    metadata.index_pages = (*metadata.index_pages)->narrow({{0, metadata.index_first, metadata.index_rows}});
                    metadata.index_contexts = (*metadata.index_contexts)->narrow({{0, metadata.index_first, metadata.index_rows}});
                }
                // The C4 indexer has identical weights and cache on every rank.
                // Partition only query rows. Keep the full block table and cap
                // the packed offsets at both ends of this rank's interval.
                if (ratio == 4 && !decode && !metadata.use_all_compressed_rows && rows % tp_size_ == 0 && rows / tp_size_ >= 128 && rows <= static_cast<size_t>(INT32_MAX) && std::getenv("INFINILM_V4_SHARD_PREFILL_INDEX")) {
                    metadata.index_rows = rows / tp_size_;
                    metadata.index_first = tp_rank_ * metadata.index_rows;
                    std::vector<int32_t> local(batch + 1);
                    const auto lo = metadata.index_first;
                    const auto hi = lo + metadata.index_rows;
                    for (size_t i = 0; i < batch; ++i) {
                        const auto end = requests[i].token + requests[i].length;
                        local[i + 1] = static_cast<int32_t>(std::clamp(end, lo, hi) - lo);
                    }
                    metadata.local_index_offsets = empty(runtime, {batch + 1}, DataType::kInt32);
                    runtime.memcpyH2D(metadata.local_index_offsets->data(), local.data(),
                                      metadata.local_index_offsets->nbytes(), false);
                }
                metadata.slots = empty(runtime, {rows}, DataType::kInt32);
                metadata.state_blocks = empty(runtime, {batch, tables->size(1) * page_size / ratio}, DataType::kInt32);
                run<infini::ops::BuildCompressedSlotMapping>(
                    runtime, positions, tables, offsets, pages, page_size,
                    static_cast<int64_t>(ratio), metadata.slots, metadata.state_blocks);
                if (ratio == 128 || metadata.use_all_compressed_rows) {
                    const auto topk_width = ratio == 4 ? size_t{512} : tables->size(1) * page_size / ratio;
                    const auto sparse_width = (window_ + topk_width + 31) / 32 * 32;
                    metadata.shared_indices = empty(runtime, {rows, 1, sparse_width}, DataType::kInt32);
                    metadata.shared_lengths = empty(runtime, {rows}, DataType::kInt32);
                    auto unused_slots = empty(runtime, {rows}, DataType::kInt32);
                    run<infini::ops::CombineTopkSwaIndices>(
                        runtime, positions, std::optional<Tensor>{}, offsets, tables,
                        pages, page_size, static_cast<int64_t>(window_), static_cast<int64_t>(ratio),
                        metadata.shared_indices, metadata.shared_lengths, unused_slots);
                }
            }
        }

        auto embeddings = embed_->forward(runtime, tokens)->view({1, rows, 1, hidden_});
        auto stream = empty(runtime, {1, rows, 4, hidden_});
        for (size_t hc = 0; hc < 4; ++hc) {
            stream->narrow({{2, hc, 1}})->copy_from(runtime, embeddings);
        }
        const bool fused_mhc = (decode || std::getenv("INFINILM_DSV4_PREFILL_MHC")) && std::getenv("INFINILM_DSV4_FUSED_MHC");
        HcState state{std::move(stream), {}, {}, {}};
        state = forward_decoder_layers(state, blocks_.size(), [&](size_t i, const HcState &hidden) {
            return blocks_[i]->forward(runtime, hidden, tokens, positions, slots,
                                       *input.block_tables, ctx.kv_cache_vec[i],
                                       *input.input_offsets,
                                       compressed_batches[active_ratios_[i] == 4 ? 1 : active_ratios_[i] == 128 ? 2
                                                                                                                : 0],
                                       input.total_sequence_lengths, requests, fused_mhc);
        });

        stream = state.materialize(runtime);
        auto last_rows = [&](Tensor stream) {
            if (!input.sample_all_positions && !decode) {
                auto last = empty(runtime, {1, batch, stream->size(2), hidden_});
                for (size_t i = 0; i < batch; ++i) {
                    const auto &request = requests[i];
                    const auto index = request.token + request.length - 1;
                    last->narrow({{1, i, 1}})->copy_from(runtime, stream->narrow({{1, index, 1}}));
                }
                stream = std::move(last);
            }
            return stream;
        };
        auto project = [&](const Tensor &hidden) {
            auto local_logits = layers::linear::dense_projection(runtime, hidden, lm_head_, std::nullopt);
            const auto logit_rows = local_logits->size(1), local_vocab = local_logits->size(2);
            auto gathered = empty(runtime, {tp_size_, logit_rows, local_vocab});
            engine::distributed::allgather_(runtime, gathered, local_logits, tp_comm_);
            auto logits = gathered->permute({1, 0, 2})->contiguous(runtime)->view({1, logit_rows, vocab_});
            return logits;
        };
        const bool shard_draft = single_draft_ && std::getenv("INFINILM_DSV4_SHARD_DRAFT")
                              && !infini::ops::VocabParallelArgmaxInfinilm::active_implementation_indices(runtime.device().type()).empty();
        const auto select_sharded = [&](const Tensor &local) {
            // Only exchange the winning score and ID per vocabulary shard.
            const auto width = vocab_ / tp_size_;
            const auto count = local->numel() / width;
            auto scores = local->view({count, width});
            auto ids = empty(runtime, {count}, DataType::kInt64);
            run<infini::ops::Argmax>(runtime, scores, std::optional<int64_t>{-1}, false, ids);
            auto pairs = empty(runtime, {count, tp_size_, 2}, DataType::kFloat32);
            using Select = infini::ops::VocabParallelArgmaxInfinilm;
            run<Select>(runtime, scores, ids, static_cast<int64_t>(tp_rank_), pairs);
            engine::distributed::allreduce_(runtime, pairs, pairs, infinicclSum, tp_comm_);
            run<Select>(runtime, pairs, static_cast<int64_t>(width), ids);
            return ids;
        };
        const bool target_only = draft_ && shard_draft && decode && runtime.isGraphRecording()
                              && std::getenv("INFINILM_DSV4_SHARD_TARGET");
        auto head = norm_->forward(runtime, head_mix_->head(runtime, last_rows(stream)));
        auto logits = target_only ? layers::linear::dense_projection(runtime, head, lm_head_, std::nullopt)
                                  : project(head);
        if (!draft_) {
            return {logits, {}};
        }
        if (input.sample_all_positions) {
            throw std::invalid_argument("V4 MTP expects greedy last-row sampling");
        }
        auto select_ids = [&](const Tensor &scores) {
            const size_t count = scores->numel() / vocab_;
            auto ids = empty(runtime, {count}, DataType::kInt64);
            run<infini::ops::Argmax>(runtime, scores->view({count, vocab_}), std::optional<int64_t>{-1}, false, ids);
            return ids;
        };
        auto next = target_only ? select_sharded(logits) : select_ids(logits);
        if (!decode) {
            auto shifted = empty(runtime, {rows}, DataType::kInt64);
            for (size_t i = 0; i < batch; ++i) {
                const auto &r = requests[i];
                if (r.length > 1) {
                    shifted->narrow({{0, r.token, r.length - 1}})->copy_from(runtime, tokens->narrow({{0, r.token + 1, r.length - 1}}));
                }
                shifted->narrow({{0, r.token + r.length - 1, 1}})->copy_from(runtime, next->narrow({{0, i, 1}}));
            }
            next = shifted;
        }
        auto advance = [&](const Tensor &next, const Tensor &stream, const Tensor &positions,
                           const Tensor &slots, const Tensor &tables, const Tensor &offsets,
                           const std::optional<Tensor> &lengths, const Tensor &cache) {
            const auto rows = next->numel();
            auto e = embed_->forward(runtime, next)->view({rows, hidden_});
            // The shifted MTP input masks the embedding at absolute position zero.
            for (const auto &request : requests) {
                if (request.past == 0) {
                    auto first = e->narrow({{0, request.token, 1}});
                    runtime.setDeviceMemoryAsync(first->data(), 0, first->nbytes(), runtime.stream());
                }
            }
            auto ep = draft_e_->forward(runtime, draft_enorm_->forward(runtime, e))->view({rows, 1, hidden_});
            auto hp = draft_h_->forward(runtime, draft_hnorm_->forward(runtime, stream->view({rows * 4, hidden_})))->view({rows, 4, hidden_});
            auto mixed = empty(runtime, {rows, 4, hidden_});
            // Materialize the four channels to keep the MLU add on its vector path.
            auto expanded = empty(runtime, {rows, 4, hidden_});
            for (size_t hc = 0; hc < 4; ++hc) {
                expanded->narrow({{1, hc, 1}})->copy_from(runtime, ep);
            }
            run<infini::ops::Add>(runtime, hp, expanded, mixed);
            HcState initial{mixed->view({1, rows, 4, hidden_}), {}, {}, {}};
            auto draft = draft_->forward(runtime, initial, next, positions, slots, tables, cache, offsets, compressed_batches[0], lengths, requests, fused_mhc);
            return draft.materialize(runtime);
        };
        auto predict = [&](const Tensor &h) {
            auto norm = draft_norm_->forward(runtime, draft_mix_->head(runtime, h));
            if (!shard_draft) {
                return select_ids(project(norm));
            }
            return select_sharded(layers::linear::dense_projection(runtime, norm, lm_head_, std::nullopt));
        };
        auto hidden = advance(next, stream, positions, slots, tables, *input.input_offsets, input.total_sequence_lengths, draft_cache_);
        auto first = predict(last_rows(hidden));
        if (!decode || !recurrent_ || batch < 3 || batch > 64 || batch % 3 || !input.total_sequence_lengths) {
            Output output{logits, first};
            if (decode && shard_draft && runtime.isGraphRecording()) {
                // This exact target argmax has already seeded the draft.
                output.model_sampled_ids = next;
            }
            return output;
        }
        // Each triple contains one request followed by any private padding.
        // The speculative KV write is one position past the accepted prefix.
        // It is overwritten by the next ordinary draft step.
        const size_t count = batch / 3;
        auto selected = empty(runtime, {count, 4 * hidden_});
        auto ids = empty(runtime, {count}, DataType::kInt64);
        auto pos = empty(runtime, {count}, DataType::kInt64);
        auto slot = empty(runtime, {count}, DataType::kInt64);
        auto pages = empty(runtime, {count, tables->size(1)}, DataType::kInt32);
        auto lengths = empty(runtime, {count}, DataType::kInt32);
        run<infini::ops::SelectMtpRows>(runtime, tokens, next, first, hidden->view({batch, 4 * hidden_}),
                                        positions, slots, tables, ids, selected, pos, slot, pages, lengths);
        auto h = advance(ids, selected->view({1, count, 4, hidden_}), pos, slot, pages,
                         (*input.input_offsets)->narrow({{0, 0, count + 1}}),
                         std::optional<Tensor>{lengths}, draft_cache_);
        auto second = predict(h);
        auto result = empty(runtime, {batch + count}, DataType::kInt64);
        result->narrow({{0,
                         0,
                         batch}})
            ->copy_from(runtime, first);
        result->narrow({{0,
                         batch,
                         count}})
            ->copy_from(runtime, second);
        return {logits, result};
    }

private:
    std::shared_ptr<Block> draft_;
    std::shared_ptr<layers::RMSNorm> draft_enorm_, draft_hnorm_, draft_norm_;
    std::shared_ptr<SmoothProjection> draft_e_, draft_h_;
    std::optional<HcMixer> draft_mix_;
    Tensor draft_cache_;
    bool recurrent_ = false;
    bool single_draft_ = false;
    size_t hidden_{}, dim_{}, vocab_{}, tp_size_{}, tp_rank_{}, window_{};
    infinicclComm_t tp_comm_{};
    std::shared_ptr<layers::Embedding> embed_;
    std::shared_ptr<layers::RMSNorm> norm_;
    Tensor lm_head_;
    std::optional<HcMixer> head_mix_;
    std::vector<std::shared_ptr<Block>> blocks_;
    Tensor window_rope_;
    std::vector<double> window_frequencies_, compression_frequencies_;
    std::vector<size_t> active_ratios_;
};

std::shared_ptr<config::ModelConfig> deepseek_v4_config(std::shared_ptr<config::ModelConfig> cfg) {
    auto &json = cfg->get_config_json();
    const auto quant = json.at("quantization_config");
    const bool compressed = quant.value("quant_method", "") == "compressed-tensors"
                         && quant.value("format", "") == "int-quantized"
                         && cfg->uses_int8_experts_and_projection();
    if (!compressed && (quant.value("quant_method", "") != "smoothquant" || quant.value("bits", 0) != 8 || quant.value("input_quant_method", "") != "per_token")) {
        throw std::invalid_argument("DeepSeek V4 requires an INT8 SmoothQuant checkpoint");
    }
    json["num_experts"] = json.at("n_routed_experts");
    json["intermediate_size"] = json.at("moe_intermediate_size");
    json["partial_rotary_factor"] = json.at("qk_rope_head_dim").get<double>() / json.at("head_dim").get<double>();
    // The standard loader can use its W8A8 policy. The model binds the original
    // qweight, per_channel_scale and smooth names directly.
    if (compressed) {
        cfg->set_rope_algo(layers::RoPE::Algo::GPT_J);
        return cfg;
    }
    auto &normalized = json["quantization_config"];
    normalized["quant_method"] = "compressed-tensors";
    normalized["format"] = "int-quantized";
    normalized["config_groups"]["linear"]["weights"] = {{"num_bits", 8}, {"type", "int"}, {"strategy", "channel"}, {"symmetric", true}, {"dynamic", false}};
    normalized["config_groups"]["linear"]["input_activations"] = {{"num_bits", 8}, {"type", "int"}, {"strategy", "token"}, {"symmetric", true}, {"dynamic", true}};
    cfg->set_rope_algo(layers::RoPE::Algo::GPT_J);
    return cfg;
}

} // namespace

std::shared_ptr<config::ModelConfig> configure_quantized_attention(std::shared_ptr<config::ModelConfig> config) {
    return deepseek_v4_config(std::move(config));
}

std::shared_ptr<InfinilmModel> create_quantized_attention(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                                          engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                                          layers::moe::EPConfig ep, bool /*use_mla*/) {
    return std::make_shared<DeepseekV4ForCausalLM>(runtime, std::move(config), rank, backend, ep);
}

} // namespace infinilm::models::deepseek_v4
