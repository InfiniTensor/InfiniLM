#include "qwen4_moe_ple.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include <base/ple_embedding_lookup.h>
#include <base/ple_gate.h>
#include <base/ple_history_update.h>
#include <base/ple_paged_ngram_ids.h>
#include <cstdint>
#include <stdexcept>

namespace infinilm::models::qwen4_moe {

Qwen4MoePLELayer::Qwen4MoePLELayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (!model_config || rank_info.device != runtime.device()) {
        throw std::invalid_argument("Qwen4MoePLELayer construction resources differ.");
    }

    const auto &config = model_config->get_config_json();
    hidden_size_ = model_config->get<size_t>("hidden_size");
    hc_count_ = config.value("hc_count", 4);
    hc_hidden_size_ = hidden_size_ * hc_count_;
    ple_embed_dim_ = config.value("ple_embed_dim", hidden_size_);
    ngram_size_ = config.value("ngram_size", 3);
    heads_per_ngram_ = config.value("heads_per_ngram", 8);
    if (ngram_size_ < 2 || heads_per_ngram_ == 0 || heads_per_ngram_ > ple_embed_dim_ / (ngram_size_ - 1)) {
        throw std::invalid_argument("Invalid Qwen4 PLE n-gram dimensions.");
    }
    ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
    split_ngram_parts_ = config.value("split_ngram_parts", 128);
    if (split_ngram_parts_ == 0 || ple_embed_dim_ % ngram_heads_ != 0) {
        throw std::invalid_argument("Invalid Qwen4 PLE embedding layout.");
    }
    eos_token_id_ = static_cast<size_t>(config.value("eos_token_id", 248044));
    conv_kernel_size_ = config.value("ple_conv_kernel_size", 4);
    short_conv_dilation_ = ngram_size_;
    // The checkpoint pads each embedding shard to a fixed row count.
    shard_rows_ = 1250028;
    const auto dtype = model_config->get_dtype();
    const double eps = model_config->get<double>("rms_norm_eps");
    rms_norm_eps_ = eps;

    for (size_t g = 0; g < hc_count_; ++g) {
        norm_key_[g] = this->bind_child(
            "norm_key_" + std::to_string(g),
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, eps, dtype));
        norm_query_[g] = this->bind_child(
            "norm_query_" + std::to_string(g),
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, eps, dtype));
        norm_conv_[g] = this->bind_child(
            "norm_conv_" + std::to_string(g),
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size_, eps, dtype));
    }

    key_proj_ = this->bind_child(
        "key_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, ple_embed_dim_, hc_hidden_size_, false, dtype));
    value_proj_ = this->bind_child(
        "value_proj",
        std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, ple_embed_dim_, hidden_size_, false, dtype));

    conv1d_weight_ = infinilm::weights::Weight(
        runtime, {hc_hidden_size_, 1, conv_kernel_size_}, dtype);
    this->bind_weight("conv1d.weight", conv1d_weight_);
    layer_multipliers_ = infinilm::weights::Weight(
        runtime, {ngram_size_}, infinilm::runtime::DataType::kInt64);
    this->bind_weight("ple_embedding.layer_multipliers", layer_multipliers_);
    ngram_heads_vocab_sizes_ = infinilm::weights::Weight(
        runtime, {ngram_heads_}, infinilm::runtime::DataType::kInt64);
    this->bind_weight("ple_embedding.ngram_heads_vocab_sizes", ngram_heads_vocab_sizes_);
    ngram_heads_offsets_ = infinilm::weights::Weight(
        runtime, {ngram_heads_}, infinilm::runtime::DataType::kInt64);
    this->bind_weight("ple_embedding.ngram_heads_offsets", ngram_heads_offsets_);

    tp_size_ = static_cast<size_t>(rank_info.tp_size);
    comm_ = rank_info.comm;
    const bool shard_table = tp_size_ > 1
                          && split_ngram_parts_ % tp_size_ == 0 && comm_ != nullptr;
    shard_count_ = shard_table ? split_ngram_parts_ / tp_size_ : split_ngram_parts_;
    shard_first_ = shard_table ? static_cast<size_t>(rank_info.tp_rank) * shard_count_ : 0;
    resident_shards_.reserve(shard_count_);
    for (size_t shard = shard_first_; shard < shard_first_ + shard_count_; ++shard) {
        auto weight = infinilm::weights::Weight(
            runtime, {shard_rows_, ple_embed_dim_ / ngram_heads_}, dtype);
        resident_shards_.push_back(this->bind_weight(
            "ple_embedding.ngram_embedding.shard_" + std::to_string(shard) + ".weight",
            weight));
    }
}

void Qwen4MoePLELayer::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    runtime.assertOwnerThread();
    auto pack_norm_weights = [&](const auto &norms) {
        auto weight = infinilm::runtime::Tensor::empty(
            runtime, {hc_hidden_size_}, norms[0]->weight()->dtype());
        for (size_t g = 0; g < hc_count_; ++g) {
            weight->narrow({{0, g * hidden_size_, hidden_size_}})->copy_from(runtime, norms[g]->weight());
        }
        return weight;
    };
    packed_norm_key_ = pack_norm_weights(norm_key_);
    packed_norm_query_ = pack_norm_weights(norm_query_);
    packed_norm_conv_ = pack_norm_weights(norm_conv_);
}

void Qwen4MoePLELayer::ensure_state_pools(
    infinilm::runtime::Runtime &runtime,
    const infinilm::global_state::ForwardContext &forward_context,
    infinilm::runtime::DataType dtype) {
    // Every recurrent pool of the cache has one depth; PLE shares it so the
    // request's own state slot also selects its PLE rows.
    size_t pool_depth = 0;
    for (const auto &state : forward_context.conv_state_vec) {
        if (state) {
            pool_depth = state->size(0);
            break;
        }
    }
    if (pool_depth == 0) {
        throw std::invalid_argument("Qwen4MoePLELayer requires a recurrent state pool.");
    }
    if (history_pool_ && conv_state_pool_ && pool_rows_ == pool_depth) {
        return;
    }
    auto eos = std::make_shared<std::vector<int64_t>>(
        pool_depth * (ngram_size_ - 1), static_cast<int64_t>(eos_token_id_));
    auto host = infinilm::runtime::Tensor::from_blob(
        eos->data(), {pool_depth, ngram_size_ - 1}, infinilm::runtime::DataType::kInt64,
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu}, eos);
    history_pool_ = infinilm::runtime::Tensor::empty(
        runtime, {pool_depth, ngram_size_ - 1}, infinilm::runtime::DataType::kInt64);
    history_pool_->copy_from(runtime, host);
    const size_t state_len = (conv_kernel_size_ - 1) * short_conv_dilation_;
    conv_state_pool_ = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{pool_depth, hc_hidden_size_, state_len}, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        conv_state_pool_, 0.0, conv_state_pool_);
    pool_rows_ = pool_depth;
}

infinilm::runtime::Tensor Qwen4MoePLELayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) {
    runtime.assertOwnerThread();
    const auto hidden_shape = hidden_states->shape();
    const size_t tokens = hidden_shape[0] * hidden_shape[1];
    const auto &metadata = forward_context.mamba_metadata;
    const size_t batch = metadata.init_state_indices && *metadata.init_state_indices
                           ? (*metadata.init_state_indices)->numel()
                           : 0;
    if (!batch || tokens < batch) {
        throw std::invalid_argument("PLE requires nonempty requests.");
    }
    struct Span {
        size_t row, count, start, length;
    };
    std::vector<Span> spans;
    // Decode and single-request prefill need no host offsets or synchronization.
    if (batch > 1 && tokens > batch) {
        if (!metadata.input_offsets || !*metadata.input_offsets || (*metadata.input_offsets)->numel() != batch + 1 || (*metadata.input_offsets)->dtype() != infinilm::runtime::DataType::kInt32) {
            throw std::invalid_argument("PLE requires packed input offsets.");
        }
        auto offsets = (*metadata.input_offsets)->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        const auto *data = reinterpret_cast<const int32_t *>(offsets->data());
        if (data[0] != 0 || data[batch] < 0 || static_cast<size_t>(data[batch]) != tokens) {
            throw std::invalid_argument("Invalid PLE packed length.");
        }
        for (size_t row = 0; row < batch; ++row) {
            if (data[row + 1] <= data[row]) {
                throw std::invalid_argument("Invalid PLE request boundaries.");
            }
            const size_t length = data[row + 1] - data[row];
            if (!spans.empty() && spans.back().length == length) {
                ++spans.back().count;
            } else {
                spans.push_back({row, 1, static_cast<size_t>(data[row]), length});
            }
        }
    }
    const Span whole{0, batch, 0, tokens / batch};
    const auto for_spans = [&](auto fn) {
        auto apply = [&](const Span &span) {
            const auto slice = [&](const infinilm::runtime::Tensor &tensor, bool indices) {
                if (span.count == batch) {
                    return tensor;
                }
                return tensor->narrow({{0, indices ? span.row : span.start, indices ? span.count : span.count * span.length}});
            };
            fn(span, slice);
        };
        if (spans.empty()) {
            apply(whole);
        } else {
            for (const auto &span : spans) { apply(span); }
        }
    };

    // PLE state belongs to the request: both pools are indexed by the
    // request's recurrent state slot, so a new request starts from row 0.
    const auto &state_indices = forward_context.mamba_metadata.init_state_indices;
    const auto &final_indices = forward_context.mamba_metadata.final_state_indices;
    if (!state_indices || !*state_indices || !final_indices || !*final_indices
        || (*state_indices)->numel() != batch || (*final_indices)->numel() != batch
        || (*state_indices)->device() != runtime.device()
        || (*final_indices)->device() != runtime.device()) {
        throw std::invalid_argument(
            "Qwen4MoePLELayer requires per-request state indices on its device.");
    }
    ensure_state_pools(runtime, forward_context, hidden_states->dtype());

    auto ids = input_ids->view({tokens});

    auto ngram_ids = infinilm::runtime::Tensor::empty(
        runtime, {tokens, ngram_heads_}, infinilm::runtime::DataType::kInt64);
    for_spans([&](const Span &span, auto slice) {
        infinilm::execution::submit<infini::ops::PlePagedNgramIds>(
            runtime, infini::ops::PlePagedNgramIds::DefaultConfig(runtime.device().type()), slice(ids, false),
            history_pool_, slice(state_indices.value(), true), layer_multipliers_.tensor(),
            ngram_heads_vocab_sizes_.tensor(), ngram_heads_offsets_.tensor(), static_cast<int64_t>(span.length),
            static_cast<int64_t>(eos_token_id_), static_cast<int64_t>(ngram_size_),
            static_cast<int64_t>(heads_per_ngram_), slice(ngram_ids, false));
    });

    auto embeddings = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, ple_embed_dim_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PleEmbeddingLookup>(
        runtime, infini::ops::PleEmbeddingLookup::DefaultConfig(runtime.device().type()),
        ngram_ids, resident_shards_, static_cast<int64_t>(shard_rows_),
        static_cast<int64_t>(shard_first_), embeddings);
    // Rows owned by other ranks were gathered as exact zeros, so the sum
    // reproduces the unsharded lookup bit for bit. It has to complete before
    // anything reads the embeddings.
    if (tp_size_ > 1 && shard_count_ != split_ngram_parts_) {
        infinilm::engine::distributed::allreduce_(
            runtime, embeddings, embeddings, infinicclSum, comm_);
    }
    auto key = key_proj_->forward(runtime, embeddings)->view({tokens, hc_hidden_size_});
    auto value = value_proj_->forward(runtime, embeddings)->view({tokens, hidden_size_});
    auto hidden_flat_gpu = hidden_states->view({tokens, hc_hidden_size_});

    // --skip-load bypasses the checkpoint hook that packs the three norms.
    if (!packed_norm_key_ || !packed_norm_query_ || !packed_norm_conv_) {
        process_weights_after_loading(runtime, false);
    }

    auto gated = infinilm::runtime::Tensor::empty(
        runtime, hidden_flat_gpu->shape(), hidden_states->dtype());
    auto normed = infinilm::runtime::Tensor::empty(
        runtime, hidden_flat_gpu->shape(), hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PleGate>(
        runtime, infini::ops::PleGate::DefaultConfig(runtime.device().type()),
        key, value, hidden_flat_gpu, packed_norm_key_, packed_norm_query_,
        packed_norm_conv_, static_cast<float>(rms_norm_eps_), gated, normed);

    // One kernel replaces the channel permutes, Cat, Convolution and the
    // state tail copy; it reads and writes the pooled conv state itself.
    auto conv_output = infinilm::runtime::Tensor::empty(runtime, normed->shape(), hidden_states->dtype());
    for_spans([&](const Span &span, auto slice) {
        infinilm::execution::submit<infini::ops::PlePagedDepthwiseConv1d>(
            runtime, infini::ops::PlePagedDepthwiseConv1d::DefaultConfig(runtime.device().type()), slice(normed, false)->view({span.count, span.length, hc_hidden_size_}), conv1d_weight_.tensor(), conv_state_pool_,
            slice(state_indices.value(), true), slice(final_indices.value(), true),
            static_cast<int64_t>(short_conv_dilation_), slice(conv_output, false)->view({span.count, span.length, hc_hidden_size_}));
    });
    auto conv_activated = infinilm::runtime::Tensor::empty(
        runtime, conv_output->shape(), hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Silu>(
        runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()),
        conv_output, conv_activated);
    auto conv_flat = conv_activated->view({tokens, hc_hidden_size_});
    auto ple_output = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        gated, conv_flat, ple_output);
    auto result_flat = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        ple_output, hidden_flat_gpu, result_flat);

    for_spans([&](const Span &span, auto slice) {
        infinilm::execution::submit<infini::ops::PleHistoryUpdate>(
            runtime, infini::ops::PleHistoryUpdate::DefaultConfig(runtime.device().type()),
            history_pool_, slice(ids, false), slice(state_indices.value(), true), slice(final_indices.value(), true),
            static_cast<int64_t>(span.length));
    });

    return result_flat->view(hidden_shape);
}

} // namespace infinilm::models::qwen4_moe
