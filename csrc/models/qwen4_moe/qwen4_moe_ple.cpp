#include "qwen4_moe_ple.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include <base/grouped_rms_norm.h>
#include <base/ple_embedding_lookup.h>
#include <base/ple_gate.h>
#include <base/ple_history_update.h>
#include <base/ple_ngram_ids.h>
#include <cstdlib>
#include "../../execution/submit.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <cstdint>
#include <cstdlib>
#include <optional>

namespace {

float bf16_to_float(std::uint16_t value) {
    std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

std::uint16_t float_to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    const std::uint32_t lsb = (bits >> 16) & 1;
    const std::uint32_t bias = 0x7fff + lsb;
    const std::uint32_t rounded = bits + bias;
    return static_cast<std::uint16_t>(rounded >> 16);
}

float sigmoid(float value) {
    return 1.0f / (1.0f + std::exp(-value));
}

float silu(float value) {
    return value * sigmoid(value);
}

} // namespace


namespace infinilm::models::qwen4_moe {

namespace {
bool ple_reference_enabled_impl();
} // namespace

Qwen4MoePLELayer::Qwen4MoePLELayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info)
    : layer_idx_(layer_idx) {
    runtime.assertOwnerThread();
    if (!model_config || rank_info.device != runtime.device()) {
        throw std::invalid_argument("Qwen4MoePLELayer construction resources differ");
    }

    const auto &config = model_config->get_config_json();
    hidden_size_ = model_config->get<size_t>("hidden_size");
    hc_count_ = config.value("hc_count", 4);
    hc_hidden_size_ = hidden_size_ * hc_count_;
    ple_embed_dim_ = config.value("ple_embed_dim", hidden_size_);
    ngram_size_ = config.value("ngram_size", 3);
    heads_per_ngram_ = config.value("heads_per_ngram", 8);
    ngram_heads_ = (ngram_size_ - 1) * heads_per_ngram_;
    split_ngram_parts_ = config.value("split_ngram_parts", 128);
    eos_token_id_ = static_cast<size_t>(config.value("eos_token_id", 248044));
    conv_kernel_size_ = config.value("ple_conv_kernel_size", 4);
    short_conv_dilation_ = ngram_size_;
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

    // With tensor parallelism each rank keeps a contiguous range of whole
    // shards. The 41 GB table is otherwise replicated on every rank, which
    // leaves too little room for graphs and long prompts. The CPU reference
    // path needs the whole table, so it keeps the table unsharded.
    tp_size_ = static_cast<size_t>(rank_info.tp_size);
    comm_ = rank_info.comm;
    const bool shard_table = !ple_reference_enabled() && tp_size_ > 1
                             && std::getenv("INFINILM_QWEN4_PLE_TABLE_UNSHARDED") == nullptr
                             && split_ngram_parts_ % tp_size_ == 0 && comm_ != nullptr;
    embedding_dtype_ = dtype;
    shard_count_ = shard_table ? split_ngram_parts_ / tp_size_ : split_ngram_parts_;
    shard_first_ = shard_table ? static_cast<size_t>(rank_info.tp_rank) * shard_count_ : 0;
    embedding_shards_.resize(split_ngram_parts_);
    for (size_t shard = 0; shard < split_ngram_parts_; ++shard) {
        if (shard < shard_first_ || shard >= shard_first_ + shard_count_) {
            continue;  // resident on another rank; the loader skips it here
        }
        auto weight = infinilm::weights::Weight(
            runtime, {shard_rows_, ple_embed_dim_ / ngram_heads_}, dtype);
        embedding_shards_[shard] = this->bind_weight(
            "ple_embedding.ngram_embedding.shard_" + std::to_string(shard) + ".weight",
            weight);
    }
}

void Qwen4MoePLELayer::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    (void)pre_transpose;
    runtime.assertOwnerThread();
    cpu_runtime_ = infinilm::runtime::Runtime::create(
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});

    const size_t total_rows = shard_rows_ * split_ngram_parts_;
    const bool reference = ple_reference_enabled_impl();
    // Keep the n-gram shards resident and gather rows through a device
    // pointer table. A consolidated GPU table would need another 41 GB.
    std::vector<int64_t> pointers(shard_count_);
    for (size_t shard = 0; shard < shard_count_; ++shard) {
        pointers[shard] = reinterpret_cast<int64_t>(embedding_shards_[shard_first_ + shard]->data());
    }
    auto pointer_owner = std::make_shared<std::vector<int64_t>>(std::move(pointers));
    auto pointer_host = infinilm::runtime::Tensor::from_blob(
        pointer_owner->data(), {shard_count_}, infinilm::runtime::DataType::kInt64,
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu}, pointer_owner);
    embedding_shard_ptrs_gpu_ = infinilm::runtime::Tensor::empty(
        runtime, {shard_count_}, infinilm::runtime::DataType::kInt64);
    embedding_shard_ptrs_gpu_->copy_from(runtime, pointer_host);
    if (reference) {
        embedding_table_cpu_ = infinilm::runtime::Tensor::empty(
            {total_rows, ple_embed_dim_ / ngram_heads_}, embedding_dtype_,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        for (size_t shard = 0; shard < split_ngram_parts_; ++shard) {
            auto cpu_destination = embedding_table_cpu_->narrow(
                {{0, shard * shard_rows_, shard_rows_}});
            cpu_destination->copy_from(runtime, embedding_shards_[shard]);
        }
        // The reference forward reads the host tables only; the 41 GB of
        // device shards would leave no room for the rest of the model.
        for (auto &shard : embedding_shards_) {
            shard.reset();
        }
    }

    if (reference) {

    conv_weight_cpu_ = infinilm::runtime::Tensor::empty(
        conv1d_weight_->shape(), conv1d_weight_->dtype(),
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    conv_weight_cpu_->copy_from(runtime, conv1d_weight_);

    layer_multipliers_cpu_ = infinilm::runtime::Tensor::empty(
        layer_multipliers_->shape(), layer_multipliers_->dtype(),
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    layer_multipliers_cpu_->copy_from(runtime, layer_multipliers_);

    ngram_heads_vocab_sizes_cpu_ = infinilm::runtime::Tensor::empty(
        ngram_heads_vocab_sizes_->shape(), ngram_heads_vocab_sizes_->dtype(),
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    ngram_heads_vocab_sizes_cpu_->copy_from(runtime, ngram_heads_vocab_sizes_);

    ngram_heads_offsets_cpu_ = infinilm::runtime::Tensor::empty(
        ngram_heads_offsets_->shape(), ngram_heads_offsets_->dtype(),
        infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    ngram_heads_offsets_cpu_->copy_from(runtime, ngram_heads_offsets_);

    key_proj_cpu_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
        *cpu_runtime_, ple_embed_dim_, hc_hidden_size_, false,
        key_proj_->dtype());
    key_proj_cpu_->weight()->copy_from(runtime, key_proj_->weight());
    value_proj_cpu_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
        *cpu_runtime_, ple_embed_dim_, hidden_size_, false,
        value_proj_->dtype());
    value_proj_cpu_->weight()->copy_from(runtime, value_proj_->weight());

    for (size_t g = 0; g < hc_count_; ++g) {
        norm_key_weights_cpu_[g] = infinilm::runtime::Tensor::empty(
            {hidden_size_}, norm_key_[g]->weight()->dtype(),
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        norm_key_weights_cpu_[g]->copy_from(runtime, norm_key_[g]->weight());
        norm_query_weights_cpu_[g] = infinilm::runtime::Tensor::empty(
            {hidden_size_}, norm_query_[g]->weight()->dtype(),
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        norm_query_weights_cpu_[g]->copy_from(runtime, norm_query_[g]->weight());
        norm_conv_weights_cpu_[g] = infinilm::runtime::Tensor::empty(
            {hidden_size_}, norm_conv_[g]->weight()->dtype(),
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        norm_conv_weights_cpu_[g]->copy_from(runtime, norm_conv_[g]->weight());
    }
    // GroupedRmsNorm/RmsNorm use standard weights. Qwen4 stores the
    // learnable delta, so materialize 1 + weight once on the host and copy
    // the compact HC vector to the GPU. This also avoids per-group broadcast
    // slices during post-load finalization.
    auto make_grouped_scale = [&](const auto &weights) {
        auto scale_cpu = infinilm::runtime::Tensor::empty(
            *cpu_runtime_, infinilm::runtime::Shape{hc_hidden_size_},
            embedding_dtype_);
        auto *scale_words = reinterpret_cast<std::uint16_t *>(scale_cpu->data());
        for (size_t g = 0; g < hc_count_; ++g) {
            const auto *weight_words = reinterpret_cast<const std::uint16_t *>(
                weights[g]->data());
            for (size_t i = 0; i < hidden_size_; ++i) {
                scale_words[g * hidden_size_ + i] =
                    float_to_bf16(1.0f + bf16_to_float(weight_words[i]));
            }
        }
        auto scale = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{hc_hidden_size_},
            embedding_table_cpu_->dtype());
        scale->copy_from(runtime, scale_cpu);
        return scale;
    };
    norm_key_scale_ = make_grouped_scale(norm_key_weights_cpu_);
    norm_query_scale_ = make_grouped_scale(norm_query_weights_cpu_);
    norm_conv_scale_ = make_grouped_scale(norm_conv_weights_cpu_);
    }  // reference-only host replicas

    auto make_gpu_grouped_scale = [&](const std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> &norms) {
        auto scale_cpu = infinilm::runtime::Tensor::empty(
            *cpu_runtime_, infinilm::runtime::Shape{hc_hidden_size_},
            embedding_dtype_);
        auto *scale_words = reinterpret_cast<std::uint16_t *>(scale_cpu->data());
        for (size_t g = 0; g < hc_count_; ++g) {
            auto weight_host = norms[g]->weight()->to(
                runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
            const auto *weight_words = reinterpret_cast<const std::uint16_t *>(weight_host->data());
            for (size_t i = 0; i < hidden_size_; ++i) {
                scale_words[g * hidden_size_ + i] =
                    float_to_bf16(1.0f + bf16_to_float(weight_words[i]));
            }
        }
        auto scale = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{hc_hidden_size_},
            embedding_dtype_);
        scale->copy_from(runtime, scale_cpu);
        return scale;
    };
    norm_key_scale_ = make_gpu_grouped_scale(norm_key_);
    norm_query_scale_ = make_gpu_grouped_scale(norm_query_);
    norm_conv_scale_ = make_gpu_grouped_scale(norm_conv_);
}

namespace {

bool ple_reference_enabled_impl() {
    static const bool enabled =
        std::getenv("INFINILM_QWEN4_PLE_REFERENCE") != nullptr;
    return enabled;
}

void ple_dump_first8(const char *name, const infinilm::runtime::Tensor &t,
                     infinilm::runtime::Runtime &runtime) {
    const size_t last = t->size(t->ndim() - 1);
    auto rows = t->view({t->numel() / last, last});
    auto slice = rows->narrow({{0, 0, 1}, {1, 0, last < 8 ? last : 8}});
    auto host = slice->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    const auto *words = reinterpret_cast<const std::uint16_t *>(host->data());
    std::cerr << "[Qwen4MoePLE] " << name << " first8:";
    for (size_t i = 0; i < 8 && i < last; ++i) std::cerr << ' ' << bf16_to_float(words[i]);
    std::cerr << std::endl;
}

} // namespace

bool Qwen4MoePLELayer::ple_reference_enabled() {
    return ple_reference_enabled_impl();
}

infinilm::runtime::Tensor Qwen4MoePLELayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) {
    runtime.assertOwnerThread();
    (void)forward_context;
    if (ple_reference_enabled_impl()) {
        return forward_reference(runtime, hidden_states, input_ids, forward_context);
    }
    if (!embedding_shard_ptrs_gpu_) {
        return hidden_states;
    }
    return forward_gpu(runtime, hidden_states, input_ids, forward_context);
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
        throw std::invalid_argument("Qwen4MoePLELayer requires a recurrent state pool");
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

infinilm::runtime::Tensor Qwen4MoePLELayer::forward_gpu(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) {
    runtime.assertOwnerThread();
    const auto hidden_shape = hidden_states->shape();
    const size_t batch = hidden_shape[0];
    const size_t sequence = hidden_shape[1];
    const size_t tokens = batch * sequence;
    const bool debug = std::getenv("INFINILM_QWEN4_DEBUG") != nullptr &&
                      runtime.device().index() == 0 && !runtime.isGraphRecording();
    const auto norm_config = infini::ops::GroupedRmsNorm::DefaultConfig(runtime.device().type());

    // PLE state belongs to the request: both pools are indexed by the
    // request's recurrent state slot, so a new request starts from row 0.
    const auto &state_indices = forward_context.mamba_metadata.init_state_indices;
    const auto &final_indices = forward_context.mamba_metadata.final_state_indices;
    if (!state_indices || !*state_indices || !final_indices || !*final_indices
        || (*state_indices)->numel() != batch || (*final_indices)->numel() != batch
        || (*state_indices)->device() != runtime.device()
        || (*final_indices)->device() != runtime.device()) {
        throw std::invalid_argument(
            "Qwen4MoePLELayer requires per-request state indices on its device");
    }
    ensure_state_pools(runtime, forward_context, hidden_states->dtype());

    auto ids = input_ids->view({tokens});

    auto ngram_ids = infinilm::runtime::Tensor::empty(
        runtime, {tokens, ngram_heads_}, infinilm::runtime::DataType::kInt64);
    infinilm::execution::submit<infini::ops::PleNgramIds>(
        runtime, infini::ops::PleNgramIds::DefaultConfig(runtime.device().type()),
        ids, history_pool_, state_indices.value(), layer_multipliers_.tensor(),
        ngram_heads_vocab_sizes_.tensor(),
        ngram_heads_offsets_.tensor(), ngram_ids, static_cast<int64_t>(sequence),
        static_cast<int64_t>(eos_token_id_), static_cast<int64_t>(ngram_size_),
        static_cast<int64_t>(heads_per_ngram_));

    auto embeddings = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, ple_embed_dim_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PleEmbeddingLookup>(
        runtime, infini::ops::PleEmbeddingLookup::DefaultConfig(runtime.device().type()),
        ngram_ids, embedding_shard_ptrs_gpu_, static_cast<int64_t>(shard_rows_),
        static_cast<int64_t>(shard_first_), embeddings);
    // Rows owned by other ranks were gathered as exact zeros, so the sum
    // reproduces the unsharded lookup bit for bit. It has to complete before
    // anything reads the embeddings.
    if (tp_size_ > 1 && shard_count_ != split_ngram_parts_) {
        infinilm::engine::distributed::allreduce_(
            runtime, embeddings, embeddings, infinicclSum, comm_);
    }
    if (debug) {
        auto host_ids = ngram_ids->to(
            runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        const auto *values = reinterpret_cast<const int64_t *>(host_ids->data());
        std::cerr << "[Qwen4MoePLE] ngram_ids first16:";
        for (size_t i = 0; i < 16 && i < ngram_ids->numel(); ++i) std::cerr << ' ' << values[i];
        std::cerr << std::endl;
        ple_dump_first8("embeddings", embeddings, runtime);
    }

    auto key = key_proj_->forward(runtime, embeddings)->view({tokens, hc_hidden_size_});
    auto value = value_proj_->forward(runtime, embeddings)->view({tokens, hidden_size_});
    auto hidden_flat_gpu = hidden_states->view({tokens, hc_hidden_size_});

    auto key_norm = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    auto query_norm = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::GroupedRmsNorm>(
        runtime, norm_config, key, norm_key_scale_, key_norm, rms_norm_eps_, hidden_size_);
    infinilm::execution::submit<infini::ops::GroupedRmsNorm>(
        runtime, norm_config, hidden_flat_gpu, norm_query_scale_, query_norm, rms_norm_eps_, hidden_size_);

    auto product = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        key_norm, query_norm, product);

    // Sum(dim=1) is not exported for this 3-D BF16 shape in the reduced
    // profile. The equivalent GPU reduction is a Matmul with a ones vector.
    auto dot = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_count_, 1}, hidden_states->dtype());
    auto product_2d = product->view({tokens * hc_count_, hidden_size_});
    auto dot_2d = dot->view({tokens * hc_count_, 1});
    auto sum_weights = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{hidden_size_, 1}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        sum_weights, 1.0, sum_weights);
    infinilm::execution::submit<infini::ops::Matmul>(
        runtime, infini::ops::Matmul::DefaultConfig(runtime.device().type()),
        product_2d, sum_weights, dot_2d);

    auto inv_sqrt_h = infinilm::runtime::Tensor::empty(
        runtime, dot->shape(), hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        inv_sqrt_h, 1.0 / std::sqrt(static_cast<double>(hidden_size_)), inv_sqrt_h);
    auto d = infinilm::runtime::Tensor::empty(runtime, dot->shape(), hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        dot, inv_sqrt_h, d);

    auto gate = infinilm::runtime::Tensor::empty(runtime, d->shape(), hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PleGate>(
        runtime, infini::ops::PleGate::DefaultConfig(runtime.device().type()), d, gate);
    if (debug) ple_dump_first8("gate", gate, runtime);

    auto gated_3d = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_count_, hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        gate->view({tokens, hc_count_, 1}), value->view({tokens, 1, hidden_size_}), gated_3d);
    auto gated = gated_3d->view({tokens, hc_hidden_size_});
    auto normed = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
    infinilm::execution::submit<infini::ops::GroupedRmsNorm>(
        runtime, norm_config, gated, norm_conv_scale_, normed, rms_norm_eps_, hidden_size_);

    // One kernel replaces the channel permutes, Cat, Convolution and the
    // state tail copy; it reads and writes the pooled conv state itself.
    auto conv_input = normed->view({batch, sequence, hc_hidden_size_});
    auto conv_output = infinilm::runtime::Tensor::empty(
        runtime, infinilm::runtime::Shape{batch, sequence, hc_hidden_size_},
        hidden_states->dtype());
    infinilm::execution::submit<infini::ops::PleShortConv>(
        runtime, infini::ops::PleShortConv::DefaultConfig(runtime.device().type()),
        conv_input, conv1d_weight_.tensor(), conv_state_pool_,
        state_indices.value(), final_indices.value(), conv_output,
        static_cast<int64_t>(short_conv_dilation_));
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

    infinilm::execution::submit<infini::ops::PleHistoryUpdate>(
        runtime, infini::ops::PleHistoryUpdate::DefaultConfig(runtime.device().type()),
        history_pool_, ids, state_indices.value(), final_indices.value(),
        static_cast<int64_t>(sequence));

    if (debug) ple_dump_first8("result", result_flat, runtime);
    return result_flat->view(hidden_shape);
}

infinilm::runtime::Tensor Qwen4MoePLELayer::forward_reference(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) {
    runtime.assertOwnerThread();
    (void)forward_context;
    if (!cpu_runtime_ || !embedding_table_cpu_) {
        return hidden_states;
    }

    const auto hidden_shape = hidden_states->shape();
    const size_t batch = hidden_shape[0];
    const size_t sequence = hidden_shape[1];
    const size_t tokens = batch * sequence;
    const bool debug = std::getenv("INFINILM_QWEN4_DEBUG") != nullptr;
    ngram_history_.resize(batch);
    short_conv_state_.resize(batch);

    auto hidden_cpu = hidden_states->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    auto input_ids_cpu = input_ids->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    auto hidden_flat = hidden_cpu->view({tokens, hc_hidden_size_});
    auto ids_flat = input_ids_cpu->view({tokens});

    const auto *multipliers = reinterpret_cast<const int64_t *>(
        layer_multipliers_cpu_->data());
    const auto *vocab_sizes = reinterpret_cast<const int64_t *>(
        ngram_heads_vocab_sizes_cpu_->data());
    const auto *vocab_offsets = reinterpret_cast<const int64_t *>(
        ngram_heads_offsets_cpu_->data());
    const auto *ids = reinterpret_cast<const int64_t *>(ids_flat->data());

    std::vector<int64_t> ngram_ids(tokens * ngram_heads_);
    for (size_t token = 0; token < tokens; ++token) {
        const size_t request = token / sequence;
        const size_t column = token % sequence;
        std::array<int64_t, 4> context{};
        context[0] = ids[token];
        for (size_t shift = 1; shift < ngram_size_; ++shift) {
            context[shift] = static_cast<int64_t>(eos_token_id_);
            if (column >= shift) {
                context[shift] = ids[token - shift];
            } else if (ngram_history_[request].size() >= shift) {
                context[shift] = ngram_history_[request][ngram_history_[request].size() - shift];
            }
        }
        bool crossed_eos = false;
        for (size_t shift = 1; shift < ngram_size_; ++shift) {
            if (crossed_eos) {
                context[shift] = static_cast<int64_t>(eos_token_id_);
            }
            crossed_eos = crossed_eos || context[shift] == static_cast<int64_t>(eos_token_id_);
        }

        size_t output = token * ngram_heads_;
        for (size_t ngram = 2; ngram <= ngram_size_; ++ngram) {
            std::uint64_t mixed = static_cast<std::uint64_t>(context[0]) *
                                  static_cast<std::uint64_t>(multipliers[0]);
            for (size_t index = 1; index < ngram; ++index) {
                mixed ^= static_cast<std::uint64_t>(context[index]) *
                         static_cast<std::uint64_t>(multipliers[index]);
            }
            const size_t base = (ngram - 2) * heads_per_ngram_;
            for (size_t head = 0; head < heads_per_ngram_; ++head) {
                const size_t index = base + head;
                const int64_t signed_mixed = static_cast<int64_t>(mixed);
                int64_t remainder = signed_mixed % vocab_sizes[index];
                if (remainder < 0) {
                    remainder += vocab_sizes[index];
                }
                ngram_ids[output + index] = remainder + vocab_offsets[index];
            }
        }
    }

    const size_t head_dim = ple_embed_dim_ / ngram_heads_;
    auto embeddings_cpu = infinilm::runtime::Tensor::empty(
        *cpu_runtime_, {tokens, ple_embed_dim_}, embedding_table_cpu_->dtype());
    auto *embedding_rows = reinterpret_cast<const uint8_t *>(embedding_table_cpu_->data());
    auto *embedding_output = reinterpret_cast<uint8_t *>(embeddings_cpu->data());
    const size_t row_bytes = head_dim * embedding_table_cpu_->element_size();
    for (size_t token = 0; token < tokens; ++token) {
        for (size_t head = 0; head < ngram_heads_; ++head) {
            const int64_t row = ngram_ids[token * ngram_heads_ + head];
            if (row < 0 || static_cast<uint64_t>(row) >= embedding_table_cpu_->shape()[0]) {
                throw std::out_of_range("Qwen4MoePLELayer: ngram id is outside the embedding table");
            }
            const size_t source_offset = static_cast<size_t>(row) * row_bytes;
            const size_t destination_offset =
                (token * ple_embed_dim_ + head * head_dim) * embeddings_cpu->element_size();
            std::memcpy(embedding_output + destination_offset,
                        embedding_rows + source_offset, row_bytes);
        }
    }

    if (debug) {
        std::cerr << "[Qwen4MoePLE] ngram_ids first16:";
        for (size_t i = 0; i < 16 && i < ngram_ids.size(); ++i) {
            std::cerr << ' ' << ngram_ids[i];
        }
        std::cerr << std::endl;
        std::cerr << "[Qwen4MoePLE] embeddings first8:";
        const auto *words = reinterpret_cast<const std::uint16_t *>(embeddings_cpu->data());
        for (size_t i = 0; i < 8; ++i) std::cerr << ' ' << bf16_to_float(words[i]);
        std::cerr << std::endl;
    }

    if (runtime.device().type() == infinilm::runtime::Device::Type::kNvidia) {
        // Keep only the large, irregular n-gram lookup on the host. Projection,
        // grouped RMSNorm, gating, dilated depthwise convolution, and residual
        // merge stay on the GPU.
        auto gpu_debug = [&](const char *name) {
            if (debug) std::cerr << "[Qwen4MoePLE][GPU] " << name << std::endl;
        };
        gpu_debug("embedding_alloc");
        auto embeddings = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, ple_embed_dim_}, hidden_states->dtype());
        gpu_debug("embedding_copy");
        embeddings->copy_from(runtime, embeddings_cpu);
        gpu_debug("embedding_copy_done");

        gpu_debug("key_proj");
        auto key = key_proj_->forward(runtime, embeddings)->view({tokens, hc_hidden_size_});
        gpu_debug("value_proj");
        auto value = value_proj_->forward(runtime, embeddings)->view({tokens, hidden_size_});
        auto hidden_flat_gpu = hidden_states->view({tokens, hc_hidden_size_});

        auto key_norm = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
        auto query_norm = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
        auto key_3d = key->view({tokens, hc_count_, hidden_size_});
        auto query_3d = hidden_flat_gpu->view({tokens, hc_count_, hidden_size_});
        auto key_norm_3d = key_norm->view({tokens, hc_count_, hidden_size_});
        auto query_norm_3d = query_norm->view({tokens, hc_count_, hidden_size_});

        auto grouped_rms_norm = [&](const infinilm::runtime::Tensor &input,
                                    const infinilm::runtime::Tensor &weight,
                                    const infinilm::runtime::Tensor &output) {
            // The grouped CUDA implementation can stall on this Qwen4 shape.
            // Apply the equivalent RMSNorm independently to each HC stream,
            // retaining GPU execution and the contiguous per-group scale layout.
            auto input_3d = input->view({tokens, hc_count_, hidden_size_});
            auto output_3d = output->view({tokens, hc_count_, hidden_size_});
            for (size_t group = 0; group < hc_count_; ++group) {
                auto input_group = input_3d->narrow({{1, group, 1}})->view({tokens, hidden_size_});
                auto output_group = output_3d->narrow({{1, group, 1}})->view({tokens, hidden_size_});
                auto weight_group = weight->narrow(
                    {{0, group * hidden_size_, hidden_size_}});
                infinilm::execution::submit<infini::ops::RmsNorm>(
                    runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
                    input_group, weight_group, static_cast<float>(rms_norm_eps_), output_group);
            }
        };
        gpu_debug("key_grouped_rmsnorm");
        grouped_rms_norm(key, norm_key_scale_, key_norm);
        gpu_debug("query_grouped_rmsnorm");
        grouped_rms_norm(hidden_flat_gpu, norm_query_scale_, query_norm);
        gpu_debug("query_grouped_rmsnorm_done");
        gpu_debug("product_mul");
        auto product = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            key_norm, query_norm, product);
        gpu_debug("product_mul_done");
        auto product_3d = product->view({tokens, hc_count_, hidden_size_});
        auto dot = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_count_, 1}, hidden_states->dtype());
        // Sum(dim=2) is not exported for this 3-D BF16 shape in the
        // reduced profile. Equivalent GPU reduction via Matmul with ones.
        auto product_2d = product->view({tokens * hc_count_, hidden_size_});
        auto dot_2d = dot->view({tokens * hc_count_, 1});
        auto sum_weights = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{hidden_size_, 1}, hidden_states->dtype());
        gpu_debug("dot_sum_matmul_fill");
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            sum_weights, 1.0, sum_weights);
        infinilm::execution::submit<infini::ops::Matmul>(
            runtime, infini::ops::Matmul::DefaultConfig(runtime.device().type()),
            product_2d, sum_weights, dot_2d);
        gpu_debug("dot_sum_matmul_done");

        auto inv_sqrt_h = infinilm::runtime::Tensor::empty(
            runtime, dot->shape(), hidden_states->dtype());
        gpu_debug("inv_sqrt_fill");
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            inv_sqrt_h, 1.0 / std::sqrt(static_cast<double>(hidden_size_)),
            inv_sqrt_h);
        gpu_debug("inv_sqrt_fill_done");
        auto d = infinilm::runtime::Tensor::empty(
            runtime, dot->shape(), hidden_states->dtype());
        gpu_debug("d_mul");
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            dot, inv_sqrt_h, d);
        gpu_debug("d_mul_done");

        // InfiniOps exposes the large PLE tensor path on GPU, but this
        // installation does not export the scalar Abs/Sign/Sqrt factories.
        // Move only the HC_COUNT gate scalars through the host.
        auto d_cpu = d->to(
            runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        auto gate_cpu = infinilm::runtime::Tensor::empty(
            *cpu_runtime_, d_cpu->shape(), hidden_states->dtype());
        const auto *d_words = reinterpret_cast<const std::uint16_t *>(d_cpu->data());
        auto *gate_words = reinterpret_cast<std::uint16_t *>(gate_cpu->data());
        for (size_t i = 0; i < d_cpu->numel(); ++i) {
            const float d_value = bf16_to_float(d_words[i]);
            const float sign = d_value < 0.0f ? -1.0f : (d_value > 0.0f ? 1.0f : 0.0f);
            const float magnitude = std::sqrt(std::max(std::abs(d_value), 1e-6f));
            gate_words[i] = float_to_bf16(sigmoid(sign * magnitude));
        }
        if (debug) {
            std::cerr << "[Qwen4MoePLE] gate first8:";
            for (size_t i = 0; i < 8 && i < d_cpu->numel(); ++i) std::cerr << ' ' << bf16_to_float(gate_words[i]);
            std::cerr << std::endl;
        }
        auto gate = infinilm::runtime::Tensor::empty(
            runtime, d->shape(), hidden_states->dtype());
        gate->copy_from(runtime, gate_cpu);
        auto gated_3d = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_count_, hidden_size_}, hidden_states->dtype());
        auto gate_3d = gate->view({tokens, hc_count_, 1});
        auto value_3d = value->view({tokens, 1, hidden_size_});
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            gate_3d, value_3d, gated_3d);
        auto gated = gated_3d->view({tokens, hc_hidden_size_});
        auto normed = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{tokens, hc_hidden_size_}, hidden_states->dtype());
        auto normed_3d = normed->view({tokens, hc_count_, hidden_size_});
        gpu_debug("conv_grouped_rmsnorm");
        grouped_rms_norm(gated, norm_conv_scale_, normed);

        // The host path owns the conv state. This GPU mirror starts from zero
        // on every call and exists only for the stage-by-stage debug dumps.
        const size_t state_len = (conv_kernel_size_ - 1) * short_conv_dilation_;
        auto conv_state = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{batch, hc_hidden_size_, state_len},
            hidden_states->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            conv_state, 0.0, conv_state);
        auto conv_input = normed->view({batch, sequence, hc_hidden_size_})
                              ->permute({0, 2, 1})
                              ->contiguous(runtime);
        auto conv_window = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{batch, hc_hidden_size_, state_len + sequence},
            hidden_states->dtype());
        infinilm::execution::submit<infini::ops::Cat>(
            runtime, infini::ops::Cat::DefaultConfig(runtime.device().type()),
            std::vector<infinilm::runtime::Tensor>{
                conv_state, conv_input},
            2, conv_window);
        auto conv_output = infinilm::runtime::Tensor::empty(
            runtime, infinilm::runtime::Shape{batch, hc_hidden_size_, sequence}, hidden_states->dtype());
        const std::optional<infinilm::runtime::Tensor> no_bias;
        const std::vector<int64_t> conv_stride{1};
        const std::vector<int64_t> conv_padding{0};
        const std::vector<int64_t> conv_dilation{
            static_cast<int64_t>(short_conv_dilation_)};
        const std::vector<int64_t> conv_output_padding{0};
        infinilm::execution::submit<infini::ops::Convolution>(
            runtime, infini::ops::Convolution::DefaultConfig(runtime.device().type()),
            conv_window, conv1d_weight_.tensor(), no_bias,
            conv_stride, conv_padding, conv_dilation, false,
            conv_output_padding, static_cast<int64_t>(hc_hidden_size_),
            conv_output);
        auto conv_activated = infinilm::runtime::Tensor::empty(
            runtime, conv_output->shape(), hidden_states->dtype());
        infinilm::execution::submit<infini::ops::Silu>(
            runtime, infini::ops::Silu::DefaultConfig(runtime.device().type()),
            conv_output, conv_activated);
        auto conv_flat = conv_activated->permute({0, 2, 1})
                                      ->contiguous(runtime)
                                      ->view({tokens, hc_hidden_size_});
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

        for (size_t request = 0; request < batch; ++request) {
            auto &history = ngram_history_[request];
            for (size_t column = 0; column < sequence; ++column) {
                history.push_back(ids[request * sequence + column]);
            }
            if (history.size() > ngram_size_ - 1) {
                history.erase(
                    history.begin(),
                    history.end() - static_cast<std::ptrdiff_t>(ngram_size_ - 1));
            }
        }
        if (debug) ple_dump_first8("result", result_flat, runtime);
        return result_flat->view(hidden_shape);
    }

    auto key = key_proj_cpu_->forward(*cpu_runtime_, embeddings_cpu);
    auto value = value_proj_cpu_->forward(*cpu_runtime_, embeddings_cpu);
    if (debug) {
        std::cerr << "[Qwen4MoePLE] key first8:";
        const auto *key_words = reinterpret_cast<const std::uint16_t *>(key->data());
        for (size_t i = 0; i < 8; ++i) std::cerr << ' ' << bf16_to_float(key_words[i]);
        std::cerr << std::endl;
        std::cerr << "[Qwen4MoePLE] value first8:";
        const auto *value_words = reinterpret_cast<const std::uint16_t *>(value->data());
        for (size_t i = 0; i < 8; ++i) std::cerr << ' ' << bf16_to_float(value_words[i]);
        std::cerr << std::endl;
    }
    std::vector<float> key_float(tokens * hc_hidden_size_);
    std::vector<float> value_float(tokens * hidden_size_);
    std::vector<float> hidden_float(tokens * hc_hidden_size_);
    const auto *key_words = reinterpret_cast<const std::uint16_t *>(key->data());
    const auto *value_words = reinterpret_cast<const std::uint16_t *>(value->data());
    const auto *hidden_words = reinterpret_cast<const std::uint16_t *>(hidden_flat->data());
    for (size_t i = 0; i < key_float.size(); ++i) {
        key_float[i] = bf16_to_float(key_words[i]);
        hidden_float[i] = bf16_to_float(hidden_words[i]);
    }
    for (size_t i = 0; i < value_float.size(); ++i) {
        value_float[i] = bf16_to_float(value_words[i]);
    }

    std::array<std::vector<float>, 4> norm_key_weights;
    std::array<std::vector<float>, 4> norm_query_weights;
    std::array<std::vector<float>, 4> norm_conv_weights;
    for (size_t g = 0; g < hc_count_; ++g) {
        norm_key_weights[g].resize(hidden_size_);
        norm_query_weights[g].resize(hidden_size_);
        norm_conv_weights[g].resize(hidden_size_);
        const auto *key_weight_words = reinterpret_cast<const std::uint16_t *>(
            norm_key_weights_cpu_[g]->data());
        const auto *query_weight_words = reinterpret_cast<const std::uint16_t *>(
            norm_query_weights_cpu_[g]->data());
        const auto *conv_weight_words = reinterpret_cast<const std::uint16_t *>(
            norm_conv_weights_cpu_[g]->data());
        for (size_t i = 0; i < hidden_size_; ++i) {
            norm_key_weights[g][i] = bf16_to_float(key_weight_words[i]);
            norm_query_weights[g][i] = bf16_to_float(query_weight_words[i]);
            norm_conv_weights[g][i] = bf16_to_float(conv_weight_words[i]);
        }
    }

    std::vector<float> gated_float(tokens * hc_hidden_size_);
    std::vector<std::uint16_t> gated_words(tokens * hc_hidden_size_);
    std::vector<std::uint16_t> normed_words(tokens * hc_hidden_size_);
    std::vector<float> normed_float(tokens * hc_hidden_size_);
    const float sqrt_hidden = std::sqrt(static_cast<float>(hidden_size_));
    const double eps = rms_norm_eps_;
    for (size_t token = 0; token < tokens; ++token) {
        for (size_t stream = 0; stream < hc_count_; ++stream) {
            const size_t base = token * hc_hidden_size_ + stream * hidden_size_;
            const float *k = key_float.data() + base;
            const float *q = hidden_float.data() + base;
            const float *v = value_float.data() + token * hidden_size_;
            float *g = gated_float.data() + base;
            float *n = normed_float.data() + base;

            float k_square_sum = 0.0f;
            float q_square_sum = 0.0f;
            for (size_t i = 0; i < hidden_size_; ++i) {
                k_square_sum += k[i] * k[i];
                q_square_sum += q[i] * q[i];
            }
            const float k_inv_rms = 1.0f / std::sqrt(k_square_sum / hidden_size_ + eps);
            const float q_inv_rms = 1.0f / std::sqrt(q_square_sum / hidden_size_ + eps);

            float dot = 0.0f;
            for (size_t i = 0; i < hidden_size_; ++i) {
                const float kn = bf16_to_float(float_to_bf16(
                    k[i] * k_inv_rms * norm_key_weights[stream][i]));
                const float qn = bf16_to_float(float_to_bf16(
                    q[i] * q_inv_rms * norm_query_weights[stream][i]));
                const float product = bf16_to_float(float_to_bf16(kn * qn));
                dot += product;
            }
            dot = bf16_to_float(float_to_bf16(dot));
            const float d = bf16_to_float(float_to_bf16(dot / sqrt_hidden));
            const float sign = d < 0.0f ? -1.0f : (d > 0.0f ? 1.0f : 0.0f);
            const float magnitude = bf16_to_float(float_to_bf16(
                std::sqrt(std::max(std::abs(d), 1e-6f))));
            const float gate = bf16_to_float(float_to_bf16(
                sigmoid(sign * magnitude)));

            float gated_square_sum = 0.0f;
            for (size_t i = 0; i < hidden_size_; ++i) {
                g[i] = bf16_to_float(float_to_bf16(gate * v[i]));
                gated_words[base + i] = float_to_bf16(g[i]);
                gated_square_sum += g[i] * g[i];
            }
            const float gated_inv_rms =
                1.0f / std::sqrt(gated_square_sum / hidden_size_ + eps);
            for (size_t i = 0; i < hidden_size_; ++i) {
                n[i] = bf16_to_float(float_to_bf16(
                    g[i] * gated_inv_rms * norm_conv_weights[stream][i]));
                normed_words[base + i] = float_to_bf16(n[i]);
            }
        }
    }

    const auto *conv_weights = reinterpret_cast<const std::uint16_t *>(
        conv_weight_cpu_->data());
    std::vector<std::uint16_t> result_words(tokens * hc_hidden_size_);
    const size_t state_len = (conv_kernel_size_ - 1) * short_conv_dilation_;
    const size_t channels = hc_hidden_size_;
    for (size_t token = 0; token < tokens; ++token) {
        const size_t request = token / sequence;
        const size_t column = token % sequence;
        const auto &old_state = short_conv_state_[request];
        for (size_t channel = 0; channel < hc_hidden_size_; ++channel) {
            float acc = 0.0f;
            for (size_t tap = 0; tap < conv_kernel_size_; ++tap) {
                const int64_t relative_index =
                    static_cast<int64_t>(column) +
                    static_cast<int64_t>(tap * short_conv_dilation_);
                float tap_value = 0.0f;
                if (relative_index < static_cast<int64_t>(state_len)) {
                    if (!old_state.empty()) {
                        tap_value = bf16_to_float(
                            old_state[static_cast<size_t>(relative_index) * channels + channel]);
                    }
                } else {
                    const int64_t current_index = relative_index - static_cast<int64_t>(state_len);
                    if (current_index >= 0 && current_index < static_cast<int64_t>(sequence)) {
                        const size_t source = request * sequence + static_cast<size_t>(current_index);
                        tap_value = bf16_to_float(normed_words[source * channels + channel]);
                    }
                }
                acc += bf16_to_float(conv_weights[channel * conv_kernel_size_ + tap]) * tap_value;
            }
            const float conv_rounded = bf16_to_float(float_to_bf16(acc));
            const float conv_output =
                bf16_to_float(float_to_bf16(silu(conv_rounded)));
            const size_t index = token * hc_hidden_size_ + channel;
            const float gated_value = bf16_to_float(gated_words[index]);
            const float ple_rounded = bf16_to_float(float_to_bf16(
                gated_value + conv_output));
            result_words[index] = float_to_bf16(ple_rounded + hidden_float[index]);
        }
    }

    for (size_t request = 0; request < batch; ++request) {
        std::vector<std::uint16_t> window(state_len * channels, 0);
        if (!short_conv_state_[request].empty()) {
            window = short_conv_state_[request];
        }
        for (size_t column = 0; column < sequence; ++column) {
            const size_t token = request * sequence + column;
            for (size_t channel = 0; channel < channels; ++channel) {
                window.push_back(normed_words[token * channels + channel]);
            }
        }
        if (window.size() > state_len * channels) {
            window.erase(
                window.begin(),
                window.end() - static_cast<std::ptrdiff_t>(state_len * channels));
        }
        short_conv_state_[request] = std::move(window);
    }
    for (size_t request = 0; request < batch; ++request) {
        auto &history = ngram_history_[request];
        for (size_t column = 0; column < sequence; ++column) {
            history.push_back(ids[request * sequence + column]);
        }
        if (history.size() > ngram_size_ - 1) {
            history.erase(
                history.begin(),
                history.end() - static_cast<std::ptrdiff_t>(ngram_size_ - 1));
        }
    }
    auto result_cpu = infinilm::runtime::Tensor::empty(
        *cpu_runtime_, hidden_shape, hidden_states->dtype());
    auto *destination = reinterpret_cast<std::uint16_t *>(result_cpu->data());
    std::memcpy(destination, result_words.data(), result_words.size() * sizeof(std::uint16_t));
    auto result = infinilm::runtime::Tensor::empty(
        runtime, hidden_shape, hidden_states->dtype());
    result->copy_from(runtime, result_cpu);
    return result;
}

} // namespace infinilm::models::qwen4_moe












