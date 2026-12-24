#include "qwen4_attention.hpp"
#include "../../layers/linear/linear.hpp"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <optional>

namespace infinilm::models::qwen4_moe {
using runtime::DataType;
using runtime::Tensor;

Qwen4Attention::Qwen4Attention(runtime::Runtime &rt, std::shared_ptr<config::ModelConfig> cfg,
                               size_t layer, const engine::distributed::RankInfo &rank,
                               backends::AttentionBackend backend)
    : Qwen35Attention(rt, cfg, layer, rank, backend) {
#if __has_include(<base/build_qsa_metadata.h>)
    const auto &settings = cfg->get_config_json();
    if (!settings.contains("indexer_n_heads") ||
        infini::ops::BuildQsaMetadata::active_implementation_indices(rt.device().type()).empty()) {
        return;
    }
    if (cfg->get_dtype() != DataType::kBFloat16 || head_dim_ != 256 || num_key_value_heads_ != 1 ||
        settings.value("indexer_n_heads", 0) != 4 || settings.value("indexer_head_dim", 0) != 128 ||
        settings.value("indexer_kv_heads", 0) != 1 || settings.value("indexer_budget", 0) != 2048 ||
        settings.value("indexer_compress_ratio", 0) != 4) {
        throw std::invalid_argument("Qwen4 QSA requires BF16, one local KV head and a 4x128 indexer");
    }
    eps_ = cfg->get<double>("rms_norm_eps");
    projection_ = bind_child("indexer.index_qk_proj",
                             std::make_shared<layers::linear::ReplicatedLinear>(
                                 rt, hidden_size_, 640, false, DataType::kBFloat16));
    q_delta_ = weights::Weight(rt, {128}, DataType::kBFloat16);
    k_delta_ = weights::Weight(rt, {128}, DataType::kBFloat16);
    bind_weight("indexer.q_layernorm.weight", q_delta_);
    bind_weight("indexer.k_layernorm.weight", k_delta_);
#endif
}

void Qwen4Attention::reset_index_cache(runtime::Runtime &rt, const Tensor &kv) {
    if (!projection_) return;
    const auto count = kv->size(1);
    const auto block = kv->size(2);
    if (block % 4 || block < 4 || 4096 % block) {
        throw std::invalid_argument("Qwen4 QSA page size must divide 4096 and be a multiple of four");
    }
    // A compressed page follows the physical KV page across prefix reuse.
    // Only the uncompressed tail needs a circular buffer and three MRoPE coordinates.
    compressed_ = Tensor::empty(rt, {count, block / 4, 1, 128}, DataType::kBFloat16);
    suffix_ = Tensor::empty(rt, {count, 4, 1, 140}, DataType::kBFloat16);
    if (!trig_) {
        const auto &cos = mrope_->cos_cache();
        const auto &sin = mrope_->sin_cache();
        if (cos->size(1) != 32 || cos->dtype() != DataType::kBFloat16)
            throw std::invalid_argument("Qwen4 QSA requires 64 BF16 rotary channels");
        trig_ = Tensor::empty(rt, {cos->size(0), 64}, cos->dtype());
        const auto config = infini::ops::Copy::DefaultConfig(rt.device().type());
        execution::submit<infini::ops::Copy>(rt, config, cos, false, trig_->narrow({{1, 0, 32}}));
        execution::submit<infini::ops::Copy>(rt, config, sin, false, trig_->narrow({{1, 32, 32}}));
    }
}

Tensor Qwen4Attention::forward(const Tensor &positions, const Tensor &hidden,
                               global_state::ForwardContext &ctx) {
    if (!projection_) return Qwen35Attention::forward(positions, hidden, ctx);
#if __has_include(<base/build_qsa_metadata.h>)
    auto &rt = ctx.require_runtime();
    auto &meta = ctx.attn_metadata;
    const auto dev = rt.device().type();
    auto kv = ctx.kv_cache_vec.at(layer_idx_);
    const auto &table = meta.block_tables.value();
    const size_t n = hidden->size(1), b = table->size(0), block = kv->size(2);
    if (!compressed_ || hidden->size(0) != 1)
        throw std::invalid_argument("Qwen4 QSA requires initialized paged KV");
    auto allocate = [&](runtime::Shape shape, DataType dtype = DataType::kBFloat16) {
        return Tensor::empty(rt, shape, dtype);
    };
    auto copy = [&](const Tensor &src) {
        if (src->is_contiguous()) return src;
        auto dst = allocate(src->shape(), src->dtype());
        execution::submit<infini::ops::Copy>(rt, infini::ops::Copy::DefaultConfig(dev), src, false, dst);
        return dst;
    };
    auto owners = allocate({n}, DataType::kInt32);
    auto logical = allocate({n}, DataType::kInt64);
    auto visible = allocate({n}, DataType::kInt32);
    auto slots = allocate({n}, DataType::kInt64);
    auto state_slots = allocate({n}, DataType::kInt64);
    auto state_table = allocate({b, 1}, DataType::kInt32);
    auto work = allocate({n, 2}, DataType::kInt32);
    auto pages = allocate({b, table->size(1)}, DataType::kInt32);
    const auto &starts = meta.input_offsets.value();
    using namespace infini::ops;
    execution::submit<BuildQsaMetadata>(
        rt, BuildQsaMetadata::DefaultConfig(dev), starts, meta.total_sequence_lengths.value(),
        table, int64_t(block), owners, logical, visible, slots, state_slots, state_table, work, pages);
    auto x = hidden;
    auto packed = projection_->forward(rt, x)->view({n, 640});
    auto iq = copy(packed->narrow({{1, 0, 512}}));
    auto ik = copy(packed->narrow({{1, 512, 128}}));
    auto index_q = allocate({n, 4, 128});
    auto pos = positions->numel() == n ? copy(positions)->view({n}) : copy(positions)->view({3, n});
    execution::submit<QsaPreIndexer>(
        rt, QsaPreIndexer::DefaultConfig(dev), iq, ik, pos, trig_, q_delta_.tensor(), k_delta_.tensor(),
        state_slots, state_table, starts, logical, slots, work, eps_, int64_t(4),
        std::optional<std::vector<int64_t>>{{11, 11, 10}}, std::optional<int64_t>{128},
        index_q, suffix_, compressed_);
    auto selected = allocate({n, 512}, DataType::kInt32);
    if (n == b) {
        execution::submit<QsaSelectPagedDecode>(
            rt, QsaSelectPagedDecode::DefaultConfig(dev), index_q, compressed_, pages, visible,
            int64_t(2048), int64_t(4), int64_t(1), selected);
    } else {
        execution::submit<QsaSelectPagedPrefill>(
            rt, QsaSelectPagedPrefill::DefaultConfig(dev), index_q, compressed_, pages, starts, visible,
            int64_t(2048), int64_t(4), int64_t(n), selected, int64_t(block * table->size(1)));
    }
    auto indices = allocate({n, 2052}, DataType::kInt32);
    execution::submit<ExpandQsaBlockIndices>(
        rt, ExpandQsaBlockIndices::DefaultConfig(dev), selected, logical, visible,
        int64_t(4), int64_t(2048), indices);
    auto [q, gate, k, v] = qkv_proj_->forward_split(rt, x);
    auto query = q_norm_->forward(rt, q->view({n, num_attention_heads_, 256}));
    auto key = k_norm_->forward(rt, k->view({n, 1, 256}));
    std::tie(query, key) = mrope_->forward(rt, query, key, positions);
    auto kc = kv->narrow({{0, 0, 1}})->squeeze(0);
    auto vc = kv->narrow({{0, 1, 1}})->squeeze(0);
    const auto store = QsaStoreCacheRows::DefaultConfig(dev);
    execution::submit<QsaStoreCacheRows>(rt, store, kc, meta.slot_mapping.value(), key);
    execution::submit<QsaStoreCacheRows>(rt, store, vc, meta.slot_mapping.value(), v->view({n, 1, 256}));
    auto out = allocate(query->shape());
    execution::submit<QsaSparsePagedAttention>(
        rt, QsaSparsePagedAttention::DefaultConfig(dev), copy(query), kc, vc,
        indices, pages, owners, copy(gate), n != b, out);
    auto flat = out->view({1, n, num_attention_heads_ * 256});
    return o_proj_->forward(rt, flat);
#else
    throw std::logic_error("QSA provider missing");
#endif
}
} // namespace infinilm::models::qwen4_moe
