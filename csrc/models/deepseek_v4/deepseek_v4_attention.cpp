#include "deepseek_v4_attention.hpp"
#include "deepseek_v4_decode_graph.hpp"
#include "deepseek_v4_ops.hpp"
#include <infini/ops.h>

namespace infinilm::models::deepseek_v4::fp8 {
DeepseekV4Attention::DeepseekV4Attention(Runtime &runtime, const config::ModelConfig &config, size_t layer,
                                         const engine::distributed::RankInfo &rank)
    : heads_(config.get<size_t>("num_attention_heads") / rank.tp_size), groups_(config.get<size_t>("o_groups") / rank.tp_size),
      o_rank_(config.get<size_t>("o_lora_rank")), ratio_(config.get<std::vector<size_t>>("compress_ratios")[layer]),
      window_(config.get<size_t>("sliding_window")), eps_(config.get<double>("rms_norm_eps")),
      communicator_(rank.tp_size > 1 ? rank.comm : nullptr) {
    const auto hidden = config.get<size_t>("hidden_size"), q_rank = config.get<size_t>("q_lora_rank");
    const auto bf16 = DataType::kBFloat16;
    const auto quant = config.get_quantization_method();
    wqkv_a_ = std::make_shared<nn::BaseLinear>(runtime, hidden, q_rank + 512, quant, false, bf16, 0);
    for (auto &param : wqkv_a_->split_params({{"wq_a", 0, q_rank}, {"wkv", q_rank, 512}}, 0, 1, -1)) {
        bind_weight(param.full_name, std::move(param.param));
    }
    q_norm_ = bind_weight("q_norm.weight", weights::Weight(runtime, {q_rank}, bf16));
    wq_b_ = bind_child("wq_b", std::make_shared<nn::BaseLinear>(runtime, q_rank, config.get<size_t>("num_attention_heads") * 512,
                                                                quant, false, bf16, 0, rank.tp_rank, rank.tp_size));
    kv_norm_ = bind_weight("kv_norm.weight", weights::Weight(runtime, {512}, bf16));
    const auto global_groups = config.get<size_t>("o_groups");
    wo_a_ = bind_weight("wo_a.weight", weights::Weight(runtime, {global_groups * o_rank_, heads_ * 512 / groups_},
                                                       DataType::kUInt8, 0, rank.tp_rank, rank.tp_size));
    wo_a_scale_ = bind_weight("wo_a.scale", weights::Weight(runtime, {global_groups * o_rank_ / 128, heads_ * 512 / groups_ / 128},
                                                            DataType::kFloat32, 0, rank.tp_rank, rank.tp_size));
    wo_b_ = bind_child("wo_b", std::make_shared<nn::BaseLinear>(runtime, global_groups * o_rank_, hidden, quant, false, bf16,
                                                                1, rank.tp_rank, rank.tp_size));
    sink_ = bind_weight("attn_sink", weights::Weight(runtime, {config.get<size_t>("num_attention_heads")}, DataType::kFloat32,
                                                     0, rank.tp_rank, rank.tp_size));
    if (ratio_) {
        // Both compressors and the indexer head weights project the same input.
        const size_t width = 2 * 512 * (ratio_ == 4 ? 2 : 1);
        const size_t index_width = ratio_ == 4 ? 4 * 128 + config.get<size_t>("index_n_heads") : 0;
        compressor_proj_ = Tensor::empty_parameter(runtime, {width + index_width, hidden}, bf16);
        compressor_ = bind_child("compressor", std::make_shared<DeepseekV4Compressor>(runtime, config, ratio_, 512, compressor_proj_->narrow({{0, 0, width}})));
        if (index_width) {
            indexer_ = bind_child("indexer", std::make_shared<DeepseekV4Indexer>(runtime, config, compressor_proj_->narrow({{0, width, index_width}})));
        }
    }
}

Tensor DeepseekV4QueryInput::project(Runtime &runtime, const nn::BaseLinear &linear) const {
    if (!scales) {
        auto input = values;
        return linear.forward(runtime, input);
    }
    const auto weight = linear.weight();
    if (linear.has_bias() || linear.alpha() != 1.0f || linear.get_quantization()->get_quant_scheme() != quantization::QuantScheme::BLOCK_FP8) {
        throw std::invalid_argument("Packed DeepSeek V4 queries require unbiased block FP8 projections with unit scale");
    }
    auto output = Tensor::empty(runtime, {values->size(0), weight->size(0)}, DataType::kBFloat16);
    using Op = infini::ops::Fp8Gemm;
    execution::submit<Op>(runtime, Op::DefaultConfig(runtime.device().type()), values, weight, scales,
                          linear.get_parameter_ref("scale").tensor(), output);
    return output;
}

bool DeepseekV4Attention::accepts_packed_input() const {
    return !wqkv_a_->has_bias() && wqkv_a_->alpha() == 1.0f && wqkv_a_->get_quantization()
        && wqkv_a_->get_quantization()->get_quant_scheme() == quantization::QuantScheme::BLOCK_FP8;
}

DeepseekV4Attention::Projection DeepseekV4Attention::project(Runtime &runtime, const Tensor &x,
                                                             const Tensor &positions, const Tensor &table, bool select, const DecodeGraphPlan *plan,
                                                             const Tensor &raw_cache, const DeepseekV4QueryInput &packed, size_t layer) const {
    const auto type = runtime.device().type();
    const auto tokens = x->size(0);
    auto input = x;
    const auto q_rank = q_norm_->size(0);
    auto projected = packed.scales ? packed.project(runtime, *wqkv_a_) : wqkv_a_->forward(runtime, input);
    const auto raw_query = projected->narrow({{1, 0, q_rank}});
    DeepseekV4QueryInput qr;
    if (plan && tokens < 64 && q_rank == 1024
        && execution::has_implementation<infini::ops::RmsNormPackInfinilm>(type)) {
        using Pack = infini::ops::RmsNormPackInfinilm;
        qr.values = Tensor::empty(runtime, {tokens, q_rank}, DataType::kUInt8);
        qr.scales = Tensor::empty(runtime, {tokens, q_rank / 128}, DataType::kFloat32);
        execution::submit<Pack>(runtime, Pack::DefaultConfig(type), raw_query, q_norm_, static_cast<float>(eps_), qr.values, qr.scales);
    } else {
        qr.values = norm(runtime, raw_query, q_norm_, eps_);
    }
    auto q = qr.project(runtime, *wq_b_)->view({tokens, heads_, 512});
    auto key = projected->narrow({{1, q_rank, 512}});
    Tensor raw_batch;
    // This specialization preserves the original reduction trees for small decode batches.
    if (plan && tokens < 64 && execution::has_implementation<infini::ops::QkNormRopeInfinilm>(type)
        && tokens * heads_ < 512 && table->size(1) == 64 && table->is_contiguous()
        && positions->is_contiguous() && q->is_contiguous() && q->dtype() == DataType::kBFloat16
        && key->dtype() == DataType::kBFloat16) {
        if (raw_cache && plan->storage->raw_capacity == 256
            && execution::has_implementation<infini::ops::QkNormRopeStoreInfinilm>(type)) {
            if (select && indexer_ && indexer_->heads() == 64 && plan->tokens->size(1) <= 2
                && execution::has_implementation<infini::ops::QkNormRopeIndexInfinilm>(type)) {
                // Keep both original GEMMs. Share only the independent postprocessing.
                auto projected_cache = fp8::project(runtime, x, compressor_proj_);
                auto index = qr.project(runtime, indexer_->query_linear())->view({tokens, 64, 128});
                const auto rows = plan->mqa_scores->size(0);
                DeepseekV4Indexer::Projection indexed;
                indexed.compressed = projected_cache->narrow({{1, 2048, 512}});
                indexed.query = Tensor::empty(runtime, {rows, 64, 128}, DataType::kUInt8);
                indexed.weights = Tensor::empty(runtime, {rows, 64}, DataType::kFloat32);
                // At low occupancy, schedule both independent compressor
                // blocks alongside QK and index rotation in the same launch.
                if (plan->slots->numel() <= 4 && plan->role == DecodeGraphRole::TargetVerify) {
                    const auto &pages = plan->storage->layers[layer];
                    const auto stride = pages.compressed->size(0) / plan->storage->rows * pages.compressed_page_size;
                    auto main = projected_cache->narrow({{1, 0, 2048}});
                    if (compressor_->store_decode(runtime, main, plan->starts, plan->slots, pages, stride, table,
                                                  &indexer_->compressor(), indexed.compressed, plan->storage->capacity / 4,
                                                  {q, key, kv_norm_, positions, index, projected_cache->narrow({{1, 2560, 64}}), indexer_->factors()},
                                                  {q, raw_cache, indexed.query, indexed.weights})) {
                        return {q, raw_batch, main, indexed, true};
                    }
                }
                using Op = infini::ops::QkNormRopeIndexInfinilm;
                execution::submit<Op>(runtime, Op::DefaultConfig(type), q, key, kv_norm_, positions, table,
                                      plan->starts, plan->slots, index, projected_cache->narrow({{1, 2560, 64}}),
                                      indexer_->factors(), static_cast<float>(eps_), q, raw_cache,
                                      indexed.query, indexed.weights);
                return {q, raw_batch, projected_cache->narrow({{1, 0, 2048}}), indexed};
            }
            using Op = infini::ops::QkNormRopeStoreInfinilm;
            execution::submit<Op>(runtime, Op::DefaultConfig(type), q, key, kv_norm_, positions, table,
                                  plan->starts, plan->slots, static_cast<float>(eps_), q, raw_cache);
        } else {
            using Op = infini::ops::QkNormRopeInfinilm;
            raw_batch = Tensor::empty(runtime, key->shape(), key->dtype());
            execution::submit<Op>(runtime, Op::DefaultConfig(type), q, key, kv_norm_, positions, table,
                                  static_cast<float>(eps_), q, raw_batch);
        }
    } else {
        execution::submit<infini::ops::RmsNormSelf>(runtime, infini::ops::RmsNormSelf::DefaultConfig(type), q, eps_, q);
        raw_batch = norm(runtime, key, kv_norm_, eps_);
        rope(runtime, q, positions, table, raw_batch);
    }
    auto compressed = compressor_ ? fp8::project(runtime, x, compressor_proj_) : Tensor{};
    DeepseekV4Indexer::Projection indexed;
    if (indexer_) {
        const size_t width = 4 * 512;
        auto projection = compressed->narrow({{1, width, compressed->size(1) - width}});
        indexed = indexer_->project(runtime, projection, qr, positions, table, select, plan);
        compressed = compressed->narrow({{1, 0, width}});
    }
    return {q, raw_batch, compressed, indexed};
}

Tensor DeepseekV4Attention::forward(Runtime &runtime, const Tensor &x,
                                    const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4LayerState *> &states,
                                    const std::vector<Tensor> &positions, const Tensor &query_positions, const Tensor &table,
                                    size_t sequence, size_t offset, MlaSchedules &schedules) const {
    const auto type = runtime.device().type();
    const auto tokens = x->size(0);
    struct Segment {
        size_t local, row, length, start, compressed, query_offset, kv_offset, scratch_page;
    };
    std::vector<Segment> segments;
    size_t initial_tokens = 0, paged_tokens = 0, kv_tokens = 0, scratch_pages = 0;
    size_t initial_width = window_, paged_width = window_;
    bool use_scratch = false;
    cache::DeepseekV4LayerState *paged_state = nullptr;
    for (size_t local = 0; local < tokens;) {
        const auto row = (offset + local) / sequence, position = (offset + local) % sequence;
        const auto length = std::min(tokens - local, sequence - position), start = starts[row] + position;
        const auto compressed = ratio_ ? (start + length) / ratio_ : 0;
        const auto width = (window_ + (indexer_ ? std::min(indexer_->topk(), compressed) : compressed) + 63) / 64 * 64;
        Segment segment{local, row, length, start, compressed, 0, 0, 0};
        if (!start) {
            segment.query_offset = initial_tokens;
            segment.kv_offset = kv_tokens;
            initial_tokens += length;
            kv_tokens += length + compressed;
            initial_width = std::max(initial_width, width);
        } else {
            segment.query_offset = paged_tokens;
            segment.scratch_page = scratch_pages;
            const auto raw_count = std::min(start, window_ - 1) + length;
            scratch_pages += (raw_count + cache::DeepseekV4LayerState::raw_page_size - 1) / cache::DeepseekV4LayerState::raw_page_size;
            paged_tokens += length;
            paged_width = std::max(paged_width, width);
            use_scratch = use_scratch || raw_count > states[row]->raw_kv->size(0) * cache::DeepseekV4LayerState::raw_page_size;
            paged_state = states[row];
        }
        segments.push_back(segment);
        local += length;
    }
    const bool mixed = initial_tokens && paged_tokens;
    const bool select = indexer_ && std::any_of(segments.begin(), segments.end(), [&](const auto &segment) {
                            return segment.compressed > indexer_->topk();
                        });
    auto projected = project(runtime, x, query_positions, table, select);
    if (std::any_of(states.begin(), states.end(), [](const auto state) {
            return state->compressor.checkpointed || state->index_compressor.checkpointed;
        })) {
        // Keep one batch snapshot while pooling consumes row-strided views.
        for (auto value : {&projected.compressed, &projected.indexed.compressed}) {
            if (*value) {
                auto saved = Tensor::empty(runtime, (*value)->shape(), (*value)->dtype());
                copy(runtime, *value, saved);
                *value = saved;
            }
        }
    }
    auto q = projected.query, raw_batch = projected.raw;
    auto out = Tensor::empty(runtime, q->shape(), q->dtype());
    Tensor initial_q, initial_out, initial_kv, initial_indices, initial_lengths;
    if (initial_tokens) {
        initial_q = mixed ? Tensor::empty(runtime, {initial_tokens, heads_, 512}, DataType::kBFloat16) : q;
        initial_out = mixed ? Tensor::empty(runtime, initial_q->shape(), DataType::kBFloat16) : out;
        initial_kv = Tensor::empty(runtime, {kv_tokens, 512}, DataType::kBFloat16);
        initial_indices = Tensor::empty(runtime, {initial_tokens, 1, initial_width}, DataType::kInt32);
        initial_lengths = Tensor::empty(runtime, {initial_tokens}, DataType::kInt32);
        fill(runtime, initial_lengths, initial_width);
    }
    Tensor paged_q, paged_out, paged_cache, raw_indices, lengths;
    std::optional<Tensor> extra_cache, extra_indices, extra_lengths;
    MlaSchedule *schedule = nullptr;
    if (paged_tokens) {
        schedule = &schedules[{ratio_, offset}];
        paged_q = mixed ? Tensor::empty(runtime, {paged_tokens, heads_, 512}, DataType::kBFloat16) : q;
        paged_out = mixed ? Tensor::empty(runtime, paged_q->shape(), DataType::kBFloat16) : out;
        paged_cache = use_scratch ? Tensor::empty(runtime, {scratch_pages, paged_state->raw_kv->size(1)}, DataType::kUInt8)
                                  : paged_state->raw_pages;
        raw_indices = Tensor::empty(runtime, {paged_tokens, 1, 1, window_}, DataType::kInt32);
        if (!schedule->lengths) {
            schedule->lengths = Tensor::empty(runtime, {paged_tokens}, DataType::kInt32);
            if (paged_width > window_) {
                schedule->extra_lengths = Tensor::empty(runtime, {paged_tokens}, DataType::kInt32);
            }
        }
        lengths = schedule->lengths;
        extra_lengths = schedule->extra_lengths;
        if (paged_width > window_) {
            extra_cache = paged_state->compressed_pages;
            extra_indices = Tensor::empty(runtime, {paged_tokens, 1, 1, paged_width - window_}, DataType::kInt32);
        }
    }
    const auto &indexed = projected.indexed;
    std::vector<Tensor> stored_values, stored_slots, stored_caches;
    std::vector<int64_t> stored_page_sizes;
    std::vector<Tensor> selected_rows, raw_index_rows, extra_index_rows, raw_length_rows, extra_length_rows;
    std::vector<int64_t> index_starts, raw_offsets, extra_offsets, raw_capacities, consecutive_counts;
    std::vector<Tensor> compressed_rows;
    std::vector<size_t> segment_starts;
    std::vector<cache::DeepseekV4CompressState *> compressor_states;
    std::vector<cache::DeepseekV4LayerState *> index_states;
    std::vector<DeepseekV4Indexer::Projection> index_projections;
    for (const auto &segment : segments) {
        const auto [local, row, length, start, compressed, query_offset, kv_offset, scratch_page] = segment;
        auto &state = *states[row];
        if (!start) {
            qdq(runtime, raw_batch->narrow({{0, local, length}}));
        }
        if (ratio_) {
            compressed_rows.push_back(projected.compressed->narrow({{0, local, length}}));
            segment_starts.push_back(start);
            compressor_states.push_back(&state.compressor);
        }
        if (indexer_) {
            index_projections.push_back({indexed.query ? indexed.query->narrow({{0, local, length}}) : Tensor{},
                                         indexed.weights ? indexed.weights->narrow({{0, local, length}}) : Tensor{},
                                         indexed.compressed->narrow({{0, local, length}})});
            index_states.push_back(&state);
        }
    }
    auto added = ratio_ ? compressor_->forward(runtime, compressed_rows, segment_starts, compressor_states, table) : Tensor{};
    auto segment_indices = indexer_ ? indexer_->forward(runtime, index_projections, segment_starts, index_states, table)
                                    : std::vector<Tensor>(segments.size());
    size_t added_offset = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto &segment = segments[i];
        const auto count = ratio_ ? segment.compressed - segment.start / ratio_ : 0;
        if (count) {
            auto &state = *states[segment.row];
            stored_values.push_back(added->narrow({{0, added_offset, count}}));
            stored_slots.push_back(positions[segment.row]->narrow({{0, segment.start / ratio_, count}}));
            stored_page_sizes.push_back(state.compressed_page_size);
            stored_caches.push_back(state.compressed_kv);
        }
        added_offset += count;
        if (!indexer_) {
            segment_indices[i] = Tensor::empty(runtime, {segment.length, 0}, DataType::kInt32);
        }
    }
    if (initial_tokens && !stored_values.empty()) {
        // Prefill gathers the newly quantized compressed rows below.
        execution::submit<infini::ops::MlaCacheStoreInfinilm>(runtime, infini::ops::MlaCacheStoreInfinilm::DefaultConfig(type),
                                                              stored_values, stored_slots, stored_page_sizes, stored_caches);
        stored_values.clear();
        stored_slots.clear();
        stored_page_sizes.clear();
        stored_caches.clear();
    }
    for (size_t i = 0; i < segments.size(); ++i) {
        const auto [local, row, length, start, compressed, query_offset, kv_offset, scratch_page] = segments[i];
        auto &state = *states[row];
        auto query = q->narrow({{0, local, length}});
        auto raw = raw_batch->narrow({{0, local, length}});
        auto selected = segment_indices[i];
        const int64_t consecutive = indexer_ && compressed <= indexer_->topk() ? compressed : -1;
        if (!start) {
            copy(runtime, raw, initial_kv->narrow({{0, kv_offset, length}}));
            if (compressed) {
                execution::submit<infini::ops::MlaCacheGatherInfinilm>(runtime, infini::ops::MlaCacheGatherInfinilm::DefaultConfig(type), state.compressed_kv,
                                                                       positions[row]->narrow({{0, 0, compressed}}),
                                                                       static_cast<int64_t>(state.compressed_page_size), initial_kv->narrow({{0, kv_offset + length, compressed}}));
            }
            execution::submit<infini::ops::SparseAttentionIndicesInfinilm>(runtime, infini::ops::SparseAttentionIndicesInfinilm::DefaultConfig(type),
                                                                           selected, static_cast<int64_t>(start), static_cast<int64_t>(window_), static_cast<int64_t>(ratio_),
                                                                           std::optional<int64_t>{kv_offset}, std::optional<int64_t>{kv_offset}, std::optional<int64_t>{},
                                                                           consecutive >= 0 ? std::optional<int64_t>{consecutive} : std::nullopt,
                                                                           initial_indices->narrow({{0, query_offset, length}}));
            if (mixed) {
                copy(runtime, query, initial_q->narrow({{0, query_offset, length}}));
            }
        } else {
            const auto history = std::min(start, window_ - 1), raw_count = history + length;
            if (use_scratch) {
                // Preserve history before the current chunk overwrites its ring slots.
                auto values = Tensor::empty(runtime, {raw_count, 512}, DataType::kBFloat16);
                execution::submit<infini::ops::MlaCacheGatherInfinilm>(runtime, infini::ops::MlaCacheGatherInfinilm::DefaultConfig(type), state.raw_kv,
                                                                       state.ring_slots->narrow({{0, start - history, history}}),
                                                                       static_cast<int64_t>(state.raw_page_size), values->narrow({{0, 0, history}}));
                copy(runtime, raw, values->narrow({{0, history, length}}));
                const auto pages = (raw_count + state.raw_page_size - 1) / state.raw_page_size;
                stored_values.push_back(values);
                stored_slots.push_back(length == 1 ? state.ring_slots->narrow({{0, start - history, raw_count}})
                                                   : positions[row]->narrow({{0, 0, raw_count}}));
                stored_page_sizes.push_back(state.raw_page_size);
                stored_caches.push_back(paged_cache->narrow({{0, scratch_page, pages}}));
            }
            const auto raw_offset = (use_scratch ? scratch_page : state.raw_page_offset) * state.raw_page_size;
            const int64_t extra_offset = static_cast<int64_t>(state.compressed_page_offset * state.compressed_page_size)
                                       - static_cast<int64_t>(length > 1 ? raw_count : window_);
            selected_rows.push_back(selected);
            consecutive_counts.push_back(consecutive);
            index_starts.push_back(start);
            raw_offsets.push_back(raw_offset);
            extra_offsets.push_back(extra_offset);
            raw_capacities.push_back(!use_scratch || length == 1 ? state.raw_kv->size(0) * state.raw_page_size : 0);
            raw_index_rows.push_back(raw_indices->narrow({{0, query_offset, length}})->view({length, 1, window_}));
            raw_length_rows.push_back(lengths->narrow({{0, query_offset, length}}));
            if (extra_cache) {
                extra_index_rows.push_back((*extra_indices)->narrow({{0, query_offset, length}})->view({length, 1, paged_width - window_}));
                extra_length_rows.push_back((*extra_lengths)->narrow({{0, query_offset, length}}));
            }
            if (mixed) {
                copy(runtime, query, paged_q->narrow({{0, query_offset, length}}));
            }
        }
        const auto kept = start && !use_scratch ? length : std::min(length, window_), source = length - kept;
        stored_values.push_back(raw->narrow({{0, source, kept}}));
        stored_slots.push_back(state.ring_slots->narrow({{0, start + source, kept}}));
        stored_page_sizes.push_back(state.raw_page_size);
        stored_caches.push_back(state.raw_kv);
    }
    execution::submit<infini::ops::MlaCacheStoreInfinilm>(runtime, infini::ops::MlaCacheStoreInfinilm::DefaultConfig(type),
                                                          stored_values, stored_slots, stored_page_sizes, stored_caches);
    if (initial_tokens) {
        execution::submit<infini::ops::SparseAttention>(runtime, infini::ops::SparseAttention::DefaultConfig(type),
                                                        initial_q, initial_kv->view({kv_tokens, 1, 512}), initial_indices, initial_lengths,
                                                        sink_, std::pow(512.0, -0.5), initial_out);
    }
    if (paged_tokens) {
        execution::submit<infini::ops::SparseAttentionIndicesInfinilm>(runtime, infini::ops::SparseAttentionIndicesInfinilm::DefaultConfig(type),
                                                                       selected_rows, index_starts, static_cast<int64_t>(window_), static_cast<int64_t>(ratio_),
                                                                       raw_offsets, extra_offsets, raw_capacities, consecutive_counts, raw_index_rows, extra_index_rows, raw_length_rows, extra_length_rows);
        if (!schedule->metadata) {
            schedule->metadata = Tensor::empty(runtime, {kMlaScheduleParts, 8}, DataType::kInt32);
            schedule->splits = Tensor::empty(runtime, {paged_tokens + 1}, DataType::kInt32);
            execution::submit<infini::ops::MlaMetadataInfinilm>(runtime, infini::ops::MlaMetadataInfinilm::DefaultConfig(type), lengths, extra_lengths,
                                                                static_cast<int64_t>(window_), static_cast<int64_t>(paged_width - window_), schedule->metadata, schedule->splits);
        }
        execution::submit<infini::ops::PagedSparseAttentionInfinilm>(runtime, infini::ops::PagedSparseAttentionInfinilm::DefaultConfig(type),
                                                                     paged_q->view({paged_tokens, 1, heads_, 512}), paged_cache, raw_indices, lengths, sink_,
                                                                     extra_cache, extra_indices, extra_lengths, schedule->metadata, schedule->splits,
                                                                     static_cast<int64_t>(paged_state->raw_page_size), static_cast<int64_t>(paged_state->compressed_page_size),
                                                                     std::pow(512.0, -0.5), paged_out->view({paged_tokens, 1, heads_, 512}));
    }
    for (const auto &segment : segments) {
        auto attended = out->narrow({{0, segment.local, segment.length}});
        if (mixed) {
            copy(runtime, (segment.start ? paged_out : initial_out)->narrow({{0, segment.query_offset, segment.length}}), attended);
        }
    }
    return output_projection(runtime, out, query_positions, table);
}

Tensor DeepseekV4Attention::output_projection(Runtime &runtime, Tensor out,
                                              const Tensor &query_positions, const Tensor &table, bool defer_reduce) const {
    const auto type = runtime.device().type();
    const auto tokens = out->size(0);
    auto low_rank = Tensor::empty(runtime, {groups_, tokens, o_rank_}, DataType::kBFloat16);
    const auto width = heads_ * 512 / groups_;
    auto bytes = Tensor::empty(runtime, {groups_, tokens, width}, DataType::kUInt8);
    auto scales = Tensor::empty(runtime, {groups_, tokens, width / 128}, DataType::kFloat32);
    execution::submit<infini::ops::RotaryEmbeddingQuant>(runtime, infini::ops::RotaryEmbeddingQuant::DefaultConfig(type),
                                                         query_positions, out, table, static_cast<int64_t>(512 - table->size(1)), false, true, int64_t{128}, bytes, scales);
    for (size_t group = 0; group < groups_; ++group) {
        execution::submit<infini::ops::Fp8Gemm>(runtime, infini::ops::Fp8Gemm::DefaultConfig(type),
                                                bytes->narrow({{0, group, 1}})->squeeze(0), wo_a_->narrow({{0, group * o_rank_, o_rank_}}),
                                                scales->narrow({{0, group, 1}})->squeeze(0), wo_a_scale_->narrow({{0, group * o_rank_ / 128, o_rank_ / 128}}),
                                                low_rank->narrow({{0, group, 1}})->squeeze(0));
    }
    auto merged = groups_ == 1 ? low_rank->view({tokens, o_rank_})
                               : low_rank->permute({1, 0, 2})->contiguous(runtime)->view({tokens, groups_ * o_rank_});
    auto result = wo_b_->forward(runtime, merged);
    if (communicator_ && !defer_reduce) {
        engine::distributed::allreduce_(runtime, result, result, infinicclSum, communicator_);
    }
    return result;
}
Tensor DeepseekV4Attention::forward_prepared(Runtime &runtime, const Tensor &x,
                                             DecodeGraphPlan &plan, size_t layer, const Tensor &table, MlaSchedules &schedules,
                                             bool defer_reduce, const DeepseekV4QueryInput &packed) const {
    const auto type = runtime.device().type();
    const auto batch = plan.tokens->size(0), count = plan.tokens->size(1);
    const auto &cache = plan.role == DecodeGraphRole::TargetVerify ? plan.storage->layers[layer] : plan.storage->mtp;
    auto &m = plan.attention.at(ratio_);
    auto p = project(runtime, x, plan.query_positions, table, indexer_ && plan.mqa_scores, &plan, cache.raw, packed, layer);
    const size_t compressed_stride = ratio_ ? cache.compressed->size(0) / plan.storage->rows * cache.compressed_page_size : 0;
    // Direct physical indexing requires the MQA row stride to equal the
    // compressed KV stride. The two layouts can differ on a partial page.
    const bool physical = indexer_ && plan.mqa_scores && count <= 2
                       && execution::has_implementation<infini::ops::PagedIndexerTopkInfinilm>(type)
                       && indexer_->topk() == 512 && m.extra->size(2) == 512
                       && compressed_stride == plan.storage->capacity / 4 && compressed_stride <= 2048;
    // Both pools must be updated before MQA reads the index. Keep the
    // projection references for MTP checkpoint and rollback in either path.
    const bool stored = p.pools_stored || (compressor_ && compressor_->store_decode(runtime, p.compressed, plan.starts, plan.slots, cache, compressed_stride, table, indexer_ ? &indexer_->compressor() : nullptr, p.indexed.compressed, plan.storage->capacity / 4));
    auto selected = indexer_ ? indexer_->forward_prepared(runtime, p.indexed, plan, layer, table, physical, stored)
                             : Tensor::empty(runtime, {batch, count, 0}, DataType::kInt32);
    if (compressor_) {
        if (!stored) {
            compressor_->store_prepared(runtime, p.compressed, plan.starts, plan.slots, cache, compressed_stride, table);
        }
        plan.projections[layer][0] = {p.compressed, compressor_->ape()};
    }
    // Layers with the same ratio share slot mappings unless the indexer
    // selects a different set of compressed rows for each layer.
    const bool first = schedules.try_emplace({ratio_, 0}).second;
    if (first || (!physical && selected->numel())) {
        // Populate shared raw indices and lengths once. For direct page
        // selection the temporary logical extra indices are unused.
        auto logical = physical ? Tensor::empty(runtime, {batch, count, 0}, DataType::kInt32) : selected;
        execution::submit<infini::ops::SparseAttentionIndicesInfinilm>(runtime, infini::ops::SparseAttentionIndicesInfinilm::DefaultConfig(type),
                                                                       logical, plan.starts, plan.slots, static_cast<int64_t>(window_), static_cast<int64_t>(ratio_),
                                                                       static_cast<int64_t>(plan.storage->raw_capacity), static_cast<int64_t>(compressed_stride),
                                                                       m.raw, m.extra, m.lengths, m.extra_lengths, m.write_slots);
    }
    // The fused QK path has already updated the raw ring in place.
    if (p.raw) {
        execution::submit<infini::ops::MlaCacheStoreInfinilm>(runtime, infini::ops::MlaCacheStoreInfinilm::DefaultConfig(type),
                                                              p.raw, m.write_slots, int64_t{256}, cache.raw);
    }
    std::optional<Tensor> extra_cache, extra_indices, extra_lengths;
    const auto width = m.extra->size(2);
    if (width) {
        extra_cache = cache.compressed;
        extra_indices = (physical ? selected : m.extra)->view({batch * count, 1, 1, width});
        extra_lengths = m.extra_lengths;
    }
    // Lengths and the schedule are device data and must refresh on every replay.
    if (first) {
        execution::submit<infini::ops::MlaMetadataInfinilm>(runtime, infini::ops::MlaMetadataInfinilm::DefaultConfig(type),
                                                            m.lengths, extra_lengths, static_cast<int64_t>(window_), static_cast<int64_t>(width), m.metadata, m.splits);
    }
    auto out = Tensor::empty(runtime, p.query->shape(), DataType::kBFloat16);
    execution::submit<infini::ops::PagedSparseAttentionInfinilm>(runtime, infini::ops::PagedSparseAttentionInfinilm::DefaultConfig(type),
                                                                 p.query->view({batch * count, 1, heads_, 512}), cache.raw, m.raw->view({batch * count, 1, 1, window_}),
                                                                 m.lengths, sink_, extra_cache, extra_indices, extra_lengths, m.metadata, m.splits,
                                                                 int64_t{256}, static_cast<int64_t>(cache.compressed_page_size),
                                                                 std::pow(512.0, -0.5), out->view({batch * count, 1, heads_, 512}));
    return output_projection(runtime, out, plan.query_positions, table, defer_reduce);
}
} // namespace infinilm::models::deepseek_v4::fp8
#include "deepseek_v4_attention.hpp"

#include "layers/linear/dense.hpp"
#include <base/combine_topk_swa_indices.h>
#include <base/fill.h>
#include <base/flash_mla_sparse_fwd.h>
#include <base/fused_compress_single_kv.h>
#include <base/gather_paged_kv_cache.h>
#include <base/masked_indexer_select_paged_kv.h>
#include <base/rms_norm.h>
#include <base/rms_rope_cache.h>
#include <base/rms_rope_query.h>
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
    Tensor q, kv;
    const auto rotary_dim = dim_ - rotary_.offset;
    const auto query = [&] {
        auto raw_q = wq_b_->forward(runtime, normalized_q)->view({rows * heads_, dim_});
        q = empty(runtime, raw_q->shape());
        const auto &packed_rope = rotary_.rope->packed_cos_sin_cache();
        if (heads_ == 8 && dim_ == 512 && rotary_dim == 64 && packed_rope && positions->dtype() == DataType::kInt64 && raw_q->dtype() == DataType::kBFloat16 && !infini::ops::RmsRopeQuery::active_implementation_indices(runtime.device().type()).empty()) {
            run<infini::ops::RmsRopeQuery>(runtime, raw_q, unit_norm_, positions, packed_rope, epsilon_, q);
            q = q->view({rows, heads_, dim_});
            return;
        }
        run<infini::ops::RmsNorm>(runtime, raw_q, unit_norm_, epsilon_, q);
        q = q->view({rows, heads_, dim_});
        rotary_.rope->forward(runtime, q->narrow({{2, rotary_.offset, rotary_dim}}), positions, true);
    };
    const auto update_kv = [&] {
        const auto kv_input = fused ? fused->narrow({{1, q_rank_, dim_}})
                                    : layers::linear::dense_projection(runtime, hidden, wkv_, std::nullopt);
        // Paged decode reads the cache directly. Prefill also needs the
        // standalone KV rows for contiguous attention.
        const auto &packed_rope = rotary_.rope->packed_cos_sin_cache();
        if (requests.empty() && dim_ == 512 && rotary_dim == 64 && packed_rope && positions->dtype() == DataType::kInt64 && kv_input->dtype() == DataType::kBFloat16 && !infini::ops::RmsRopeCache::active_implementation_indices(runtime.device().type()).empty()) {
            run<infini::ops::RmsRopeCache>(runtime, kv_input, kv_norm_->weight(), positions,
                                           packed_rope, slots, epsilon_, cache);
            return;
        }
        kv = kv_norm_->forward(runtime, kv_input);
        rotary_.rope->forward(runtime, kv->view({rows, 1, dim_})->narrow({{2, rotary_.offset, rotary_dim}}),
                              positions, true);
        run<infini::ops::ScatterPagedKvCache>(runtime, kv, slots, cache);
    };
    const auto project = [&] {
        query();
        update_kv();
    };
    const bool overlap = compressed_kv_ && runtime.isGraphRecording()
                      && std::getenv("INFINILM_V4_PARALLEL_ATTENTION");
    if (!overlap) {
        project();
    }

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
        auto indices = compressed.shared_indices;
        auto lengths = compressed.shared_lengths;
        const auto compress_main = [&] {
            compress(main_offset, main_width, compression_ape_, compression_gamma_,
                     compressed_kv_, compression_state_);
        };
        const auto select_sparse = [&] {
            std::optional<Tensor> topk;
            if (csa) {
                const auto index_offset = main_offset + 2 * main_width;
                compress(index_offset, 256, index_ape_, index_gamma_, index_kv_, index_state_);
            }
            if (csa && !compressed.use_all_compressed_rows) {
                const auto index_offset = main_offset + 2 * main_width;
                const bool sharded = compressed.index_rows != 0;
                const auto count = sharded ? compressed.index_rows : rows;
                const auto first = compressed.index_first;
                const auto local_q = sharded ? normalized_q->narrow({{0, first, count}}) : normalized_q;
                const auto local_pos = sharded ? positions->narrow({{0, first, count}}) : positions;
                const auto local_blocks = sharded && !offsets ? blocks->narrow({{0, first, count}}) : blocks;
                const auto local_offsets = sharded && offsets ? std::optional<Tensor>{compressed.local_index_offsets} : offsets;
                auto index_q = layers::linear::dense_projection(runtime, local_q, index_query_, std::nullopt)
                                   ->view({count, 64, 128});
                run<infini::ops::RotaryEmbedding>(
                    runtime, local_pos, index_q, none, compression_rope_.packed,
                    int64_t{128}, false, int64_t{64}, false);
                // The orthogonal Hadamard factors in the BF16 indexer cancel in QK.
                const auto weights = fused->narrow({{0, first, count}, {1, index_offset + 512, 64}})
                                         ->contiguous(runtime);
                auto selected = empty(runtime, {count, topk_width}, DataType::kInt32);
                auto index_lengths = empty(runtime, {count}, DataType::kInt32);
                run<infini::ops::MaskedIndexerSelectPagedKv>(
                    runtime, index_q, index_kv_, weights, local_blocks, local_offsets, local_pos,
                    static_cast<int64_t>(topk_width), 1.0 / std::sqrt(128.0), selected,
                    index_lengths, ratio, compressed.index_pages, compressed.index_contexts);
                if (sharded) {
                    topk = empty(runtime, {rows, topk_width}, DataType::kInt32);
                    engine::distributed::allgather_(runtime, *topk, selected, comm_);
                } else {
                    topk = selected;
                }
            }
            if (!indices) {
                indices = empty(runtime, {rows, 1, sparse_width}, DataType::kInt32);
                lengths = empty(runtime, {rows}, DataType::kInt32);
                auto unused_slots = empty(runtime, {rows}, DataType::kInt32);
                run<infini::ops::CombineTopkSwaIndices>(
                    runtime, positions, topk, offsets, blocks, pages, page_size,
                    static_cast<int64_t>(window_), ratio, indices, lengths, unused_slots);
            }
        };
        const auto prepare_sparse = [&] {
            compress_main();
            select_sparse();
        };
        if (overlap && std::getenv("INFINILM_V4_BALANCE_ATTENTION")) {
            const bool indexed = csa && !compressed.use_all_compressed_rows;
            if (indexed) {
                runtime.recordGraphParallelBranches([&] {
                    project();
                    compress_main();
                },
                                                    select_sparse);
            } else {
                runtime.recordGraphParallelBranches(query, [&] {
                    update_kv();
                    prepare_sparse();
                });
            }
        } else if (overlap) {
            runtime.recordGraphParallelBranches(project, prepare_sparse);
        } else {
            prepare_sparse();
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
                runtime, q, sparse_kv_, indices,
                std::optional<Tensor>{sink_}, std::optional<Tensor>{lengths},
                softmax_scale, static_cast<int64_t>(dim_), output, max_logits, lse);
        }
        run<infini::ops::RotaryEmbedding>(
            runtime, positions, output, none, compression_rope_.packed,
            static_cast<int64_t>(dim_), false, static_cast<int64_t>(rotary_.offset), true);
    } else if (!requests.empty() && compressed.window_rope) {
        auto max_logits = empty(runtime, {rows, heads_}, kScale);
        auto lse = empty(runtime, {rows, heads_}, kScale);
        auto raw_cache = cache->view({cache->size(0) * cache->size(1), 1, dim_});
        run<infini::ops::FlashMlaSparseFwd>(
            runtime, q, raw_cache, compressed.shared_indices,
            std::optional<Tensor>{sink_}, std::optional<Tensor>{compressed.shared_lengths},
            softmax_scale, static_cast<int64_t>(dim_), output, max_logits, lse);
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
