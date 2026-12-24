#include "videonsa_attention.hpp"
#include "../../global_state/global_state.hpp"
#include "../../utils.hpp"
#include "infinicore/context/context.hpp"
#include "infinicore/ops/add.hpp"
#include "infinicore/ops/cat.hpp"
#include "infinicore/ops/causal_softmax.hpp"
#include "infinicore/ops/matmul.hpp"
#include "infinicore/ops/mha_varlen.hpp"
#include "infinicore/ops/mrope.hpp"
#include "infinicore/ops/mul.hpp"
#include "infinicore/ops/nsa_compress_paged_cache.hpp"
#include "infinicore/ops/nsa_paged_attention.hpp"
#include "infinicore/ops/paged_caching.hpp"
#include "infinicore/ops/sigmoid.hpp"
#include "infinicore/ops/silu.hpp"
#include "infinicore/ops/softmax.hpp"
#include "infinicore/ops/sum.hpp"
#include "infinicore/ops/take.hpp"
#include <infinirt.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <infinirt.h>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infinilm::models::videonsa {

namespace {

constexpr size_t kNsaBlockSize = 64;
constexpr int kNsaSelectBlocks = 4;
constexpr size_t kPrefillQTile = 512;

infinicore::Tensor tiled_gqa_causal_prefill(const infinicore::Tensor &q,
                                            const infinicore::Tensor &k,
                                            const infinicore::Tensor &v,
                                            size_t num_heads,
                                            size_t num_kv_heads,
                                            size_t head_dim,
                                            float scale) {
    const size_t seq_len = q->size(0);
    const size_t group_size = num_heads / num_kv_heads;
    // [num_kv_heads, seq_len, head_dim]
    auto k_heads = k->permute({1, 0, 2})->contiguous();
    auto v_heads = v->permute({1, 0, 2})->contiguous();
    auto out = infinicore::Tensor::empty({seq_len, num_heads * head_dim}, q->dtype(), q->device());

    for (size_t q_start = 0; q_start < seq_len; q_start += kPrefillQTile) {
        const size_t q_len = std::min(kPrefillQTile, seq_len - q_start);
        const size_t kv_len = q_start + q_len;
        // Group Q heads per KV head so we avoid repeating K and V in memory.
        auto q_tile = q->narrow({{0, q_start, q_len}})
                          ->contiguous()
                          ->view({q_len, num_kv_heads, group_size, head_dim})
                          ->permute({1, 2, 0, 3})
                          ->contiguous()
                          ->view({num_kv_heads, group_size * q_len, head_dim});
        auto k_slice = k_heads->narrow({{1, 0, kv_len}});
        auto v_slice = v_heads->narrow({{1, 0, kv_len}});
        auto scores = infinicore::op::matmul(q_tile, k_slice->permute({0, 2, 1}), scale);
        auto scores_3d = scores->view({num_heads, q_len, kv_len});
        infinicore::op::causal_softmax_(scores_3d, scores_3d);
        auto out_tile = infinicore::op::matmul(scores, v_slice)
                            ->view({num_kv_heads, group_size, q_len, head_dim})
                            ->permute({2, 0, 1, 3})
                            ->contiguous()
                            ->view({q_len, num_heads * head_dim});
        out->narrow({{0, q_start, q_len}})->copy_from(out_tile);
    }
    return out;
}

struct NsaGenTimer {
    bool enabled = std::getenv("INFINI_MODEL_TIMER") != nullptr;
    bool dev_ok = false;
    infiniDevice_t dev_kind{};
    int dev_id = 0;
    void capture_device() {
        if (!dev_ok) {
            dev_ok = infinirtGetDevice(&dev_kind, &dev_id) == INFINI_STATUS_SUCCESS;
        }
    }
    struct Entry {
        infinirtEvent_t c0 = nullptr, c1 = nullptr, a0 = nullptr, a1 = nullptr;
    };
    std::mutex mu;
    std::vector<Entry> entries;
    void record_entry(const Entry &e) {
        std::lock_guard<std::mutex> lk(mu);
        entries.push_back(e);
    }
    ~NsaGenTimer() {
        if (!enabled || entries.empty()) {
            return;
        }
        if (dev_ok) {
            infinirtSetDevice(dev_kind, dev_id);
        }
        double comp_ms = 0.0, attn_ms = 0.0;
        for (const auto &e : entries) {
            float cm = 0.0f, am = 0.0f;
            infinirtEventSynchronize(e.a1);
            infinirtEventElapsedTime(&cm, e.c0, e.c1);
            infinirtEventElapsedTime(&am, e.a0, e.a1);
            infinirtEventDestroy(e.c0);
            infinirtEventDestroy(e.c1);
            infinirtEventDestroy(e.a0);
            infinirtEventDestroy(e.a1);
            comp_ms += cm;
            attn_ms += am;
        }
        const double n = static_cast<double>(entries.size());
        std::fprintf(stderr,
                     "METRIC_NSA_GEN calls %zu compress_total_ms %.3f compress_avg_ms %.3f attn_total_ms %.3f attn_avg_ms %.3f\n",
                     entries.size(),
                     comp_ms,
                     comp_ms / n,
                     attn_ms,
                     attn_ms / n);
        std::fflush(stderr);
    }
};

NsaGenTimer &nsa_gen_timer() {
    static NsaGenTimer timer;
    return timer;
}

infinicore::Tensor scalar_tensor(float value, const infinicore::Device &device) {
    auto cpu = infinicore::Tensor::from_blob(&value, {1}, infinicore::DataType::F32, infinicore::Device::cpu());
    return cpu->to(device);
}

// Temporarily creating cache here. Scheduled to be replaced by a revamped mrope module.
std::pair<infinicore::Tensor, infinicore::Tensor> build_mrope_cache(size_t max_seq_len,
                                                                    size_t rotary_dim,
                                                                    double theta,
                                                                    const infinicore::DataType &dtype,
                                                                    const infinicore::Device &device) {
    if (rotary_dim == 0 || rotary_dim % 2 != 0) {
        throw std::invalid_argument("VideoNSAAttention: invalid mrope rotary_dim");
    }
    const size_t cache_dim = rotary_dim / 2;
    const size_t numel = max_seq_len * cache_dim;
    std::vector<float> sin_data(numel);
    std::vector<float> cos_data(numel);
    for (size_t pos = 0; pos < max_seq_len; ++pos) {
        for (size_t dim_idx = 0; dim_idx < cache_dim; ++dim_idx) {
            const float inv_freq = 1.0f / std::pow(static_cast<float>(theta), 2.0f * static_cast<float>(dim_idx) / static_cast<float>(rotary_dim));
            const float angle = static_cast<float>(pos) * inv_freq;
            const size_t offset = pos * cache_dim + dim_idx;
            sin_data[offset] = std::sin(angle);
            cos_data[offset] = std::cos(angle);
        }
    }

    const auto cpu = infinicore::Device::cpu();
    auto sin_cache = infinicore::Tensor::empty({max_seq_len, cache_dim}, dtype, device);
    auto cos_cache = infinicore::Tensor::empty({max_seq_len, cache_dim}, dtype, device);
    if (dtype == infinicore::DataType::F32) {
        auto sin_cpu = infinicore::Tensor::from_blob(sin_data.data(), {max_seq_len, cache_dim}, infinicore::DataType::F32, cpu);
        auto cos_cpu = infinicore::Tensor::from_blob(cos_data.data(), {max_seq_len, cache_dim}, infinicore::DataType::F32, cpu);
        sin_cache->copy_from(sin_cpu);
        cos_cache->copy_from(cos_cpu);
        return {sin_cache, cos_cache};
    }
    if (dtype == infinicore::DataType::BF16) {
        std::vector<uint16_t> sin_bf16(numel);
        std::vector<uint16_t> cos_bf16(numel);
        for (size_t i = 0; i < numel; ++i) {
            sin_bf16[i] = f32_to_bf16(sin_data[i]);
            cos_bf16[i] = f32_to_bf16(cos_data[i]);
        }
        auto sin_cpu = infinicore::Tensor::from_blob(sin_bf16.data(), {max_seq_len, cache_dim}, infinicore::DataType::BF16, cpu);
        auto cos_cpu = infinicore::Tensor::from_blob(cos_bf16.data(), {max_seq_len, cache_dim}, infinicore::DataType::BF16, cpu);
        sin_cache->copy_from(sin_cpu);
        cos_cache->copy_from(cos_cpu);
        return {sin_cache, cos_cache};
    }
    if (dtype == infinicore::DataType::F16) {
        std::vector<uint16_t> sin_f16(numel);
        std::vector<uint16_t> cos_f16(numel);
        for (size_t i = 0; i < numel; ++i) {
            sin_f16[i] = f32_to_f16(sin_data[i]);
            cos_f16[i] = f32_to_f16(cos_data[i]);
        }
        auto sin_cpu = infinicore::Tensor::from_blob(sin_f16.data(), {max_seq_len, cache_dim}, infinicore::DataType::F16, cpu);
        auto cos_cpu = infinicore::Tensor::from_blob(cos_f16.data(), {max_seq_len, cache_dim}, infinicore::DataType::F16, cpu);
        sin_cache->copy_from(sin_cpu);
        cos_cache->copy_from(cos_cpu);
        return {sin_cache, cos_cache};
    }
    throw std::runtime_error("VideoNSAAttention: mrope cache dtype is unsupported");
}

std::pair<infinicore::Tensor, infinicore::Tensor> apply_mrope(const infinicore::Tensor &q,
                                                              const infinicore::Tensor &k,
                                                              const infinicore::Tensor &positions,
                                                              const infinicore::Tensor &cos_cache,
                                                              const infinicore::Tensor &sin_cache,
                                                              size_t head_dim,
                                                              size_t rotary_dim,
                                                              const std::array<int, 3> &section,
                                                              bool interleaved) {
    const size_t num_tokens = q->size(0);
    auto q_flat = q->contiguous()->view({num_tokens, q->size(1) * head_dim});
    auto k_flat = k->contiguous()->view({num_tokens, k->size(1) * head_dim});
    auto qk_rope = infinicore::op::mrope(q_flat,
                                         k_flat,
                                         cos_cache,
                                         sin_cache,
                                         positions,
                                         static_cast<int>(head_dim),
                                         static_cast<int>(rotary_dim),
                                         section[0],
                                         section[1],
                                         section[2],
                                         interleaved);
    return {qk_rope.first->view(q->shape()), qk_rope.second->view(k->shape())};
}

infinicore::Tensor mean_pool_blocks(const infinicore::Tensor &x, size_t block_size) {
    const size_t seq_len = x->size(0);
    std::vector<infinicore::Tensor> blocks;
    blocks.reserve((seq_len + block_size - 1) / block_size);
    for (size_t start = 0; start < seq_len; start += block_size) {
        const size_t len = std::min(block_size, seq_len - start);
        auto block = x->narrow({{0, start, len}});
        auto pooled = infinicore::op::sum(block, {0}, false);
        blocks.push_back(pooled->unsqueeze(0));
    }
    return blocks.size() == 1 ? blocks.front() : infinicore::op::cat(blocks, 0);
}

infinicore::Tensor repeat_group_tensor(const infinicore::Tensor &x, size_t repeats) {
    std::vector<infinicore::Tensor> copies;
    copies.reserve(repeats);
    for (size_t i = 0; i < repeats; ++i) {
        copies.push_back(x);
    }
    return copies.size() == 1 ? copies.front() : infinicore::op::cat(copies, 0);
}

infinicore::Tensor grouped_dense_attention(const infinicore::Tensor &q,
                                           const infinicore::Tensor &k,
                                           const infinicore::Tensor &v,
                                           size_t num_heads,
                                           size_t num_kv_heads,
                                           size_t head_dim,
                                           float scale) {
    const size_t seq_len = q->size(0);
    const size_t kv_len = k->size(0);
    const size_t heads_per_group = num_heads / num_kv_heads;
    std::vector<infinicore::Tensor> group_outputs;
    group_outputs.reserve(num_kv_heads);
    for (size_t g = 0; g < num_kv_heads; ++g) {
        auto q_group = q->narrow({{1, g * heads_per_group, heads_per_group}})
                           ->permute({1, 0, 2})
                           ->contiguous();                               // [heads_per_group, seq, dim]
        auto k_group = k->narrow({{1, g, 1}})->squeeze(1)->unsqueeze(0); // [1, kv, dim]
        auto v_group = v->narrow({{1, g, 1}})->squeeze(1)->unsqueeze(0); // [1, kv, dim]
        auto k_repeated = repeat_group_tensor(k_group, heads_per_group);
        auto v_repeated = repeat_group_tensor(v_group, heads_per_group);
        auto scores = infinicore::op::matmul(q_group, k_repeated->permute({0, 2, 1}), scale);
        infinicore::op::softmax_(scores, scores, -1);
        auto out = infinicore::op::matmul(scores, v_repeated)
                       ->view({heads_per_group, seq_len, head_dim})
                       ->permute({1, 0, 2})
                       ->contiguous();
        group_outputs.push_back(out);
    }
    return group_outputs.size() == 1 ? group_outputs.front() : infinicore::op::cat(group_outputs, 1);
}

infinicore::Tensor expand_head_gate(const infinicore::Tensor &gate, size_t head_dim) {
    const size_t seq_len = gate->size(1);
    const size_t num_heads = gate->size(2);
    auto flat_gate = gate->contiguous()->view({seq_len * num_heads});
    std::vector<int64_t> expand_indices(seq_len * num_heads * head_dim);
    for (size_t row = 0; row < seq_len * num_heads; ++row) {
        for (size_t d = 0; d < head_dim; ++d) {
            expand_indices[row * head_dim + d] = static_cast<int64_t>(row);
        }
    }
    auto indices = infinicore::Tensor::empty({seq_len, num_heads, head_dim}, infinicore::DataType::I64, gate->device());
    infinicore::context::memcpyH2D(indices->data(), expand_indices.data(), expand_indices.size() * sizeof(int64_t), false);
    return infinicore::op::take(flat_gate, indices);
}

std::array<int, 3> read_mrope_section(const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    const auto &config_json = model_config->get_config_json();
    if (!config_json.contains("rope_scaling") || !config_json["rope_scaling"].contains("mrope_section")) {
        throw std::runtime_error("VideoNSAAttention: rope_scaling.mrope_section is required");
    }
    auto section = config_json["rope_scaling"]["mrope_section"].get<std::vector<int>>();
    if (section.size() != 3) {
        throw std::runtime_error("VideoNSAAttention: mrope_section must contain three entries");
    }
    return {section[0], section[1], section[2]};
}

infinicore::Tensor local_head_gates(const infinicore::Tensor &gates,
                                    size_t head_dim_index,
                                    size_t total_num_heads,
                                    size_t local_num_heads) {
    if (total_num_heads == local_num_heads) {
        return gates;
    }
    const size_t tp_rank = static_cast<size_t>(infinilm::global_state::get_tensor_model_parallel_rank());
    return gates->narrow({{head_dim_index, tp_rank * local_num_heads, local_num_heads}});
}

} // namespace

VideoNSAAttention::VideoNSAAttention(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                     size_t layer_idx,
                                     const infinicore::Device &device)
    : infinilm::layers::attention::Attention(model_config, layer_idx, device) {
    const auto &dtype{model_config->get_dtype()};
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
    total_num_attention_heads_ = total_num_heads;
    max_position_embeddings_ = model_config->get<size_t>("max_position_embeddings");

    mrope_section_ = read_mrope_section(model_config);
    mrope_rotary_dim_ = 2 * static_cast<size_t>(mrope_section_[0] + mrope_section_[1] + mrope_section_[2]);
    if (mrope_rotary_dim_ > head_dim_) {
        throw std::runtime_error("VideoNSAAttention: mrope rotary dim exceeds head dim");
    }
    auto mrope_cache = build_mrope_cache(max_position_embeddings_,
                                         mrope_rotary_dim_,
                                         model_config->get<double>("rope_theta"),
                                         dtype,
                                         device);
    mrope_sin_cache_ = mrope_cache.first;
    mrope_cos_cache_ = mrope_cache.second;
    INFINICORE_NN_MODULE_INIT(g_proj_1, hidden_size, hidden_size, true, dtype, device);
    INFINICORE_NN_MODULE_INIT(g_proj_2, hidden_size, 3 * total_num_heads, true, dtype, device);
}

infinicore::Tensor VideoNSAAttention::forward(const infinicore::Tensor &positions,
                                              const infinicore::Tensor &hidden_states) const {
    const auto &forward_context = infinilm::global_state::get_forward_context();
    const auto &mm_metadata = forward_context.mm_metadata;
    const bool has_visual_ranges = mm_metadata.visual_token_ranges.has_value() && !mm_metadata.visual_token_ranges->empty();
    const auto &attn_metadata = forward_context.attn_metadata;
    const bool is_paged = ::infinilm::backends::AttentionBackend::PAGED_ATTN == attention_backend_
                       || ::infinilm::backends::AttentionBackend::FLASH_ATTN == attention_backend_;
    const bool is_flash_attn = ::infinilm::backends::AttentionBackend::FLASH_ATTN == attention_backend_;
    const bool has_paged_metadata = attn_metadata.total_sequence_lengths.has_value()
                                 && attn_metadata.slot_mapping.has_value()
                                 && attn_metadata.block_tables.has_value();
    const bool is_decode = has_paged_metadata
                        && hidden_states->size(0) == 1
                        && hidden_states->size(1) == attn_metadata.total_sequence_lengths.value()->shape()[0];
    const bool can_use_paged_decode_nsa = is_paged && has_paged_metadata && is_decode;
    const bool can_use_paged_prefill_mrope = is_paged
                                          && has_paged_metadata
                                          && hidden_states->size(0) == 1
                                          && !is_decode;
    const bool can_use_static_scattered_nsa = ::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_;
    if (!can_use_static_scattered_nsa && !can_use_paged_prefill_mrope && !can_use_paged_decode_nsa) {
        return infinilm::layers::attention::Attention::forward(positions, hidden_states);
    }

    auto hidden_states_mutable = hidden_states;
    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    auto [q, k, v] = qkv_proj_->forward_split(hidden_states_mutable);

    auto pos_shape = positions->shape();
    infinicore::Tensor pos_ids_for_rope = positions;
    if (pos_shape.size() != 1 && pos_shape.size() != 2 && pos_shape.size() != 3) {
        throw std::runtime_error("VideoNSAAttention: Unexpected position_ids shape");
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim_));

    if (can_use_static_scattered_nsa) {
        auto q_static = q->view({batch_size, seq_len, num_attention_heads_, head_dim_});
        auto k_static = k->view({batch_size, seq_len, num_key_value_heads_, head_dim_});
        auto v_static = v->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

        auto q_flat = q_static->contiguous()->view({batch_size * seq_len, num_attention_heads_, head_dim_});
        auto k_flat = k_static->contiguous()->view({batch_size * seq_len, num_key_value_heads_, head_dim_});
        auto qk_rope = apply_mrope(q_flat,
                                   k_flat,
                                   pos_ids_for_rope,
                                   mrope_cos_cache_.value(),
                                   mrope_sin_cache_.value(),
                                   head_dim_,
                                   mrope_rotary_dim_,
                                   mrope_section_,
                                   mrope_interleaved_);
        auto q_rope = qk_rope.first->view({batch_size, seq_len, num_attention_heads_, head_dim_});
        k_static = qk_rope.second->view({batch_size, seq_len, num_key_value_heads_, head_dim_});

        auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        const size_t cache_pos = reinterpret_cast<int32_t *>(attn_metadata.past_sequence_lengths.value()->to(infinicore::Device::cpu())->data())[0];
        const size_t total_seq_len = cache_pos + seq_len;
        k_cache_layer->narrow({{2, cache_pos, seq_len}})->copy_from(k_static->permute({0, 2, 1, 3}));
        v_cache_layer->narrow({{2, cache_pos, seq_len}})->copy_from(v_static->permute({0, 2, 1, 3}));
        auto k_total = k_cache_layer->narrow({{2, 0, total_seq_len}});
        auto v_total = v_cache_layer->narrow({{2, 0, total_seq_len}});

        auto gate_hidden = g_proj_1_->forward(hidden_states_mutable);
        gate_hidden = infinicore::op::silu(gate_hidden);
        auto gates = g_proj_2_->forward(gate_hidden);
        gates = gates->view({batch_size, seq_len, 3, total_num_attention_heads_});
        gates = local_head_gates(gates, 3, total_num_attention_heads_, num_attention_heads_);
        gates = infinicore::op::sigmoid(gates);

        std::vector<infinicore::Tensor> batch_outputs;
        batch_outputs.reserve(batch_size);
        for (size_t b = 0; b < batch_size; ++b) {
            auto q_b = q_rope->narrow({{0, b, 1}})->squeeze(0);
            auto k_b = k_total->narrow({{0, b, 1}})->squeeze(0)->permute({1, 0, 2});
            auto v_b = v_total->narrow({{0, b, 1}})->squeeze(0)->permute({1, 0, 2});

            auto k_cmp = mean_pool_blocks(k_b, kNsaBlockSize);
            auto v_cmp = mean_pool_blocks(v_b, kNsaBlockSize);
            auto comp_heads = grouped_dense_attention(q_b, k_cmp, v_cmp, num_attention_heads_, num_key_value_heads_, head_dim_, scale);

            const size_t win_len = std::min<size_t>(256, total_seq_len);
            auto k_win = k_b->narrow({{0, total_seq_len - win_len, win_len}});
            auto v_win = v_b->narrow({{0, total_seq_len - win_len, win_len}});
            auto win_heads = grouped_dense_attention(q_b, k_win, v_win, num_attention_heads_, num_key_value_heads_, head_dim_, scale);

            auto gates_b = gates->narrow({{0, b, 1}});
            auto g_cmp = expand_head_gate(gates_b->narrow({{2, 0, 1}})->squeeze(2), head_dim_);
            auto g_sel = expand_head_gate(gates_b->narrow({{2, 1, 1}})->squeeze(2), head_dim_);
            auto g_win = expand_head_gate(gates_b->narrow({{2, 2, 1}})->squeeze(2), head_dim_);

            // Experimental scattered path: selected-block attention reuses the compressed output
            // to keep this branch expressible with existing dense ops only.
            auto comp_part = infinicore::op::mul(comp_heads, g_cmp);
            auto sel_part = infinicore::op::mul(comp_heads, g_sel);
            auto win_part = infinicore::op::mul(win_heads, g_win);
            auto mixed = infinicore::op::add(infinicore::op::add(comp_part, sel_part), win_part);
            batch_outputs.push_back(mixed->view({1, seq_len, num_attention_heads_ * head_dim_}));
        }
        auto attn_output = batch_outputs.size() == 1 ? batch_outputs.front() : infinicore::op::cat(batch_outputs, 0);
        return o_proj_->forward(attn_output);
    }

    auto q_reshaped = q->view({seq_len, num_attention_heads_, head_dim_});
    auto k_reshaped = k->view({seq_len, num_key_value_heads_, head_dim_});
    auto v_reshaped = v->view({seq_len, num_key_value_heads_, head_dim_});
    auto qk_rope = apply_mrope(q_reshaped,
                               k_reshaped,
                               pos_ids_for_rope,
                               mrope_cos_cache_.value(),
                               mrope_sin_cache_.value(),
                               head_dim_,
                               mrope_rotary_dim_,
                               mrope_section_,
                               mrope_interleaved_);
    q_reshaped = qk_rope.first;
    k_reshaped = qk_rope.second;

    if (can_use_paged_prefill_mrope) {
        nsa_cmp_cache_ready_ = false;
        bool can_use_tiled_prefill = attn_metadata.input_offsets.has_value();
        std::vector<size_t> seq_starts;
        std::vector<size_t> seq_lens;
        if (can_use_tiled_prefill) {
            auto offsets_cpu = attn_metadata.input_offsets.value()->to(infinicore::Device::cpu());
            auto totals_cpu = attn_metadata.total_sequence_lengths.value()->to(infinicore::Device::cpu());
            const size_t num_seqs = totals_cpu->shape()[0];
            const int32_t *offsets_ptr = reinterpret_cast<const int32_t *>(offsets_cpu->data());
            const int32_t *totals_ptr = reinterpret_cast<const int32_t *>(totals_cpu->data());
            seq_starts.reserve(num_seqs);
            seq_lens.reserve(num_seqs);
            for (size_t i = 0; i < num_seqs; ++i) {
                const size_t s0 = static_cast<size_t>(offsets_ptr[i]);
                const size_t s1 = static_cast<size_t>(offsets_ptr[i + 1]);
                const size_t cur_len = s1 - s0;
                if (static_cast<size_t>(totals_ptr[i]) != cur_len) {
                    can_use_tiled_prefill = false;
                    break;
                }
                seq_starts.push_back(s0);
                seq_lens.push_back(cur_len);
            }
        }
        if (!can_use_tiled_prefill) {
            auto attn_output = attn_->forward(q_reshaped, k_reshaped, v_reshaped);
            return o_proj_->forward(attn_output);
        }
        auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
        auto k_cache_for_nsa = is_flash_attn ? k_cache_layer->permute({0, 2, 1, 3}) : k_cache_layer;
        auto v_cache_for_nsa = is_flash_attn ? v_cache_layer->permute({0, 2, 1, 3}) : v_cache_layer;
        infinicore::op::paged_caching_(k_cache_for_nsa, v_cache_for_nsa, k_reshaped, v_reshaped, attn_metadata.slot_mapping.value());

        infinicore::Tensor prefill_out;
        if (seq_lens.size() == 1) {
            prefill_out = tiled_gqa_causal_prefill(
                q_reshaped, k_reshaped, v_reshaped,
                num_attention_heads_, num_key_value_heads_, head_dim_, scale);
        } else {
            std::vector<infinicore::Tensor> parts;
            parts.reserve(seq_lens.size());
            for (size_t i = 0; i < seq_lens.size(); ++i) {
                auto qi = q_reshaped->narrow({{0, seq_starts[i], seq_lens[i]}});
                auto ki = k_reshaped->narrow({{0, seq_starts[i], seq_lens[i]}});
                auto vi = v_reshaped->narrow({{0, seq_starts[i], seq_lens[i]}});
                parts.push_back(tiled_gqa_causal_prefill(
                    qi, ki, vi,
                    num_attention_heads_, num_key_value_heads_, head_dim_, scale));
            }
            prefill_out = infinicore::op::cat(parts, 0);
        }
        auto prefill_attn_out = prefill_out->view({1, seq_len, num_attention_heads_ * head_dim_});
        return o_proj_->forward(prefill_attn_out);
    }

    auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    auto k_cache_for_nsa = is_flash_attn ? k_cache_layer->permute({0, 2, 1, 3}) : k_cache_layer;
    auto v_cache_for_nsa = is_flash_attn ? v_cache_layer->permute({0, 2, 1, 3}) : v_cache_layer;

    infinicore::op::paged_caching_(k_cache_for_nsa, v_cache_for_nsa, k_reshaped, v_reshaped, attn_metadata.slot_mapping.value());

    if (can_use_paged_decode_nsa) {
        auto gate_hidden = g_proj_1_->forward(hidden_states_mutable);
        gate_hidden = infinicore::op::silu(gate_hidden);
        auto gates = g_proj_2_->forward(gate_hidden);
        gates = gates->view({seq_len, 3, total_num_attention_heads_});
        gates = local_head_gates(gates, 2, total_num_attention_heads_, num_attention_heads_);
        gates = infinicore::op::sigmoid(gates);

        const size_t page_block_size = k_cache_for_nsa->size(2);
        const size_t subblocks_per_page = page_block_size / kNsaBlockSize;
        const size_t cmp_blocks = k_cache_for_nsa->size(0) * subblocks_per_page;
        const bool need_cmp_alloc = !nsa_k_cmp_cache_.has_value()
                                 || nsa_k_cmp_cache_.value()->size(0) != cmp_blocks
                                 || nsa_k_cmp_cache_.value()->size(1) != num_key_value_heads_
                                 || nsa_k_cmp_cache_.value()->size(2) != head_dim_;
        if (need_cmp_alloc) {
            nsa_k_cmp_cache_ = infinicore::Tensor::empty({cmp_blocks, num_key_value_heads_, head_dim_}, k_cache_for_nsa->dtype(), k_cache_layer->device());
            nsa_v_cmp_cache_ = infinicore::Tensor::empty({cmp_blocks, num_key_value_heads_, head_dim_}, v_cache_for_nsa->dtype(), v_cache_layer->device());
            nsa_cmp_cache_ready_ = false;
        }
        const bool update_last_only = nsa_cmp_cache_ready_;
        auto &nt = nsa_gen_timer();
        NsaGenTimer::Entry nentry{};
        infinirtStream_t nstream = nt.enabled ? infinicore::context::getStream() : nullptr;
        if (nt.enabled) {
            nt.capture_device();
            infinirtEventCreate(&nentry.c0);
            infinirtEventCreate(&nentry.c1);
            infinirtEventCreate(&nentry.a0);
            infinirtEventCreate(&nentry.a1);
            infinirtEventRecord(nentry.c0, nstream);
        }
        {
            infinirt_prof::ScopedEvent _prof_nsa_cmp(
                INFINI_PROF_NSA_ATTN, INFINI_PROF_LAYER_OP_DISPATCH,
                INFINI_PROF_TS_STEADY_CLOCK, -1,
                static_cast<int32_t>(seq_len), static_cast<int32_t>(cmp_blocks),
                static_cast<int32_t>(num_attention_heads_), update_last_only ? 1u : 0u,
                "nsa_compress_paged_cache");
            infinirtStream_t pstream = infinirt_prof::is_active() ? infinicore::context::getStream() : nullptr;
            const int gslot = infinirt_prof::is_active()
                ? infinirtSpecProfAsyncBegin(0, pstream, INFINI_PROF_NSA_ATTN, INFINI_PROF_LAYER_DEVICE_TRACE,
                                             static_cast<int32_t>(seq_len), static_cast<int32_t>(cmp_blocks),
                                             static_cast<int32_t>(num_attention_heads_), "nsa_compress")
                : -1;
            infinicore::op::nsa_compress_paged_cache_(
                nsa_k_cmp_cache_.value(),
                nsa_v_cmp_cache_.value(),
                k_cache_for_nsa,
                v_cache_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                static_cast<int>(kNsaBlockSize),
                update_last_only);
            if (gslot >= 0) {
                infinirtSpecProfAsyncEnd(gslot, pstream);
            }
        }
        if (infinirt_prof::is_active()) {
            infinirtSpecProfRecord(INFINI_PROF_STATE_CACHE, INFINI_PROF_LAYER_RUNTIME,
                                   INFINI_PROF_TS_STEADY_CLOCK, -1, infinirtSpecProfNowNs(), 0u,
                                   static_cast<int32_t>(seq_len), static_cast<int32_t>(cmp_blocks),
                                   update_last_only ? 1 : 0, 1u, "nsa_cmp_cache_update");
        }
        if (nt.enabled) {
            infinirtEventRecord(nentry.c1, nstream);
        }
        nsa_cmp_cache_ready_ = true;

        auto nsa_heads = infinicore::Tensor::empty({seq_len, num_attention_heads_, head_dim_}, q_reshaped->dtype(), q_reshaped->device());
        if (nt.enabled) {
            infinirtEventRecord(nentry.a0, nstream);
        }
        {
            infinirt_prof::ScopedEvent _prof_nsa_attn(
                INFINI_PROF_NSA_ATTN, INFINI_PROF_LAYER_OP_DISPATCH,
                INFINI_PROF_TS_STEADY_CLOCK, -1,
                static_cast<int32_t>(seq_len), static_cast<int32_t>(cmp_blocks),
                static_cast<int32_t>(num_attention_heads_), static_cast<uint32_t>(kNsaSelectBlocks),
                "nsa_paged_attention");
            infinirtStream_t pstream = infinirt_prof::is_active() ? infinicore::context::getStream() : nullptr;
            const int gslot = infinirt_prof::is_active()
                ? infinirtSpecProfAsyncBegin(0, pstream, INFINI_PROF_NSA_ATTN, INFINI_PROF_LAYER_DEVICE_TRACE,
                                             static_cast<int32_t>(seq_len), static_cast<int32_t>(cmp_blocks),
                                             static_cast<int32_t>(num_attention_heads_), "nsa_paged_attn")
                : -1;
            infinicore::op::nsa_paged_attention_(
                nsa_heads,
                q_reshaped,
                nsa_k_cmp_cache_.value(),
                nsa_v_cmp_cache_.value(),
                k_cache_for_nsa,
                v_cache_for_nsa,
                attn_metadata.block_tables.value(),
                attn_metadata.total_sequence_lengths.value(),
                gates,
                scale,
                static_cast<int>(kNsaBlockSize),
                256,
                kNsaSelectBlocks);
            if (gslot >= 0) {
                infinirtSpecProfAsyncEnd(gslot, pstream);
            }
        }
        if (nt.enabled) {
            infinirtEventRecord(nentry.a1, nstream);
            nt.record_entry(nentry);
        }
        auto attn_output = nsa_heads->view({1, seq_len, num_attention_heads_ * head_dim_});
        return o_proj_->forward(attn_output);
    }

    auto k_cmp = mean_pool_blocks(k_reshaped, kNsaBlockSize);
    auto v_cmp = mean_pool_blocks(v_reshaped, kNsaBlockSize);
    auto nsa_heads = grouped_dense_attention(q_reshaped, k_cmp, v_cmp, num_attention_heads_, num_key_value_heads_, head_dim_, scale);

    auto gate_hidden = g_proj_1_->forward(hidden_states_mutable);
    gate_hidden = infinicore::op::silu(gate_hidden);
    auto gates = g_proj_2_->forward(gate_hidden);
    gates = gates->view({1, seq_len, 3, total_num_attention_heads_});
    gates = local_head_gates(gates, 3, total_num_attention_heads_, num_attention_heads_);
    gates = infinicore::op::sigmoid(gates);
    auto gate_sum = infinicore::op::sum(gates, {2}, false); // [1, seq, heads]
    auto gate_expanded = expand_head_gate(gate_sum, head_dim_);
    nsa_heads = infinicore::op::mul(nsa_heads, gate_expanded);

    auto attn_output = nsa_heads->view({1, seq_len, num_attention_heads_ * head_dim_});
    return o_proj_->forward(attn_output);
}

void VideoNSAAttention::process_weights_after_loading() {
    infinilm::layers::attention::Attention::process_weights_after_loading();
    g_proj_1_->process_weights_after_loading();
    g_proj_2_->process_weights_after_loading();
}

void VideoNSAAttention::reset_runtime_state() const {
    infinilm::layers::attention::Attention::reset_runtime_state();
    g_proj_1_->reset_runtime_state();
    g_proj_2_->reset_runtime_state();
    nsa_k_cmp_cache_.reset();
    nsa_v_cmp_cache_.reset();
    nsa_cmp_cache_ready_ = false;
}

} // namespace infinilm::models::videonsa
