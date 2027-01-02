#include "compressor.hpp"
#include "deepseek_v4_decoder.hpp"
#include "hyper_connection.hpp"
#include "model_config.hpp"
#include "model_factory.hpp"
#include "native_ops.hpp"
#include "request_rows.hpp"
#include "rotary_frequencies.hpp"

#include "base/i8_gemm.h"
#include "base/pack_experts_infinilm.h"
#include "base/per_channel_quant_i8.h"
#include "base/q_lora_quant_infinilm.h"
#include "engine/deepseek_v4_metadata.hpp"
#include "engine/distributed/communication_group.hpp"
#include "engine/rank_barrier.hpp"
#include "execution/submit.hpp"
#include "global_state/forward_context.hpp"
#include "layers/embedding/embedding.hpp"
#include "layers/linear/dense.hpp"
#include "models/models_registry.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infinilm::engine {
DeepSeekV4CompressionPlan mtp_plan(const DeepSeekV4AttentionMetadata &, const runtime::Tensor &,
                                   const runtime::Tensor &, size_t, bool);
}
namespace infinilm::models::deepseek_v4 {
namespace {

using runtime::DataType;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;
using weights::Weight;
using C4SequentialIndex = infini::ops::C4IndexSequentialInfinilm;
using ModelConfig = config::ModelConfig;
using Rank = engine::distributed::RankInfo;
using Linear = nn::Linear;
using ColumnLinear = nn::ColumnParallelLinear;
using RowLinear = nn::RowParallelLinear;
using RMSNorm = layers::RMSNorm;
using Quant = quantization::CompressedTensors;

constexpr size_t kV4TensorParallelSize = 8;

struct V4Config {
    size_t hidden, vocab, heads, output_groups, q_rank, o_rank, experts, intermediate;
    size_t topk, hash_layers, index_heads, streams, iterations, max_positions;
    double rms_eps, hc_eps, route_scale, swiglu_limit;
    std::vector<size_t> ratios;
    std::shared_ptr<Quant> quant;
    bool is_mtp, classic_mtp_target;
    bool packed_int4, quantized_output;

    V4Config(const ModelConfig &config, const Rank &rank)
        : hidden(config.get<size_t>("hidden_size")), vocab(config.get<size_t>("vocab_size")),
          heads(config.get<size_t>("num_attention_heads")), output_groups(config.get<size_t>("o_groups")),
          q_rank(config.get<size_t>("q_lora_rank")), o_rank(config.get<size_t>("o_lora_rank")),
          experts(config.get<size_t>("n_routed_experts")), intermediate(config.get<size_t>("moe_intermediate_size")),
          topk(config.get<size_t>("num_experts_per_tok")), hash_layers(config.get<size_t>("num_hash_layers")),
          index_heads(config.get<size_t>("index_n_heads")), streams(config.get<size_t>("hc_mult")),
          iterations(config.get<size_t>("hc_sinkhorn_iters")), max_positions(config.get<size_t>("max_position_embeddings")),
          rms_eps(config.get<double>("rms_norm_eps")), hc_eps(config.get<double>("hc_eps")),
          route_scale(config.get<double>("routed_scaling_factor")), swiglu_limit(config.get<double>("swiglu_limit")),
          ratios(config.get<std::vector<size_t>>("compress_ratios")),
          is_mtp(config.get<std::string>("model_type") == "deepseek_v4_mtp"),
          classic_mtp_target(!is_mtp && config.get_or<bool>(kClassicMtpTargetKey, false)) {
        packed_int4 = config.packed_experts();
        quantized_output = config.quantized_wo_a();
        const auto layers = config.get<size_t>("num_hidden_layers");
        const auto &json = config.get_config_json();
        if (!json.contains("quantization_config") || !json.at("quantization_config").is_object() || json.at("quantization_config").value("quant_method", "") != std::string("compressed-tensors")) {
            throw std::invalid_argument("DeepSeek V4 mainline currently requires the channel INT8 W8A8 checkpoint");
        }
        if (rank.tp_size != kV4TensorParallelSize || rank.pp_size != 1 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size || !rank.comm || config.get_dtype() != DataType::kBFloat16 || config.get<size_t>("head_dim") != 512 || config.get<size_t>("qk_rope_head_dim") != 64 || config.get<size_t>("num_key_value_heads") != 1 || config.get<size_t>("n_shared_experts") != 1 || config.get<size_t>("index_head_dim") != 128 || config.get<size_t>("index_topk") != 512 || config.get<size_t>("sliding_window") != 128 || config.get<std::string>("scoring_func") != "sqrtsoftplus" || !config.get_or<bool>("norm_topk_prob", true) || !heads || heads % 8 || output_groups != 8 || !intermediate || intermediate % 8 || !hidden || !vocab || !q_rank || !o_rank || !experts || !topk || topk > experts || !index_heads || streams != 4 || !iterations || !max_positions || !layers || ratios.size() < layers || (is_mtp && (layers != 1 || hash_layers != 0 || ratios != std::vector<size_t>{0})) || hash_layers > layers || !std::isfinite(swiglu_limit) || swiglu_limit <= 0) {
            throw std::invalid_argument("Unsupported DeepSeek V4 Flash W8A8 configuration");
        }
        // Resolve the required operator family once, outside graph capture.
        const auto device = rank.device.type();
        if (infini::ops::QueryNormRopeInfinilm::active_implementation_indices(device).empty()
            || infini::ops::C4IndexSequentialInfinilm::active_implementation_indices(device).empty()
            || infini::ops::CastRzInfinilm::active_implementation_indices(device).empty()) {
            throw std::invalid_argument("Missing channel INT8 query, index or reduction operators");
        }
        ratios.resize(layers);
        quant = std::make_shared<Quant>(json.at("quantization_config"));
    }
};

template <class Op, class... Args>
void submit(Runtime &rt, const Args &...args) {
    execution::submit<Op>(rt, Op::DefaultConfig(rt.device().type()), args...);
}

Tensor add(Runtime &rt, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(rt, a->shape(), a->dtype());
    submit<infini::ops::Add>(rt, a, b, out);
    return out;
}

Tensor cast(Runtime &rt, const Tensor &value, DataType dtype) {
    auto out = Tensor::empty(rt, value->shape(), dtype);
    submit<infini::ops::Cast>(rt, value, out);
    return out;
}

// The HCU custom reduction used by the reference accumulates rank-local
// BF16 contributions in FP32 and truncates only the final writeback.
Tensor reduce_tp_rounded(Runtime &rt, const Tensor &sum, DataType output_type, infinicclComm_t comm,
                         const std::vector<size_t> &query_offsets, bool packed_collectives) {
    if (packed_collectives) {
        engine::distributed::allreduce_(rt, sum, sum, infinicclSum, comm);
    } else {
        for_each_request(query_offsets, [&](const RequestRows &rows) {
            auto part = rows.slice(sum);
            engine::distributed::allreduce_(rt, part, part, infinicclSum, comm);
        });
    }
    auto output = Tensor::empty(rt, sum->shape(), output_type);
    submit<infini::ops::CastRzInfinilm>(rt, sum, output);
    return output;
}

bool env_enabled(const char *);
static Tensor prefill_sum(Runtime &rt, bool packed_int4_, Tensor input, infinicclComm_t comm, bool native_bf16) {
    const auto dest_type = native_bf16 ? DataType::kBFloat16 : DataType::kFloat32;
    const auto src = input->dtype() == dest_type ? input : cast(rt, input, dest_type);
    auto out = src; // Both projections are consumed by this in-place sum.
    engine::distributed::allreduce_(rt, src, out, infinicclSum, comm);
    // Drain eager TP work before the next layer allocates or releases SDK workspaces.
    if (!rt.isGraphRecording() && packed_int4_
        && env_enabled("INFINILM_DSV4_SYNC_PREFILL")) {
        rt.syncStream();
    }
    return native_bf16 ? out : cast(rt, out, DataType::kBFloat16);
}

Tensor reduce_tp(Runtime &rt, bool packed_int4_, const Tensor &local, infinicclComm_t comm,
                 const std::vector<size_t> &query_offsets, bool packed_collectives) {
    if (packed_int4_ && local->dtype() == DataType::kBFloat16 && env_enabled("INFINILM_DSV4_BF16_TP")) {
        return prefill_sum(rt, packed_int4_, local, comm, true);
    }
    if (!packed_int4_ && packed_collectives && rt.isGraphRecording()
        && local->dtype() == DataType::kBFloat16 && local->ndim() == 2 && local->size(1) == 4096
        && local->size(0) >= 4 && local->size(0) <= 64 && local->is_contiguous()) {
        auto result = Tensor::empty(rt, local->shape(), local->dtype());
        engine::distributed::allreduce_(rt, result, local, infinicclSum, comm);
        return result;
    }
    return reduce_tp_rounded(rt, cast(rt, local, DataType::kFloat32), local->dtype(), comm,
                             query_offsets, packed_collectives);
}

// Cast only after FP32 reduction. The BF16 AllGather then moves the same
// values that would have been written on every rank by the FP32 AllReduce.
Tensor scatter_gather_attn_prefill(Runtime &rt, const Tensor &sum, infinicclComm_t comm,
                                   const std::vector<size_t> &query_offsets) {
    constexpr size_t ranks = kV4TensorParallelSize;
    constexpr size_t min_rows = 1024;
    const auto output = Tensor::empty(rt, sum->shape(), DataType::kBFloat16);
    for_each_request(query_offsets, [&](const RequestRows &rows) {
        const auto input_part = rows.slice(sum);
        const auto output_part = rows.slice(output);
        if (rows.count < min_rows || rows.count % ranks != 0) {
            engine::distributed::allreduce_(rt, input_part, input_part, infinicclSum, comm);
            submit<infini::ops::CastRzInfinilm>(rt, input_part, output_part);
            return;
        }
        const Shape shard_shape{rows.count / ranks, sum->size(1)};
        auto reduced = Tensor::empty(rt, shard_shape, DataType::kFloat32);
        auto narrowed = Tensor::empty(rt, shard_shape, DataType::kBFloat16);
        engine::distributed::reduce_scatter_(rt, reduced, input_part, infinicclSum, comm);
        submit<infini::ops::CastRzInfinilm>(rt, reduced, narrowed);
        engine::distributed::allgather_(rt, output_part, narrowed, comm);
    });
    return output;
}

Tensor normalize_query_and_rotate(Runtime &rt, bool packed_int4_, const Tensor &input, const Tensor &weight,
                                  float epsilon, const Tensor &positions, const Tensor &frequencies) {
    const bool fused = !packed_int4_ || env_enabled("INFINILM_DSV4_QUERY_NORM_ROPE");
    if (fused && input->dtype() == DataType::kBFloat16) {
        auto output = Tensor::empty(rt, input->shape(), input->dtype());
        submit<infini::ops::QueryNormRopeInfinilm>(rt, input, weight, positions,
                                                   frequencies, epsilon, output);
        return output;
    }
    auto fp32 = cast(rt, input, DataType::kFloat32);
    auto normalized = Tensor::empty(rt, input->shape(), DataType::kFloat32);
    submit<infini::ops::RmsNorm>(rt, fp32, weight, epsilon, normalized);
    auto rounded = cast(rt, normalized, input->dtype());
    apply_rotary_tail(rt, rounded, positions, frequencies);
    return rounded;
}

struct MixWeights {
    Tensor projection, scale, base;
};

struct C4ScorePlan {
    static constexpr size_t ranks = 8;
    std::array<std::vector<RequestRows>, ranks> scored;
    std::vector<RequestRows> sequential;
    std::array<size_t, ranks> row_counts{};
    size_t gathered_rows{};
};

std::optional<C4ScorePlan> make_c4_score_plan(const int32_t *lengths, size_t rows,
                                              bool long_single = false) {
    constexpr auto top = static_cast<int32_t>(C4SequentialIndex::kMaxCandidates);
    constexpr size_t stripe_rows = 512;
    constexpr size_t wide_score_min_rows = 1024;
    struct Stripe {
        RequestRows rows;
        uint64_t candidates;
    };

    const auto contiguous_rows = (rows + C4ScorePlan::ranks - 1) / C4ScorePlan::ranks;
    if (contiguous_rows < wide_score_min_rows) {
        return std::nullopt;
    }

    C4ScorePlan plan;
    std::vector<Stripe> stripes;
    std::array<uint64_t, C4ScorePlan::ranks> contiguous_work{};
    for (size_t first = 0; first < rows;) {
        const bool scored = lengths[first] > top;
        size_t end = first + 1;
        while (end < rows && (lengths[end] > top) == scored
               && (!scored || end - first < stripe_rows)) {
            ++end;
        }
        const RequestRows span{first, end - first};
        if (scored) {
            uint64_t candidates = 0;
            for (size_t row = first; row < end; ++row) {
                const auto length = static_cast<uint64_t>(lengths[row]);
                candidates += length;
                contiguous_work[row / contiguous_rows] += length;
            }
            stripes.push_back({span, candidates});
        } else {
            plan.sequential.push_back(span);
        }
        first = end;
    }

    std::stable_sort(stripes.begin(), stripes.end(), [](const Stripe &a, const Stripe &b) {
        return a.candidates > b.candidates;
    });
    std::array<uint64_t, C4ScorePlan::ranks> work{};
    for (const auto &stripe : stripes) {
        const auto rank = std::min_element(work.begin(), work.end()) - work.begin();
        plan.scored[rank].push_back(stripe.rows);
        plan.row_counts[rank] += stripe.rows.count;
        work[rank] += stripe.candidates;
    }
    plan.gathered_rows = *std::max_element(plan.row_counts.begin(), plan.row_counts.end());
    const auto least_rows = *std::min_element(plan.row_counts.begin(), plan.row_counts.end());
    const auto previous_work = *std::max_element(contiguous_work.begin(), contiguous_work.end());
    const auto balanced_work = *std::max_element(work.begin(), work.end());
    // Keep the wide score kernel on every rank. Require a smaller gather
    // and a meaningful decrease in the maximum per-rank candidate count.
    if (plan.sequential.empty() || least_rows < wide_score_min_rows
        || (!long_single && (plan.gathered_rows >= contiguous_rows || balanced_work + balanced_work / 10 >= previous_work))) {
        return std::nullopt;
    }

    for (auto &rank : plan.scored) {
        std::sort(rank.begin(), rank.end(), [](const RequestRows &a, const RequestRows &b) {
            return a.first < b.first;
        });
        size_t merged = 0;
        for (const auto span : rank) {
            if (merged && rank[merged - 1].first + rank[merged - 1].count == span.first) {
                rank[merged - 1].count += span.count;
            } else {
                rank[merged++] = span;
            }
        }
        rank.resize(merged);
    }
    return plan;
}

// Three short verify spans can contribute up to four rows apiece.
constexpr size_t kMtpPackedOwners = 3;
constexpr size_t kMtpWideOwners = 16;
constexpr size_t kPackedSharedExpertRows = kMtpWideOwners * 4;
constexpr size_t kC4IndexWidth = 128;
constexpr size_t kC4IndexTopK = 512;
constexpr size_t kC4IndexMaxUnscoredPages = kC4IndexTopK / (kV4PageSize / 4);

bool env_enabled(const char *name) {
    const auto *mode = std::getenv(name);
    return mode && std::string_view(mode) == "1";
}

bool packed_shared_constants_enabled() {
    return env_enabled("INFINILM_MTP_GRAPH_PACKED_SHARED_EXPERT_CONSTANTS");
}

bool k3_draft_seed_enabled() {
    const auto *mode = std::getenv("INFINILM_MTP_GRAPH_K3_DRAFT_SEED");
    return mode && std::string_view(mode) == "1";
}

struct CompressedStoreRows {
    Tensor sources, positions, slots;
};

struct BatchMetadata {
    Tensor position, swa_indices, swa_lengths, swa_slots, page_table;
    Tensor c4_slots, c4_positions, c4_lengths, c4_sparse_lengths, c4_sources, c4_state_slots;
    Tensor c128_slots, c128_positions, c128_indices, c128_lengths, c128_sources, c128_state_slots;
    std::vector<size_t> query_offsets;
    bool packed_decode{};
    bool c4_sequential{};
    size_t c4_query_begin{};
    bool c4_tp_shard{};
    std::optional<C4ScorePlan> c4_score_plan;
    std::optional<RoutedExperts> shared_expert_route{};
    bool packed_decode_collectives{};
    bool packed_decode_mla{};
    unsigned partial_decode_mla_rows{};
    bool packed_shared_constants{};
    bool short_c4_index{};
    bool packed_collectives{};
    bool draft_span_mhc{};
    bool packed_mhc_pre{};
    bool batched_decode_mhc_pre{};
    bool c128_no_store{};
    bool stage_c128{};
    bool c128_state_only{};
    bool share_flashmla_schedule{};
    // Derived from the current execution's stable length buffers by Graph nodes.
    // Keep these outputs out of tensors(), which enumerates only incoming copies.
    std::array<Tensor, 3> flashmla_schedules{};
    bool reuse_c4_flashmla_schedule{};
    std::vector<Tensor> c4_flashmla_schedules;
    bool direct_decode_wo_a{};
    bool batch_decode_wo_a{};
    bool joined_decode_qkv{};
    bool joined_qkv_scale_first{};
    bool tile_verify_projections{};
    bool packed_compressor_projection{};
    bool packed_moe_gate{};
    bool packed_all_flashmla{};
    bool packed_c4_flashmla{};
    bool grouped_verify_mla{};
    size_t verify_mla_tile{8};
    size_t tile_verify_shared_expert{};
    size_t tile_verify_routed_experts{};
    std::array<std::array<Tensor, 3>, kPackedSharedExpertRows / kV4TensorParallelSize - 1> verify_tail_schedules{};
    bool c4_decode_row_shard{};
    bool c4_decode_score_shard{};
    bool fuse_c4_index_key{};
    bool uniform_decode_positions{};
    std::optional<CompressedStoreRows> c4_prefill_store;
    bool pack_mhc_prefill{};
    Tensor packed_decode_metadata;
    bool packed_decode_inputs{};
    bool fresh_swa_only{};
    bool short_context_engine{};
    bool deferred{};
    bool close4{}, close128{};
    bool fresh_short_pack{};
    bool fresh_short_reduce{};
    mutable Tensor shared_c4_sequential;
    bool scatter_attn_prefill{};
    bool widen_wo_b_prefill{};
    bool fuse_q_lora_quant{};
    bool matrix_wq_b{};
    bool native_attention_matrix{};
    bool packed_logits_matrix{};
    bool vector_attention_rms{};
    bool share_prefill_qkv_quant{};
    size_t first_prefill_page{}, prefill_pages{};
    bool sequence_parallel{};
    bool stream_ordered_sp{};

    auto tensors() const {
        return std::array<const Tensor *, 17>{&position, &swa_indices, &swa_lengths, &swa_slots, &page_table,
                                              &c4_slots, &c4_positions, &c4_lengths, &c4_sparse_lengths, &c4_sources, &c4_state_slots,
                                              &c128_slots, &c128_positions, &c128_indices, &c128_lengths, &c128_sources, &c128_state_slots};
    }
};

// Only normalized activations enter TP attention and the experts. Keep
// each residual row and its mHC coefficients on a single rank in between.
// Eager SP uses the owner Runtime's single stream for both CCL and Ops.
// Pooled leases can be reused on that stream in submission order. The
// final residual gather still drains before the batch is handed back.
Tensor scatter_prefill_rows(Runtime &rt, const Tensor &local, infinicclComm_t comm, bool ordered) {
    auto shape = local->shape();
    shape[0] /= kV4TensorParallelSize;
    auto shard = Tensor::empty(rt, shape, local->dtype());
    engine::distributed::reduce_scatter_(rt, shard, local, infinicclSum, comm);
    if (!ordered) {
        rt.syncStream();
    }
    return shard;
}

Tensor gather_prefill_rows(Runtime &rt, const Tensor &shard, infinicclComm_t comm, bool ordered = false) {
    auto shape = shard->shape();
    shape[0] *= kV4TensorParallelSize;
    auto full = Tensor::empty(rt, shape, shard->dtype());
    engine::distributed::allgather_(rt, full, shard, comm);
    if (!ordered) {
        rt.syncStream();
    }
    return full;
}

constexpr size_t flashmla_schedule_index(size_t ratio) {
    return ratio == 0 ? 0 : ratio == 4 ? 1
                                       : 2;
}

bool short_verify_layout(const std::vector<size_t> &offsets, size_t total_rows,
                         size_t min_rows = 2, size_t max_rows = 4, size_t max_owners = 3) {
    if (offsets.size() < 2 || offsets.size() > max_owners + 1 || offsets.front() != 0 || offsets.back() != total_rows) {
        return false;
    }
    for (size_t i = 1; i < offsets.size(); ++i) {
        if (offsets[i] <= offsets[i - 1]) {
            return false;
        }
        const auto rows = offsets[i] - offsets[i - 1];
        if (rows < min_rows || rows > max_rows) {
            return false;
        }
    }
    return true;
}

Tensor bucket_decode_page_table(const Tensor &table, bool wide = false, bool limit_matrix = false) {
    constexpr size_t kLastParallelPageWidth = 64;
    const auto width = table->size(1);
    if (width == 0 || width >= kLastParallelPageWidth) {
        return table;
    }
    // The shifted buckets absorb crossings such as 16 -> 17 and 32 -> 33.
    // Keep the unscored and parallel C4 selector ranges separate.
    // Preserve the Iluvatar C4 score matrix path through its 2048-key
    // limit. A padding-only 33rd page otherwise selects scalar scoring.
    const size_t capacity = limit_matrix && width > 29 && width <= 32 ? size_t(32)
                          : wide && width <= 32
                              ? (width <= kC4IndexMaxUnscoredPages ? kC4IndexMaxUnscoredPages : size_t(32))
                          : width <= kC4IndexMaxUnscoredPages ? (width + 1) / 2 * 2
                                                              : std::min(kLastParallelPageWidth, (width + 2) / 4 * 4 + 1);
    if (capacity == width) {
        return table;
    }

    const auto rows = table->size(0);
    auto values = std::make_shared<std::vector<int32_t>>(rows * capacity, -1);
    const auto *source = reinterpret_cast<const int32_t *>(table->data());
    for (size_t row = 0; row < rows; ++row) {
        std::copy_n(source + row * width, width, values->data() + row * capacity);
    }
    const runtime::Device cpu{runtime::Device::Type::kCpu};
    return Tensor::from_blob(values->data(), {rows, capacity}, DataType::kInt32, cpu, values);
}

// Graph bucket width. A Direct K=2 verification span is an anchor and up to
// two proposals. Longer or non-direct requests still run on the original path.
constexpr size_t kTargetSpan = 3;
static_assert(kTargetSpan * kMtpWideOwners < 128 && kV4PageSize >= 128);

// A K=1 verification request consumes an anchor and one proposed token.
// Use the same owner count for attention metadata and the physical ID buffer.
// Both optional tail plans leave the default two buckets unchanged.
size_t pair_bucket(size_t capacity, size_t owners) {
    if (owners <= 2 && env_enabled("INFINILM_DSV4_SMALL_PAIR")) {
        return owners == 1 ? 1 : 2;
    }
    if (owners <= 4) {
        return 4;
    }
    if (capacity > 8 && owners <= 8 && env_enabled("INFINILM_DSV4_MID_VERIFY")) {
        return 8;
    }
    return capacity;
}

size_t target_bucket_owners(size_t capacity) {
    const char *setting = std::getenv("IND03_TARGET_PAD_OWNERS");
    if (!setting || !*setting || std::string_view(setting) == "0") {
        return 0;
    }
    char *end = nullptr;
    const auto owners = std::strtoul(setting, &end, 10);
    if (*end || owners < 4 || owners > capacity || owners > kMtpWideOwners) {
        throw std::invalid_argument("IND03_TARGET_PAD_OWNERS must be 4..capacity");
    }
    return owners;
}

// The last physical block is private to the model. Never publish it to the
// cache manager. Even calls outside the Direct path cannot address that page.
void check_public_pages(const Tensor &tables, const Tensor &slots, size_t page) {
    if (!page) {
        return;
    }
    const auto *blocks = reinterpret_cast<const int32_t *>(tables->data());
    const auto *raw = reinterpret_cast<const int64_t *>(slots->data());
    for (size_t i = 0; i < tables->numel(); ++i) {
        if (blocks[i] >= static_cast<int64_t>(page)) {
            throw std::out_of_range("Target block outside public cache");
        }
    }
    for (size_t i = 0; i < slots->numel(); ++i) {
        if (raw[i] >= static_cast<int64_t>(page * kV4PageSize)) {
            throw std::out_of_range("Target slot outside public cache");
        }
    }
}

template <class T, class Fill>
Tensor append_host_rows(const Tensor &tensor, size_t extra_rows, Fill fill) {
    if (!extra_rows || !tensor->size(0) || tensor->nbytes() != tensor->numel() * sizeof(T)
        || !tensor->is_contiguous() || tensor->device().type() != runtime::Device::Type::kCpu) {
        throw std::invalid_argument("Invalid Target host metadata for graph bucket");
    }
    auto shape = tensor->shape();
    shape[0] += extra_rows;
    const auto added = extra_rows * (tensor->numel() / tensor->size(0));
    auto owner = std::make_shared<std::vector<T>>(tensor->numel() + added);
    std::memcpy(owner->data(), tensor->data(), tensor->nbytes());
    for (size_t i = 0; i < added; ++i) {
        (*owner)[tensor->numel() + i] = fill(i);
    }
    return Tensor::from_blob(owner->data(), shape, tensor->dtype(), tensor->device(), owner);
}

// Raw SWA and compressor history are bounded. Compressed KV and the
// indexer still use the original physical page IDs for the whole context.
// This cache is private to one rank worker with exclusive, unshared pages.
struct WindowPages {
    std::optional<std::vector<int64_t>> mapping;
    std::vector<int64_t> available;
    std::vector<size_t> retired;

    void reset(size_t full, size_t resident) {
        mapping.reset();
        available.clear();
        retired.clear();
        if (resident >= full) {
            return;
        }
        mapping.emplace(full, -1);
        for (size_t i = resident; i; --i) {
            available.push_back(i - 1);
        }
    }

    void prepare(const Tensor &tables, const Tensor &positions, const Tensor &offsets) {
        if (!mapping) {
            return;
        }
        if (tables->ndim() != 2 || tables->dtype() != DataType::kInt32 || offsets->dtype() != DataType::kInt32 || offsets->numel() != tables->size(0) + 1 || (positions->dtype() != DataType::kInt32 && positions->dtype() != DataType::kInt64) || !tables->is_contiguous() || !positions->is_contiguous() || !offsets->is_contiguous()) {
            throw std::invalid_argument("Invalid window page metadata");
        }
        const auto *ids = reinterpret_cast<const int32_t *>(tables->data());
        const auto *off = reinterpret_cast<const int32_t *>(offsets->data());
        const auto position = [&](int32_t i) -> int64_t {
            return positions->dtype() == DataType::kInt32
                     ? reinterpret_cast<const int32_t *>(positions->data())[i]
                     : reinterpret_cast<const int64_t *>(positions->data())[i];
        };
        const auto width = tables->size(1);
        // Keep the previous page, including rollback and overlapped compression.
        // Do not evict pages of absent requests or reuse a slot within a call.
        std::vector<uint8_t> usage(mapping->size(), 0);
        // A long prefill may be followed by other requests before its first
        // decode. Its early pages are outside the window even while absent.
        for (auto page : retired) {
            usage[page] = 1;
        }
        retired.clear();
        for (size_t r = 0; r < tables->size(0); ++r) {
            if (off[r] < 0 || off[r + 1] <= off[r] || size_t(off[r + 1]) > positions->numel()) {
                throw std::invalid_argument("Invalid window request offsets");
            }
            const auto first = position(off[r]);
            const auto last = position(off[r + 1] - 1);
            if (first < 0 || last < first || size_t(last) / kV4PageSize >= width) {
                throw std::invalid_argument("Invalid window request positions");
            }
            for (size_t j = 0; j <= size_t(last) / kV4PageSize; ++j) {
                const int32_t page = ids[r * width + j];
                if (page < 0 || size_t(page) >= usage.size() || usage[page] > 1) {
                    throw std::invalid_argument("Compact SWA requires exclusive valid cache pages");
                }
                usage[page] = j + 1 < size_t(first) / kV4PageSize ? 3 : 2;
                if (usage[page] == 2 && j + 2 < size_t(last) / kV4PageSize) {
                    retired.push_back(page);
                }
            }
        }
        for (size_t i = 0; i < usage.size(); ++i) {
            auto &slot = (*mapping)[i];
            if ((usage[i] == 1 || usage[i] == 3) && slot >= 0) {
                available.push_back(slot);
                slot = -1;
            }
        }
        for (size_t i = 0; i < usage.size(); ++i) {
            auto &slot = (*mapping)[i];
            if (usage[i] == 2 && slot < 0) {
                if (available.empty()) {
                    throw std::runtime_error("SWA resident page budget exhausted");
                }
                slot = available.back();
                available.pop_back();
            }
        }
    }
};

BatchMetadata make_batch(Runtime &rt, Tensor &ids, bool packed_int4_, const InfinilmModel::Input &input,
                         bool classic_mtp_target, bool is_mtp, bool ordinary_graph,
                         PagedCacheWriteSet *writes, size_t page, size_t bucket, WindowPages &window) {
    const runtime::Device cpu{runtime::Device::Type::kCpu};
    auto host = [&](const std::optional<Tensor> &value) {
        if (!value || !*value) {
            throw std::invalid_argument("DeepSeek V4 requires paged input metadata");
        }
        return (*value)->device() == cpu ? *value : (*value)->to(rt, cpu);
    };
    auto device = [&](const Tensor &t) {
        auto out = Tensor::empty(rt, t->shape(), t->dtype());
        out->copy_from(rt, t);
        return out;
    };
    const auto &prepared = input.deepseek_v4_host_batch;
    const auto positions = prepared ? prepared->positions() : host(input.position_ids);
    const auto offsets = prepared ? prepared->offsets() : host(input.input_offsets);
    const auto *plans = !window.mapping && prepared && prepared->plans() ? &*prepared->plans() : nullptr;
    const auto tables = prepared ? prepared->tables() : host(input.block_tables);
    const auto slots = prepared ? prepared->slots() : host(input.slot_mapping);
    window.prepare(tables, positions, offsets);
    auto metadata = plans ? plans->attention : engine::build_deepseek_v4_attention_metadata(tables, slots, positions, offsets, window.mapping, kV4PageSize, classic_mtp_target);
    auto c4 = plans ? plans->c4 : engine::build_deepseek_v4_compression_plan(metadata, positions, offsets, 4);
    auto c128 = plans ? plans->c128 : engine::mtp_plan(metadata, positions, offsets, 128, classic_mtp_target);
    check_public_pages(tables, slots, page);
    Tensor padded_positions;
    // When the plan cache can retain several shapes, avoid scoring padded
    // C4 rows for a mostly empty verification bucket. The bounded-memory
    // single-plan path still uses its fixed allocation.
    const bool sparse_scored_batch = bucket && offsets->numel() <= bucket / 2 + 1
                                  && tables->size(1) > kC4IndexMaxUnscoredPages
                                  && env_enabled("INFINILM_MTP_GRAPH_C3_TARGET_PLAN_CACHE");
    // K=1 verifies a pair per request. Reuse a small or full TP graph
    // across a shrinking batch without allocating an additional graph bank.
    const bool pair_graph = packed_int4_ && page && bucket
                         && env_enabled("INFINILM_DSV4_K1_TAIL")
                         && !env_enabled("INFINILM_DSV4_STAGE_MTP_C128");
    const size_t span = pair_graph ? 2 : kTargetSpan;
    if (pair_graph) {
        bucket = pair_bucket(bucket, offsets->numel() - 1);
    }
    if ((!packed_int4_ || pair_graph) && page && bucket && !sparse_scored_batch && !writes && !ordinary_graph && classic_mtp_target && !is_mtp
        && input.mtp_graph_direct_commit && input.sample_all_positions && input.return_draft_hidden_states
        && !input.rollback_v4_cache && !input.mtp_scratch_step && !input.mtp_draft_cache_only
        && !input.mtp_last_logits && !input.target_hidden_states && !input.mtp_eager_packed_direct_commit
        && positions->numel() < bucket * span && offsets->numel() <= bucket + 1
        && env_enabled("INFINILM_MTP_GRAPH_C8") && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED")
        && (pair_graph || (env_enabled("INFINILM_MTP_GRAPH_C8_TARGET_BATCH") && env_enabled("INFINILM_MTP_GRAPH_C8_TARGET_MATRIX") && env_enabled("INFINILM_MTP_GRAPH_C8_PACKED_MHC_PRE") && env_enabled("INFINILM_MTP_GRAPH_C8_VERIFY_MLA_GROUPS") && env_enabled("INFINILM_DSV4_C4_FLASHMLA_SCHEDULE") && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS") && !env_enabled("INFINILM_MTP_GRAPH_C8_REFERENCE_OUTPUT")))
        && metadata.c128_page_indices->size(1) <= 512) {
        const auto *raw = reinterpret_cast<const int32_t *>(offsets->data());
        const std::vector<size_t> real(raw, raw + offsets->numel());
        if (short_verify_layout(real, positions->numel(), 2, span, bucket)) {
            const size_t expanded = bucket * span;
            const size_t add = expanded - positions->numel();
            // Keep every real row at the same index. Build a single independent
            // fresh span, not repeated writes to a shared dummy slot. The normal
            // planners now choose all C4 ring writers and global row sources.
            auto tail_positions = [&](auto zero) {
                using T = decltype(zero);
                auto storage = std::make_shared<std::vector<T>>(expanded);
                std::memcpy(storage->data(), positions->data(), positions->nbytes());
                for (size_t i = 0; i < add; ++i) {
                    (*storage)[positions->numel() + i] = i;
                }
                return Tensor::from_blob(storage->data(), {expanded}, positions->dtype(), cpu, storage);
            };
            padded_positions = positions->dtype() == DataType::kInt64
                                 ? tail_positions(int64_t{})
                                 : tail_positions(int32_t{});
            auto more_tables = append_host_rows<int32_t>(tables, 1,
                                                         [page](size_t i) { return i ? -1 : static_cast<int32_t>(page); });
            auto more_slots = append_host_rows<int64_t>(slots, add,
                                                        [page](size_t i) { return static_cast<int64_t>(page * kV4PageSize + i); });
            auto more_offsets = append_host_rows<int32_t>(offsets, 1,
                                                          [expanded](size_t) { return static_cast<int32_t>(expanded); });
            metadata = engine::build_deepseek_v4_attention_metadata(
                more_tables, more_slots, padded_positions, more_offsets, window.mapping, kV4PageSize, true);
            c4 = engine::build_deepseek_v4_compression_plan(metadata, padded_positions, more_offsets, 4);
            c128 = engine::mtp_plan(metadata, padded_positions, more_offsets, 128, true);
        }
    }
    if (writes) {
        *writes = {metadata.raw_out_loc, metadata.c4_out_loc, metadata.c128_out_loc,
                   c4.state_slots, c128.state_slots};
    }
    const auto *c4_lengths = reinterpret_cast<const int32_t *>(metadata.c4_topk_lengths_raw->data());
    const auto rows = positions->numel();
    const auto *c4_end = c4_lengths + rows;
    const auto *first_scored = std::find_if(c4_lengths, c4_end, [](int32_t length) {
        return length > static_cast<int32_t>(C4SequentialIndex::kMaxCandidates);
    });
    const bool c4_sequential = first_scored == c4_end;
    // A single packed request can omit a contiguous prefix. Keep the GEMM
    // layout for multi-request and small speculative verification batches.
    const size_t c4_query_begin = !c4_sequential && offsets->numel() == 2 && rows >= 16
                                    ? static_cast<size_t>(first_scored - c4_lengths)
                                    : 0;
    const auto *row_offsets = reinterpret_cast<const int32_t *>(offsets->data());
    std::vector<size_t> query_offsets(row_offsets, row_offsets + offsets->numel());
    const auto all_past_prefill = [rows](const auto *values) {
        return std::all_of(values, values + rows, [](auto position) { return position > 0; });
    };
    // The body specializes request-local projections by their query spans.
    // Only a full batch with one new token per request uses the decode plan.
    const bool packed_decode = query_offsets.size() == rows + 1
                            && std::adjacent_find(query_offsets.begin(), query_offsets.end(),
                                                  [](size_t left, size_t right) { return right != left + 1; })
                                   == query_offsets.end()
                            && (positions->dtype() == DataType::kInt64
                                    ? all_past_prefill(reinterpret_cast<const int64_t *>(positions->data()))
                                    : all_past_prefill(reinterpret_cast<const int32_t *>(positions->data())));
    // All ranks use the same paged cache layout in fresh prefill. For
    // multiple requests each span has its own short prefix.
    const bool multi_request = query_offsets.size() > 2;
    const bool long_single_c4 = !multi_request && rows > 8192 && rows <= 32768
                             && c4_query_begin && rows - c4_query_begin >= 8192;
    const bool shard_candidate = (!packed_int4_ || env_enabled("INFINILM_DSV4_C4_DECODE_ROW_SHARD")) && !c4_sequential && (multi_request ? rows >= 4096 && rows <= 32768 : long_single_c4 || (c4_query_begin && rows >= 3072 && rows <= 8192 && rows - c4_query_begin >= 512));
    bool c4_tp_shard = false;
    if (shard_candidate) {
        const auto *setting = std::getenv(multi_request ? "INFINILM_DSV4_C4_BATCH_TP_SHARD"
                                                        : "INFINILM_DSV4_C4_TP_SHARD");
        const auto fresh_spans = [&](const auto *positions_data) {
            bool fresh = true;
            for_each_request(query_offsets, [&](const RequestRows &span) {
                fresh = fresh && span.count >= 16 && positions_data[span.first] == 0
                     && positions_data[span.first + span.count - 1] == static_cast<int64_t>(span.count - 1);
            });
            return fresh;
        };
        c4_tp_shard = (!setting || std::string_view(setting) != "0")
                   && (positions->dtype() == DataType::kInt64
                           ? fresh_spans(reinterpret_cast<const int64_t *>(positions->data()))
                           : fresh_spans(reinterpret_cast<const int32_t *>(positions->data())));
    }
    std::optional<C4ScorePlan> c4_score_plan;
    if (c4_tp_shard && (multi_request || long_single_c4)) {
        const auto *setting = std::getenv("INFINILM_DSV4_C4_BALANCED_SHARD");
        if (!setting || std::string_view(setting) != "0") {
            c4_score_plan = make_c4_score_plan(c4_lengths, rows, long_single_c4);
        }
        if (long_single_c4) {
            // Keep the legacy unsharded projection if this long plan is unavailable.
            c4_tp_shard = c4_score_plan.has_value();
        }
    }
    bool c128_no_store = false;
    const bool single_state_only = query_offsets.size() == 2
                                && env_enabled("INFINILM_MTP_GRAPH_K3_C128_STATE_ONLY") && env_enabled("INFINIOPS_V4_C128_POOL_SHORT");
    const bool multi_state_only = query_offsets.size() == 4 && env_enabled("INFINILM_MTP_GRAPH_C3_C128_STATE_ONLY");
    const bool ordinary_state_only = ordinary_graph && packed_decode && !classic_mtp_target && !is_mtp
                                  && rows >= 2 && rows <= 4 && env_enabled("INFINILM_DSV4_DECODE_C128_STATE_ONLY");
    const bool packed_verify = packed_int4_
                            && classic_mtp_target && input.mtp_graph_direct_commit;
    const size_t wide_limit = (packed_verify || env_enabled("IND03_TARGET_STATE16"))
                                ? kMtpWideOwners
                                : size_t(8);
    const bool wide_state_only = query_offsets.size() <= wide_limit + 1 && env_enabled("INFINILM_MTP_GRAPH_C8")
                              && env_enabled("INFINILM_MTP_GRAPH_C8_C128_STATE_ONLY");
    const bool verify_state_only = classic_mtp_target && input.mtp_graph_direct_commit
                                && (single_state_only || multi_state_only || wide_state_only)
                                && short_verify_layout(query_offsets, positions->numel(), 2, 4, wide_state_only ? wide_limit : 3);
    // Inspect the host metadata before upload. The target may skip pooling only
    // when no owner closes a C128 group. All ranks vote before graph selection.
    if ((!packed_int4_ && (ordinary_state_only || verify_state_only)) || (packed_verify && verify_state_only && wide_state_only)) {
        const auto *slots = reinterpret_cast<const int32_t *>(metadata.c128_out_loc->data());
        c128_no_store = std::all_of(slots, slots + metadata.c128_out_loc->numel(),
                                    [](int32_t slot) { return slot == -1; });
    }
    const bool verify_meta = !packed_int4_ && !is_mtp && classic_mtp_target && input.mtp_graph_direct_commit
                          && short_verify_layout(query_offsets, rows, 2, 4, kMtpWideOwners)
                          && env_enabled("IND03_TARGET_META");
    // The specialized prefill is valid only on fresh, whole requests. Do not
    // compact any decode, rollback, cache replay or partial prefill input.
    bool fresh_mtp = !packed_int4_ && !is_mtp && classic_mtp_target && !packed_decode
                  && !input.rollback_v4_cache && !input.mtp_scratch_step && !input.mtp_graph_direct_commit
                  && rows >= 128 && rows <= 8192 && env_enabled("IND03_TARGET_PREFILL");
    // Compact only the output rows of fresh prefill requests. The C4
    // indexer and the state rings still consume every projected input.
    bool packed_prefill_store = packed_int4_
                             && !is_mtp && !packed_decode
                             && !input.rollback_v4_cache && !input.mtp_scratch_step
                             && !input.mtp_graph_direct_commit && rows >= 128
                             && env_enabled("INFINILM_DSV4_COMPACT_PREFILL_STORE")
                             && !env_enabled("INFINILM_DSV4_STAGE_MTP_C128");
    if (fresh_mtp || packed_prefill_store) {
        const auto fresh = [&](const auto *pos) {
            bool ok = true;
            for_each_request(query_offsets, [&](const RequestRows &part) {
                ok = ok && part.count >= 128 && pos[part.first] == 0
                  && static_cast<size_t>(pos[part.first + part.count - 1]) == part.count - 1;
            });
            return ok;
        };
        const bool valid = positions->dtype() == DataType::kInt64
                             ? fresh(reinterpret_cast<const int64_t *>(positions->data()))
                             : fresh(reinterpret_cast<const int32_t *>(positions->data()));
        fresh_mtp = fresh_mtp && valid;
        packed_prefill_store = packed_prefill_store && valid;
    }
    const bool optimize_prefill = fresh_mtp || (!packed_int4_ && !packed_decode && !classic_mtp_target && !is_mtp);
    const bool bucket_pages = ordinary_graph && packed_decode && !classic_mtp_target && !is_mtp
                           && (rows <= 8 || (rows <= 16 && env_enabled("INFINILM_DSV4_WIDE_GRAPH")))
                           && env_enabled("INFINILM_DSV4_GRAPH_PAGE_BUCKET");
    const bool draft_meta = !packed_int4_ && is_mtp && !ordinary_graph
                         && input.target_hidden_states && !input.mtp_draft_cache_only && !input.sample_all_positions
                         && !input.rollback_v4_cache && !input.mtp_scratch_step
                         && short_verify_layout(query_offsets, rows, 1, 4, kMtpWideOwners)
                         && env_enabled("IND03_DRAFT_META");
    // Bucket the graph input only. The live page mapping and rollback
    // destinations above still use the actual sequence lengths.
    const bool packed_mtp_metadata = packed_int4_
                                  && (classic_mtp_target || is_mtp) && rows <= kPackedSharedExpertRows
                                  && env_enabled("INFINILM_DSV4_MTP_PAGE_BUCKET");
    // Reuse one graph per C4 scoring regime for ordinary TP decode.
    // Only the table tail is padded. Slots and valid attention lengths
    // still come from the live page map for each request.
    const bool wide_pages = rows > 8 || (bucket_pages && packed_int4_ && env_enabled("INFINILM_DSV4_WIDE_PAGE_REUSE"));
    const auto graph_page_table = (verify_meta || draft_meta || packed_mtp_metadata)
                                    ? bucket_decode_page_table(metadata.page_table, true)
                                : bucket_pages ? bucket_decode_page_table(metadata.page_table, wide_pages,
                                                                          packed_int4_
                                                                              && env_enabled("INFINILM_DSV4_MATRIX_PAGE_LIMIT"))
                                               : metadata.page_table;

    const bool stage_c128 = classic_mtp_target && !is_mtp && packed_int4_ && env_enabled("INFINILM_DSV4_STAGE_MTP_C128");
    if (stage_c128) {
        const auto *slots = reinterpret_cast<const int32_t *>(metadata.c128_out_loc->data());
        c128_no_store = std::none_of(slots, slots + rows, [](int32_t slot) { return slot >= 0; });
    }
    const bool compact_prefill = packed_prefill_store || fresh_mtp || (optimize_prefill && rows >= 128 && env_enabled("INFINILM_DSV4_COMPACT_PREFILL_STORE"));
    // Projection and state destinations still cover all input rows. Only
    // rows whose output slot is valid need pooling, RoPE and page storage.
    const auto compact_store = [&](const Tensor &sources, const Tensor &pos, const Tensor &slots)
        -> std::optional<CompressedStoreRows> {
        const bool staged = stage_c128 && sources->size(1) == 128;
        if (!compact_prefill && !staged) {
            return {};
        }
        const auto *slot_data = reinterpret_cast<const int32_t *>(slots->data());
        const auto *pos_data = reinterpret_cast<const int32_t *>(pos->data());
        const auto *source_data = reinterpret_cast<const int32_t *>(sources->data());
        size_t count = std::count_if(slot_data, slot_data + rows, [](int32_t slot) { return slot >= 0; });
        if (!count || count == rows) {
            return {};
        }
        const size_t window = sources->size(1);
        // Reuse a graph across small, unequal numbers of closed windows.
        // Padding never writes a slot or refers to a real token.
        if (staged && packed_verify && rows <= 64) {
            size_t capacity = 2;
            while (capacity < count) {
                capacity *= 2;
            }
            count = std::min(capacity, rows);
        }
        auto d_sources = std::make_shared<std::vector<int32_t>>(count * window, -1);
        auto d_pos = std::make_shared<std::vector<int32_t>>(count);
        auto d_slots = std::make_shared<std::vector<int32_t>>(count, -1);
        size_t out = 0;
        for (size_t row = 0; row < rows; ++row) {
            if (slot_data[row] < 0) {
                continue;
            }
            std::memcpy(d_sources->data() + out * window, source_data + row * window, window * sizeof(int32_t));
            (*d_pos)[out] = pos_data[row];
            (*d_slots)[out] = slot_data[row];
            ++out;
        }
        const auto transfer = [&](const auto &data, const Shape &shape) {
            auto host = Tensor::from_blob(data->data(), shape, DataType::kInt32, cpu, data);
            return staged ? host : device(host);
        };
        return CompressedStoreRows{transfer(d_sources, {count, window}), transfer(d_pos, {count}),
                                   transfer(d_slots, {count})};
    };
    auto compact_c128_store = compact_store(c128.sources, metadata.c128_positions, metadata.c128_out_loc);
    std::array<Tensor, 16> fields{
        metadata.swa_indices, metadata.swa_topk_lengths, metadata.raw_out_loc,
        graph_page_table, metadata.c4_out_loc, metadata.c4_positions,
        metadata.c4_topk_lengths_raw, metadata.c4_sparse_topk_lengths, c4.sources, c4.state_slots,
        compact_c128_store ? compact_c128_store->slots : metadata.c128_out_loc,
        compact_c128_store ? compact_c128_store->positions : metadata.c128_positions,
        metadata.c128_page_indices, metadata.c128_topk_lengths_clamp1,
        compact_c128_store ? compact_c128_store->sources : c128.sources, c128.state_slots};
    Tensor packed_metadata, packed_positions;
    const bool compact_mtp_metadata = (packed_mtp_metadata || ((is_mtp || (classic_mtp_target && input.mtp_graph_direct_commit)) && rows <= kPackedSharedExpertRows && env_enabled("IND03_MTP_METADATA"))) && std::all_of(fields.begin(), fields.end(), [&](const Tensor &t) {
                                          return t && t->device() == cpu && t->dtype() == DataType::kInt32 && t->is_contiguous();
                                      });
    if ((compact_mtp_metadata || (ordinary_graph && packed_decode && !classic_mtp_target && !is_mtp)) && env_enabled("INFINILM_DSV4_PACK_GRAPH_METADATA")) {
        // Plan-owned views use the same alignment as separate allocations.
        constexpr size_t alignment = 256 / sizeof(int32_t);
        std::array<size_t, 16> offsets{};
        size_t total = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            offsets[i] = total;
            total += (fields[i]->numel() + alignment - 1) / alignment * alignment;
        }
        // Native host inputs, without physical padding, can share a single
        // allocation and H2D copy. Keep both int64 arrays 256-byte aligned.
        const auto &pos = *input.position_ids;
        const bool pack_inputs = packed_int4_ && !padded_positions && ids->device() == cpu
                              && pos->device() == cpu && ids->numel() == rows
                              && pos->numel() == rows && ids->is_contiguous() && pos->is_contiguous()
                              && ids->dtype() == DataType::kInt64 && pos->dtype() == DataType::kInt64;
        const size_t stride = (2 * rows + alignment - 1) / alignment * alignment;
        const size_t token_offset = total;
        if (pack_inputs) {
            total += 2 * stride;
        }
        auto bytes = std::make_shared<std::vector<int32_t>>(total);
        if (pack_inputs) {
            std::memcpy(bytes->data() + token_offset, ids->data(), ids->nbytes());
            std::memcpy(bytes->data() + token_offset + stride, pos->data(), pos->nbytes());
        }
        for (size_t i = 0; i < fields.size(); ++i) {
            std::memcpy(bytes->data() + offsets[i], fields[i]->data(), fields[i]->nbytes());
        }
        auto host_pack = Tensor::from_blob(bytes->data(), {total}, DataType::kInt32, cpu, bytes);
        packed_metadata = device(host_pack);
        if (pack_inputs) {
            const auto owner = std::make_shared<Tensor>(packed_metadata);
            auto *base = reinterpret_cast<int32_t *>(packed_metadata->data()) + token_offset;
            ids = Tensor::from_blob(base, {rows}, DataType::kInt64, rt.device(), owner);
            packed_positions = Tensor::from_blob(base + stride, {rows}, DataType::kInt64, rt.device(), owner);
        }
        for (size_t i = 0; i < fields.size(); ++i) {
            fields[i] = packed_metadata->narrow({{0, offsets[i], fields[i]->numel()}})
                            ->view(fields[i]->shape());
        }
    } else {
        for (auto &field : fields) {
            if (field->device() == cpu) {
                field = device(field);
            }
        }
    }
    // The plan already has the validated CPU positions. Upload only the
    // actual row set consumed by the graph, including any verification pad.
    if (ids->device() == cpu) {
        ids = device(ids);
    }
    auto device_positions = packed_positions ? packed_positions : input.position_ids.value()->view({positions->numel()});
    if (padded_positions) {
        if (device_positions->dtype() != padded_positions->dtype()) {
            throw std::invalid_argument("Target position dtype changed during staging");
        }
        device_positions = device(padded_positions);
    } else if (device_positions->device() == cpu) {
        device_positions = device(device_positions);
    }
    BatchMetadata batch{device_positions,
                        fields[0], fields[1], fields[2], fields[3], fields[4], fields[5], fields[6],
                        fields[7], fields[8], fields[9], fields[10], fields[11], fields[12], fields[13],
                        fields[14], fields[15], std::move(query_offsets), packed_decode, c4_sequential,
                        c4_query_begin, c4_tp_shard, std::move(c4_score_plan)};
    if (packed_int4_ && !classic_mtp_target && !is_mtp && packed_decode && env_enabled("INFINILM_DSV4_DEFER_COMPRESS")) {
        const auto closing = [](const Tensor &t) {
            const auto *ptr = reinterpret_cast<const int32_t *>(t->data());
            return std::any_of(ptr, ptr + t->numel(), [](int32_t i) { return i >= 0; });
        };
        batch.deferred = true;
        batch.close4 = closing(metadata.c4_out_loc);
        batch.close128 = closing(metadata.c128_out_loc);
    }
    batch.packed_decode_inputs = static_cast<bool>(packed_positions);
    batch.packed_decode_metadata = std::move(packed_metadata);
    // Positions are the validated host-side metadata (not GPU position IDs).
    if (is_mtp && input.mtp_draft_cache_only && !packed_decode
        && !input.mtp_eager_c3_draft_repair_cache_only
        && env_enabled("IND03_DRAFT_SWA_ONLY") && rows >= 64 && rows <= 8192) {
        const auto fresh = [&](const auto *pos) {
            bool ok = true;
            for_each_request(batch.query_offsets, [&](const RequestRows &part) {
                ok = ok && part.count >= 64 && part.first + part.count <= rows;
                if (ok) {
                    for (size_t j = 0; j < part.count; ++j) {
                        if (static_cast<size_t>(pos[part.first + j]) != j) {
                            ok = false;
                            break;
                        }
                    }
                }
            });
            return ok;
        };
        batch.fresh_swa_only = positions->dtype() == DataType::kInt64
                                 ? fresh(reinterpret_cast<const int64_t *>(positions->data()))
                                 : fresh(reinterpret_cast<const int32_t *>(positions->data()));
    }
    batch.c4_prefill_store = compact_store(c4.sources, metadata.c4_positions, metadata.c4_out_loc);
    if (optimize_prefill && rows > 3072 && env_enabled("INFINILM_DSV4_PREFILL_PAGE_WINDOW")) {
        const auto width = metadata.page_table->size(1);
        const auto *table = reinterpret_cast<const int32_t *>(metadata.page_table->data());
        constexpr size_t kMaxValidatedPrefillRowsPerRequest = 8192;
        bool validated_length = true;
        size_t first = std::numeric_limits<size_t>::max(), last = 0;
        for_each_request(batch.query_offsets, [&](const RequestRows &part) {
            if (part.count > kMaxValidatedPrefillRowsPerRequest) {
                validated_length = false;
                return;
            }
            if (!part.count) {
                return;
            }
            const auto *pages = table + part.first * width;
            for (size_t col = 0; col < width; ++col) {
                if (pages[col] < 0) {
                    continue;
                }
                first = std::min(first, static_cast<size_t>(pages[col]));
                last = std::max(last, static_cast<size_t>(pages[col]));
            }
        });
        if (validated_length && first <= last) {
            batch.first_prefill_page = first;
            batch.prefill_pages = last - first + 1;
        }
    }
    batch.pack_mhc_prefill = optimize_prefill && multi_request && (fresh_mtp || env_enabled("INFINILM_DSV4_PACK_MHC_PREFILL"));
    batch.scatter_attn_prefill = optimize_prefill && env_enabled("INFINILM_DSV4_ATTN_TP_RSAG");
    batch.widen_wo_b_prefill = optimize_prefill && env_enabled("INFINILM_DSV4_WO_B_WIDEN");
    batch.fuse_q_lora_quant = !packed_int4_ && (!classic_mtp_target || fresh_mtp) && !is_mtp && env_enabled("INFINILM_DSV4_FUSE_Q_LORA_QUANT");
    batch.vector_attention_rms = !packed_int4_ && (!classic_mtp_target || fresh_mtp) && !is_mtp && env_enabled("INFINILM_DSV4_VECTOR_ATTN_RMS");
    batch.share_prefill_qkv_quant = optimize_prefill && rows >= (fresh_mtp ? 1024 : 4096) && env_enabled("INFINILM_DSV4_SHARE_PREFILL_QKV_QUANT");
    // The reference GEMM chooses its accumulation order from the full prefill batch.
    if (!packed_int4_ && !packed_decode && !classic_mtp_target) {
        if (multi_request && (env_enabled("INFINILM_DSV4_COMPRESS_PREFILL_REFERENCE") || (optimize_prefill && rows >= 256 && env_enabled("INFINILM_DSV4_PACK_COMPRESS_PREFILL")))) {
            batch.packed_compressor_projection = true;
        }
        batch.fuse_c4_index_key = optimize_prefill && rows >= 128 && env_enabled("INFINILM_DSV4_FUSE_PREFILL_INDEX_KEY");
    }
    if (!packed_int4_ && packed_decode && !classic_mtp_target && rows > 1 && rows <= 16) {
        const auto *mode = std::getenv("INFINILM_DSV4_COMPRESS_PROJECTION");
        batch.packed_compressor_projection = mode && std::string_view(mode) == "packed";
    }
    if (!packed_int4_ && packed_decode && rows >= 2 && rows <= 8) {
        const auto uniform_positions = [rows](const auto *values) {
            return std::all_of(values + 1, values + rows, [first = values[0]](auto position) { return position == first; });
        };
        batch.uniform_decode_positions = positions->dtype() == DataType::kInt64
                                           ? uniform_positions(reinterpret_cast<const int64_t *>(positions->data()))
                                           : uniform_positions(reinterpret_cast<const int32_t *>(positions->data()));
        const auto *setting = std::getenv("INFINILM_DSV4_PACKED_DECODE_MLA");
        if (!setting || std::string_view(setting) == "1") {
            const auto tested_context = [rows](const auto *values) {
                return std::all_of(values, values + rows, [](auto position) { return position < 8192; });
            };
            batch.packed_decode_mla = positions->dtype() == DataType::kInt64
                                        ? tested_context(reinterpret_cast<const int64_t *>(positions->data()))
                                        : tested_context(reinterpret_cast<const int32_t *>(positions->data()));
            if (!batch.packed_decode_mla && env_enabled("INFINILM_DSV4_PARTIAL_DECODE_MLA")) {
                const auto eligible = [rows](const auto *values) {
                    unsigned mask = 0;
                    for (size_t row = 0; row < rows; ++row) {
                        if (values[row] < 8192) {
                            mask |= 1u << row;
                        }
                    }
                    // Only contiguous runs of at least two rows can share an MLA call.
                    return mask & ((mask << 1) | (mask >> 1));
                };
                batch.partial_decode_mla_rows = positions->dtype() == DataType::kInt64
                                                  ? eligible(reinterpret_cast<const int64_t *>(positions->data()))
                                                  : eligible(reinterpret_cast<const int32_t *>(positions->data()));
            }
        }
    }
    batch.c128_no_store = c128_no_store;
    batch.stage_c128 = stage_c128;
    if (stage_c128) {
        batch.close128 = !c128_no_store;
    }
    if (fresh_mtp && rows <= 4096 && multi_request && env_enabled("IND03_FRESH_SHORT")) {
        bool ok = true;
        for_each_request(batch.query_offsets, [&](const RequestRows &part) {
            ok = ok && part.count >= 128 && part.count <= 1024;
        });
        batch.fresh_short_pack = ok;
        batch.fresh_short_reduce = ok && env_enabled("IND03_FRESH_REDUCE");
        if (batch.fresh_short_reduce) {
            batch.scatter_attn_prefill = false;
        }
    }
    // Eager Iluvatar prompts share token-local projection launches. Keep
    // offset-dependent cache updates and sparse lengths request-local.
    if (packed_int4_ && !rt.isGraphRecording()
        && !packed_decode && !is_mtp && rows >= 128 && rows <= 4096
        && env_enabled("INFINILM_DSV4_ILU_PREFILL_BATCH")) {
        batch.share_prefill_qkv_quant = true;
        if (multi_request) {
            batch.batch_decode_wo_a = true;
            bool long_spans = true;
            for_each_request(batch.query_offsets, [&](const RequestRows &span) {
                long_spans = long_spans && span.count >= 64;
            });
            if (long_spans) {
                batch.packed_moe_gate = true;
                batch.packed_compressor_projection = true;
            }
        }
    }
    if (fresh_mtp && env_enabled("IND03_PREFILL_GATE")) {
        batch.packed_moe_gate = true;
    }
    if (fresh_mtp && env_enabled("IND03_PREFILL_COMPRESS")) {
        batch.packed_compressor_projection = true;
    }
    if (fresh_mtp && env_enabled("IND03_TARGET_PREFILL_PACK")) {
        batch.packed_compressor_projection = true;
        batch.packed_moe_gate = true;
    }
    if (!packed_int4_ && classic_mtp_target && !is_mtp && env_enabled("IND03_TARGET_SHORT_C4")) {
        // For a dedicated short-context engine the 512 sequential candidates
        // exhaust all C4 entries. Only page IDs and lengths influence the list.
        // Fail before running a scored request against an unmaterialized index.
        if (!c4_sequential) {
            throw std::invalid_argument("Short C4 engine requires an unscored context; restart without IND03_TARGET_SHORT_C4");
        }
        batch.short_context_engine = true;
    }
    return batch;
}

class Attention final : public weights::ModelWeights {
    const bool packed_int4_;

public:
    Attention(Runtime &rt, const V4Config &c, const Rank &rank, size_t ratio)
        : packed_int4_(c.packed_int4), ratio_(ratio), heads_(c.heads / rank.tp_size), index_heads_(c.index_heads),
          tp_rank_(rank.tp_rank), tp_size_(rank.tp_size), eps_(c.rms_eps) {
        comm_ = rank.comm;
        const auto bf = DataType::kBFloat16;
        const auto rank_id = size_t(rank.tp_rank), ranks = size_t(rank.tp_size);
        sink_ = bind_weight("attn_sink", Weight(Tensor::empty_parameter(rt, {heads_}, DataType::kFloat32), 0, rank_id, ranks));
        wq_a_ = bind_child("wq_a", std::make_shared<Linear>(rt, c.hidden, c.q_rank, c.quant, false, bf));
        wkv_ = bind_child("wkv", std::make_shared<Linear>(rt, c.hidden, kV4HeadDim, c.quant, false, bf));
        wq_b_ = bind_child("wq_b", std::make_shared<ColumnLinear>(rt, c.q_rank, c.heads * kV4HeadDim, c.quant, false, bf, rank_id, ranks));
        if (c.quantized_output) {
            wo_a_ = bind_child("wo_a", std::make_shared<ColumnLinear>(rt, heads_ * kV4HeadDim, c.output_groups * c.o_rank, c.quant, false, bf, rank_id, ranks));
        } else {
            wo_a_ = bind_child("wo_a", std::make_shared<ColumnLinear>(rt, heads_ * kV4HeadDim, c.output_groups * c.o_rank, false, bf, rank_id, ranks));
        }
        wo_b_ = bind_child("wo_b", std::make_shared<RowLinear>(rt, c.output_groups * c.o_rank, c.hidden, c.quant, false, bf, rank_id, ranks, rank.comm));
        q_norm_ = bind_child("q_norm", std::make_shared<RMSNorm>(rt, c.q_rank, c.rms_eps, bf));
        kv_norm_ = bind_child("kv_norm", std::make_shared<RMSNorm>(rt, kV4HeadDim, c.rms_eps, bf));
        q_ones_ = Tensor::empty(rt, {kV4HeadDim}, DataType::kFloat32);
        std::vector<float> ones(kV4HeadDim, 1.0f);
        rt.memcpyH2D(q_ones_->data(), ones.data(), q_ones_->nbytes(), false);
        if (ratio_) {
            compressor_ = bind_child("compressor", std::make_shared<Compressor>(rt, c.hidden, kV4HeadDim, ratio_, c.rms_eps));
        }
        if (ratio_ == 4) {
            index_compressor_ = bind_child("indexer.compressor", std::make_shared<Compressor>(rt, c.hidden, 128, 4, c.rms_eps));
            index_query_ = bind_child("indexer.wq_b", std::make_shared<Linear>(rt, c.q_rank, index_heads_ * 128, c.quant, false, bf));
            index_weights_ = bind_child("indexer.weights_proj", std::make_shared<Linear>(rt, c.hidden, index_heads_, false, bf));
        }
    }

    void process_weights_after_loading(Runtime &rt, bool) override {
        kv_norm_fp32_ = cast(rt, kv_norm_->weight(), DataType::kFloat32);
        if (ratio_ == 4 && packed_int4_
            && env_enabled("INFINILM_DSV4_JOIN_C4_PROJECTION")) {
            joined_compressor_ = compressor_->joined_weight(rt, *index_compressor_);
            // The joined weight is used only by the small-row C4 projection.
            // Transpose it once on load, retaining the KV then index column order.
            if (joined_compressor_ && rt.device().type() == infini::rt::Device::Type::kIluvatar
                && env_enabled("INFINILM_DSV4_C4_NN") && env_enabled("INFINIOPS_DSV4_C4_NN")
                && env_enabled("INFINIOPS_DSV4_SPLIT_PROJECTION")) {
                joined_compressor_ = joined_compressor_->permute({1, 0})->contiguous(rt);
                if (tp_rank_ == 0 && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                    std::fprintf(stderr, "DSV4_C4_NN packed rows=%zu cols=%zu\n",
                                 joined_compressor_->size(0), joined_compressor_->size(1));
                }
            }
        }
        if (!env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN")) {
            return;
        }
        const auto q = wq_a_->weight();
        const auto kv = wkv_->weight();
        if (q->dtype() != DataType::kInt8 || kv->dtype() != DataType::kInt8 || q->shape() != Shape{1024, 4096} || kv->shape() != Shape{512, 4096}) {
            return;
        }
        const auto q_scale = wq_a_->get_parameter_ref("weight_scale").tensor();
        const auto kv_scale = wkv_->get_parameter_ref("weight_scale").tensor();
        joined_qkv_weight_ = Tensor::empty(rt, {1536, 4096}, DataType::kInt8);
        joined_qkv_weight_->narrow({{0, 0, 1024}})->copy_from(rt, q);
        joined_qkv_weight_->narrow({{0, 1024, 512}})->copy_from(rt, kv);
        if (packed_int4_) {
            if (env_enabled("INFINILM_DSV4_OA_NN") && wo_a_->weight()->dtype() == DataType::kInt8 && wo_a_->weight()->shape() == Shape{1024, 4096}) {
                oa_nn_ = wo_a_->weight()->permute({1, 0})->contiguous(rt);
            }
            // CoreX small-batch projection reads the output channels contiguously.
            joined_qkv_weight_ = joined_qkv_weight_->permute({1, 0})->contiguous(rt)->permute({1, 0});
        }
        joined_qkv_scale_ = Tensor::empty(rt, {1536, 1}, DataType::kFloat32);
        joined_qkv_scale_->narrow({{0, 0, 1024}})->copy_from(rt, q_scale);
        joined_qkv_scale_->narrow({{0, 1024, 512}})->copy_from(rt, kv_scale);
    }

    void write_swa(Runtime &rt, Tensor x, const BatchMetadata &batch,
                   const LayerPagedCache &cache, const Tensor &frequencies) const {
        auto key = wkv_->forward(rt, x);
        store_swa_rows(rt, key, kv_norm_fp32_, batch.position, frequencies,
                       batch.swa_slots, static_cast<float>(eps_), cache.swa);
    }

    Tensor forward(Runtime &rt, Tensor x, const BatchMetadata &batch, const LayerPagedCache &cache,
                   const Tensor &frequencies, Tensor normalized_i8 = {}, Tensor normalized_scale = {}) const {
        const auto rows = x->size(0);
        Tensor q_input, swa_key;
        Tensor prefill_input_i8, prefill_scale;
        const auto project_prefill = [&](const Linear &projection) {
            const auto weight = projection.weight();
            auto output = Tensor::empty(rt, {rows, weight->size(0)}, DataType::kBFloat16);
            using Gemm = infini::ops::I8Gemm;
            execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly,
                                    Gemm::DefaultConfig(rt.device().type()), output, prefill_input_i8, prefill_scale,
                                    weight->permute({1, 0}), projection.get_parameter_ref("weight_scale").tensor(),
                                    std::optional<Tensor>{});
            return output;
        };
        Tensor q_lora, q_raw, input_i8, scale;
        const auto q_weight = wq_b_->weight();
        const bool matrix_wq_b = batch.matrix_wq_b && q_weight->size(0) == 4096;
        bool quantized_q = false;
        const auto project_qkv = [&] {
            if (batch.joined_decode_qkv && joined_qkv_weight_ && x->dtype() == DataType::kBFloat16 && x->is_contiguous()) {
                auto input_i8 = normalized_i8;
                auto scale = normalized_scale;
                if (!input_i8) {
                    input_i8 = Tensor::empty(rt, x->shape(), DataType::kInt8);
                    scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
                    submit<infini::ops::PerChannelQuantI8>(rt, x, input_i8, scale);
                }
                using Op = infini::ops::I8Gemm;
                infini::ops::DeepseekV4JoinedQkvConfig config(
                    batch.joined_qkv_scale_first, batch.native_attention_matrix);
                config.set_implementation_index(Op::DefaultConfig(rt.device().type()).implementation_index());
                const auto joined_weight = joined_qkv_weight_->permute({1, 0});
                const auto project = [&](RequestRows part) {
                    auto output = Tensor::empty(rt, {part.count, 1536}, DataType::kBFloat16);
                    if (packed_int4_) {
                        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly,
                                              Op::DefaultConfig(rt.device().type()), output, part.slice(input_i8),
                                              part.slice(scale), joined_weight, joined_qkv_scale_, std::optional<Tensor>{});
                        // Both fused consumers support views of the same 1536-column
                        // projection. Only the standalone Q normalization needs a copy.
                        auto q = output->narrow({{1, 0, 1024}});
                        auto kv = output->narrow({{1, 1024, 512}});
                        if (!batch.fuse_q_lora_quant || wq_b_->weight()->dtype() != DataType::kInt8
                            || wq_b_->weight()->size(1) != 1024 || wq_b_->alpha() != 1.f || wq_b_->has_bias()) {
                            q = q->contiguous(rt);
                        }
                        return std::pair{q, kv};
                    }
                    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config,
                                          output, part.slice(input_i8), part.slice(scale), joined_weight,
                                          joined_qkv_scale_, std::optional<Tensor>{});
                    const auto flat = output->view({part.count * 1536});
                    return std::pair{flat->narrow({{0, 0, part.count * 1024}})->view({part.count, 1024}),
                                     flat->narrow({{0, part.count * 1024, part.count * 512}})->view({part.count, 512})};
                };
                if (rows <= 16 || (rows <= 64 && (env_enabled("IND03_QKV_WIDE") || (packed_int4_ && env_enabled("INFINILM_DSV4_WIDE_QKV"))))) {
                    std::tie(q_input, swa_key) = project({0, rows});
                } else {
                    q_input = Tensor::empty(rt, {rows, 1024}, DataType::kBFloat16);
                    swa_key = Tensor::empty(rt, {rows, 512}, DataType::kBFloat16);
                    const auto copy_config = infini::ops::Copy::DefaultConfig(rt.device().type());
                    for (size_t first = 0; first < rows; first += 16) {
                        const RequestRows part{first, std::min<size_t>(16, rows - first)};
                        const auto [q, kv] = project(part);
                        execution::submit<infini::ops::Copy>(rt, execution::RecordingPolicy::DeviceOnly,
                                                             copy_config, q, false, part.slice(q_input));
                        execution::submit<infini::ops::Copy>(rt, execution::RecordingPolicy::DeviceOnly,
                                                             copy_config, kv, false, part.slice(swa_key));
                    }
                }
            } else if (batch.share_prefill_qkv_quant && !rt.isGraphRecording() && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && x->size(1) == 4096 && wq_a_->weight()->dtype() == DataType::kInt8 && wkv_->weight()->dtype() == DataType::kInt8 && !wq_a_->has_bias() && !wkv_->has_bias() && wq_a_->alpha() == 1.0f && wkv_->alpha() == 1.0f) {
                prefill_input_i8 = Tensor::empty(rt, x->shape(), DataType::kInt8);
                prefill_scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
                submit<infini::ops::PerChannelQuantI8>(rt, x, prefill_input_i8, prefill_scale);
                q_input = project_prefill(*wq_a_);
            } else {
                q_input = wq_a_->forward(rt, x);
            }
            const bool joined_view = packed_int4_
                                  && batch.fuse_q_lora_quant && q_input->stride(0) == 1536 && q_input->stride(1) == 1;
            quantized_q = (batch.fuse_q_lora_quant || matrix_wq_b) && q_input->dtype() == DataType::kBFloat16
                       && (q_input->is_contiguous() || joined_view) && q_input->size(1) == 1024 && q_weight->dtype() == DataType::kInt8 && q_weight->size(1) == 1024 && wq_b_->alpha() == 1.0f && !wq_b_->has_bias();
            if (quantized_q) {
                input_i8 = Tensor::empty(rt, q_input->shape(), DataType::kInt8);
                scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
                q_raw = Tensor::empty(rt, {rows, q_weight->size(0)}, DataType::kBFloat16);
                if (batch.fuse_q_lora_quant) {
                    q_lora = Tensor::empty(rt, q_input->shape(), DataType::kBFloat16);
                    using NormalizeQuant = infini::ops::QLoraQuantInfinilm;
                    execution::submit<NormalizeQuant>(rt, execution::RecordingPolicy::DeviceOnly,
                                                      NormalizeQuant::DefaultConfig(rt.device().type()), q_input, q_norm_->weight(),
                                                      static_cast<float>(q_norm_->eps()), q_lora, input_i8, scale);
                } else {
                    q_lora = q_norm_->forward(rt, q_input);
                    submit<infini::ops::PerChannelQuantI8>(rt, q_lora, input_i8, scale);
                }
            } else {
                q_lora = q_norm_->forward(rt, q_input);
            }
        };
        Tensor q, indices, lengths;
        const auto prepare_window = [&] {
            if (quantized_q) {
                using Gemm = infini::ops::I8Gemm;
                const auto default_config = Gemm::DefaultConfig(rt.device().type());
                infini::ops::DeepseekV4WqBMatrixConfig matrix_config;
                matrix_config.set_implementation_index(default_config.implementation_index());
                const auto &config = matrix_wq_b ? static_cast<const infini::ops::Config &>(matrix_config)
                                                 : default_config;
                const bool full_wqb = rows <= 64 && env_enabled("IND03_QKV_WIDE");
                const size_t tile_rows = batch.tile_verify_projections && matrix_wq_b && !full_wqb ? 16 : rows;
                const auto weight = q_weight->permute({1, 0});
                const auto weight_scale = wq_b_->get_parameter_ref("weight_scale").tensor();
                for (size_t first = 0; first < rows; first += tile_rows) {
                    const RequestRows part{first, std::min(tile_rows, rows - first)};
                    execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly,
                                            config, part.slice(q_raw), part.slice(input_i8), part.slice(scale),
                                            weight, weight_scale, std::optional<Tensor>{});
                }
            } else {
                q_raw = wq_b_->forward(rt, q_lora);
            }
            q_raw = q_raw->view({rows, heads_, kV4HeadDim});
            const auto eps = static_cast<float>(eps_);
            q = normalize_query_and_rotate(rt, packed_int4_, q_raw, q_ones_, eps, batch.position, frequencies);
            if (prefill_input_i8) {
                swa_key = project_prefill(*wkv_);
            }
            if (swa_key) {
                store_swa_rows(rt, swa_key, kv_norm_fp32_, batch.position, frequencies, batch.swa_slots, eps, cache.swa);
            } else {
                write_swa(rt, x, batch, cache, frequencies);
            }
        };
        Tensor index_key, index_slots;
        const auto prepare_compressed = [&] {
            Tensor projected_input = x;
            Tensor src = ratio_ == 4 ? batch.c4_sources : batch.c128_sources;
            Tensor dst = ratio_ == 4 ? batch.c4_state_slots : batch.c128_state_slots;
            const bool closing = ratio_ == 4 ? batch.close4 : batch.close128;
            const bool staged_c128 = ratio_ == 128 && batch.stage_c128;
            if (staged_c128 && !cache.staged_hidden) {
                throw std::logic_error("C128 staging requires a staged cache");
            }
            if (cache.staged_hidden) {
                // Only ordinary one-token queries have the complete previous
                // half-window in the projected ring at each C4 boundary.
                const bool tail_only = batch.deferred && ratio_ == 4 && batch.packed_decode
                                    && !batch.short_context_engine
                                    && env_enabled("INFINILM_DSV4_REUSE_C4_RING");
                const size_t gather_rows = (batch.deferred || staged_c128) && closing
                                             ? (tail_only ? src->numel() / 2 : src->numel())
                                             : 0;
                auto group = Tensor::empty(rt, {gather_rows, 4096}, DataType::kBFloat16);
                auto remap = Tensor::empty(rt, {gather_rows ? src->size(0) : size_t(0), src->size(1)}, DataType::kInt32);
                auto slots = Tensor::empty(rt, {gather_rows}, DataType::kInt32);
                if (!packed_int4_) {
                    throw std::logic_error("Staged compression requires the packed INT4 cache layout");
                }
                submit<infini::ops::StageCompressionInfinilm>(rt, x, dst, src, cache.staged_hidden, group, remap, slots);
                if (gather_rows) {
                    projected_input = group;
                    src = remap;
                    dst = slots;
                }
            }
            const bool emit = !(batch.deferred || staged_c128) || closing;
            if (ratio_ == 4) {
                const auto &compact = batch.c4_prefill_store;
                Tensor projected_kv, projected_key;
                const bool need_index = !(batch.short_context_engine && batch.shared_c4_sequential);
                if (emit && joined_compressor_ && need_index && batch.packed_compressor_projection
                    && projected_input->size(0) && projected_input->size(0) <= 64) {
                    // Both C4 branches consume the same BF16 rows. Keep FP32 outputs
                    // and independent state rings, including during MTP verification.
                    auto joined = layers::linear::dense_projection(
                        rt, projected_input, joined_compressor_, std::nullopt, 1.f, DataType::kFloat32,
                        joined_compressor_->size(0) == projected_input->size(1));
                    projected_kv = joined->narrow({{1, 0, 2048}});
                    projected_key = joined->narrow({{1, 2048, 512}});
                }
                if (emit) {
                    compressor_->store_paged(rt, projected_input, compact ? compact->sources : src,
                                             dst, cache.compressor_state,
                                             compact ? compact->positions : batch.c4_positions,
                                             frequencies, batch.query_offsets,
                                             compact ? compact->slots : batch.c4_slots, cache.compressed, kV4PageSize / 4,
                                             batch.packed_compressor_projection, projected_kv);
                }
                if (batch.short_context_engine && batch.shared_c4_sequential) {
                    indices = batch.shared_c4_sequential;
                } else {
                    index_key = emit ? index_compressor_->forward_index_key(
                                           rt, projected_input, src, dst, cache.indexer_state,
                                           batch.c4_positions, frequencies, batch.query_offsets,
                                           batch.packed_compressor_projection, batch.fuse_c4_index_key || bool(projected_key), projected_key)
                                     : Tensor::empty(rt, {0, 128}, DataType::kBFloat16);
                    index_slots = emit ? batch.c4_slots : Tensor::empty(rt, {0}, DataType::kInt32);
                }
                lengths = batch.c4_sparse_lengths;
            } else if (ratio_ == 128) {
                if (batch.c128_state_only && !staged_c128) {
                    compressor_->update_state(rt, x, batch.c128_state_slots, cache.compressor_state,
                                              batch.query_offsets, batch.packed_compressor_projection);
                } else if (emit) {
                    compressor_->store_paged(rt, projected_input, src, dst,
                                             cache.compressor_state, batch.c128_positions, frequencies,
                                             batch.query_offsets, batch.c128_slots, cache.compressed, kV4PageSize / 128,
                                             staged_c128 || batch.packed_compressor_projection);
                }
                indices = batch.c128_indices;
                lengths = batch.c128_lengths;
            }
        };
        // The query and its per-head weights do not depend on compression
        // state. Keep their layout and quantization identical on both paths.
        Tensor index_q, index_w;
        const auto project_index = [&] {
            const size_t shard = rows > tp_size_ ? rows / tp_size_ : 1;
            const RequestRows row{tp_rank_ * shard % rows, shard};
            // Both WqB projections quantize the same normalized rows.
            // Keep the indexer's TP slice and its own weight scale. Each
            // branch reads the immutable activation and per-row scale.
            Tensor projected;
            const auto weight = index_query_->weight();
            if (quantized_q && packed_int4_
                && env_enabled("INFINILM_DSV4_SHARE_INDEX_QUANT")
                && weight->dtype() == DataType::kInt8 && weight->size(1) == input_i8->size(1)
                && !index_query_->has_bias() && index_query_->alpha() == 1.f) {
                using Gemm = infini::ops::I8Gemm;
                projected = Tensor::empty(rt, {shard, weight->size(0)}, DataType::kBFloat16);
                execution::submit<Gemm>(rt, execution::RecordingPolicy::DeviceOnly,
                                        Gemm::DefaultConfig(rt.device().type()), projected,
                                        row.slice(input_i8), row.slice(scale), weight->permute({1, 0}),
                                        index_query_->get_parameter_ref("weight_scale").tensor(),
                                        std::optional<Tensor>{});
            } else {
                auto query_input = row.slice(q_lora);
                projected = index_query_->forward(rt, query_input);
            }
            index_q = projected->view({shard, index_heads_, kC4IndexWidth});
            apply_rotary_tail(rt, index_q, row.slice(batch.position), frequencies);
            auto weight_input = row.slice(x);
            index_w = index_weights_->forward(rt, weight_input);
        };
        const auto select_indices = [&] {
            if (!index_key) {
                return;
            }
            const auto &key = index_key;
            const auto &key_slots = index_slots;
            if (batch.short_c4_index) {
                // This table is too short for scoring. The key still updates the cache.
                auto query = key->view({rows, 1, kC4IndexWidth});
                auto weights = key->view({key->numel()})->narrow({{0, 0, rows}})->view({rows, 1});
                indices = Tensor::empty(rt, {rows, kC4IndexTopK}, DataType::kInt32);
                submit<infini::ops::C4IndexInfinilm>(rt, key, key_slots, query, weights, batch.page_table,
                                                     batch.c4_lengths, cache.indexer, indices);
            } else if (batch.c4_sequential) {
                indices = Tensor::empty(rt, {rows, C4SequentialIndex::kMaxCandidates}, DataType::kInt32);
                submit<C4SequentialIndex>(rt, key, key_slots, batch.page_table,
                                          batch.c4_lengths, cache.indexer, indices);
            } else if (batch.c4_tp_shard && tp_size_ == 8 && index_heads_ == 64
                       && !rt.isGraphRecording()) {
                indices = batch.c4_score_plan
                            ? index_balanced(rt, x, q_lora, key, batch, cache.indexer, frequencies)
                            : index_sharded(rt, x, q_lora, key, batch, cache.indexer, frequencies);
            } else if (batch.c4_decode_row_shard && tp_size_ == 8 && index_heads_ == 64) {
                // Each rank publishes the compressed key for every live row.
                // Each TP rank projects and scores its contiguous part.
                const size_t shard = rows > tp_size_ ? rows / tp_size_ : 1;
                const RequestRows row{tp_rank_ * shard % rows, shard};
                if (!index_q) {
                    project_index();
                }
                const auto &query = index_q;
                const auto &weights = index_w;
                auto local = Tensor::empty(rt, {shard, kC4IndexTopK}, DataType::kInt32);
                submit<infini::ops::C4IndexInfinilm>(
                    rt, key, key_slots, query, weights, row.slice(batch.page_table),
                    row.slice(batch.c4_lengths), cache.indexer, local);
                auto gathered = Tensor::empty(rt, {tp_size_ * shard, kC4IndexTopK}, DataType::kInt32);
                engine::distributed::allgather_(rt, gathered, local, comm_);
                // The extra ranks repeat valid work to keep the collective count fixed.
                indices = RequestRows{0, rows}.slice(gathered);
            } else {
                indices = Tensor::empty(rt, {rows, C4SequentialIndex::kMaxCandidates}, DataType::kInt32);
                const auto begin = batch.c4_query_begin;
                const auto scored_rows = rows - begin;
                const auto suffix = [&](const Tensor &value) {
                    return begin ? value->narrow({{0, begin, scored_rows}}) : value;
                };
                // Keep the Iluvatar projection geometry while eliding RoPE,
                // transform and score work on the sequential prefix.
                const bool preserve_rows = begin && packed_int4_;
                auto query_input = preserve_rows ? q_lora : suffix(q_lora);
                auto projected = index_query_->forward(rt, query_input);
                auto query = (preserve_rows ? suffix(projected) : projected)->view({scored_rows, index_heads_, 128});
                apply_rotary_tail(rt, query, suffix(batch.position), frequencies);
                // Keep the original BF16 GEMM geometry. Changing its number
                // of rows can alter rounding and move nearly tied candidates.
                auto weights = project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
                    auto input = part.slice(x);
                    return index_weights_->forward(rt, input);
                });
                if (batch.c4_decode_score_shard && begin == 0 && (rows == 2 * tp_size_ || rows == 12)
                    && tp_size_ == 8 && index_heads_ == 64) {
                    // Retain the original projection geometry and key writes.
                    // The Hygon score kernel treats its query rows independently.
                    // For M=12 repeat rows 0..3 on peers 6..7. Keep eight equal
                    // shards and consume only the first six in original order.
                    const RequestRows part{(2 * tp_rank_) % rows, 2};
                    auto local = Tensor::empty(rt, {part.count, kC4IndexTopK}, DataType::kInt32);
                    submit<infini::ops::C4IndexInfinilm>(
                        rt, key, key_slots, part.slice(query), part.slice(weights),
                        part.slice(batch.page_table), part.slice(batch.c4_lengths), cache.indexer, local);
                    auto gathered = rows == 2 * tp_size_ ? indices : Tensor::empty(rt, {2 * tp_size_, kC4IndexTopK}, DataType::kInt32);
                    engine::distributed::allgather_(rt, gathered, local, comm_);
                    if (rows != 2 * tp_size_) {
                        indices = RequestRows{0, rows}.slice(gathered);
                    }
                } else {
                    // A positive scalar common to all candidates does not change top-k.
                    submit<infini::ops::C4IndexInfinilm>(
                        rt, key, key_slots, query, suffix(weights), batch.page_table,
                        batch.c4_lengths, cache.indexer, indices);
                }
            }
            if (batch.short_context_engine) {
                batch.shared_c4_sequential = indices;
            }
        };
        // Project the joined Q/KV rows and update compression state from
        // the same normalized input. Only C4 selection consumes both the
        // normalized LoRA and the new index key. Keep its AllGather before
        // sparse attention and retain the original paging/rounding order.
        if (packed_int4_) {
            const bool parallel = packed_int4_
                               && rt.isGraphRecording() && (ratio_ == 4 || ratio_ == 128)
                               && (!batch.deferred || cache.staged_hidden)
                               && env_enabled("INFINILM_DSV4_PARALLEL_Q_EXPANSION");
            // Deferred compression stores one row until a window closes. In
            // that phase there is no projection to hide behind an early fork.
            // Keep a single fork at Q expansion until the next actual emission.
            const bool emit_compressed = !(batch.deferred || (ratio_ == 128 && batch.stage_c128))
                                      || (ratio_ == 4 ? batch.close4 : batch.close128);
            // On CoreX the C128 compressor competes with the first joined
            // projection. Overlap it with query expansion and the SWA store
            // instead. C4 still needs its independent index projection.
            const bool window_fork = parallel && ratio_ == 128 && !batch.deferred && !batch.stage_c128
                                  && rt.device().type() == infini::rt::Device::Type::kIluvatar
                                  && batch.joined_decode_qkv && joined_qkv_weight_ && batch.fuse_q_lora_quant
                                  && x->dtype() == DataType::kBFloat16 && rows >= 12 && rows <= 64;
            if (parallel && !window_fork && batch.joined_decode_qkv && joined_qkv_weight_
                && (emit_compressed || !env_enabled("INFINILM_DSV4_FORK_ON_PROJECTION"))
                && batch.fuse_q_lora_quant && env_enabled("INFINILM_DSV4_PARALLEL_QKV_PREFIX")) {
                if (ratio_ == 4 && !batch.c4_sequential) {
                    // With row-sharded scoring, let the query branch continue
                    // through RoPE while the main stream stores compressed keys.
                    // The second fork still joins both producers before scoring.
                    const bool early = batch.c4_decode_row_shard && !batch.short_c4_index
                                    && tp_size_ == kV4TensorParallelSize && index_heads_ == 64
                                    && !batch.deferred && !batch.short_context_engine
                                    && env_enabled("INFINILM_DSV4_EARLY_INDEX");
                    if (early && tp_rank_ == 0 && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                        std::fprintf(stderr, "DSV4_EARLY_INDEX capture rows=%zu\n", rows);
                    }
                    rt.recordGraphParallelBranches([&] {
                        project_qkv();
                        if (early) {
                            project_index();
                        }
                    }, prepare_compressed);
                    rt.recordGraphParallelBranches(prepare_window, select_indices);
                } else {
                    rt.recordGraphParallelBranches([&] {
                        project_qkv();
                        prepare_window(); }, [&] {
                        prepare_compressed();
                        select_indices(); });
                }
            } else {
                project_qkv();
                const auto compress_and_select = [&] {
                    prepare_compressed();
                    select_indices();
                };
                if (parallel && quantized_q && swa_key && !prefill_input_i8) {
                    if (window_fork && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                        static thread_local bool seen[65][2]{};
                        if (!seen[rows][batch.c128_state_only]) {
                            seen[rows][batch.c128_state_only] = true;
                            std::fprintf(stderr, "DSV4_C128_WINDOW_FORK rows=%zu state_only=%d\n",
                                         static_cast<size_t>(rows), int(batch.c128_state_only));
                        }
                    }
                    rt.recordGraphParallelBranches(prepare_window, compress_and_select);
                } else {
                    prepare_window();
                    compress_and_select();
                }
            }
        } else {
            project_qkv();
            prepare_window();
            prepare_compressed();
            select_indices();
        }
        const auto attend = [&](const RequestRows &part) {
            const auto &schedule = batch.grouped_verify_mla && part.first != 0
                                     ? batch.verify_tail_schedules.at(part.first / batch.verify_mla_tile - 1)[flashmla_schedule_index(ratio_)]
                                 : ratio_ == 4 && batch.reuse_c4_flashmla_schedule && !batch.packed_c4_flashmla
                                     ? batch.c4_flashmla_schedules.at(part.first)
                                     : batch.flashmla_schedules[flashmla_schedule_index(ratio_)];
            return sparse_mla(rt, part.slice(q), cache, part.slice(batch.swa_indices),
                              part.slice(batch.swa_lengths), sink_, part.slice(indices),
                              part.slice(lengths), 1.0 / std::sqrt(double(kV4HeadDim)), schedule,
                              batch.first_prefill_page, batch.prefill_pages);
        };
        Tensor packed_attention;
        std::vector<std::pair<size_t, Tensor>> prefill_attention_parts;
        // The optional independent FlashMLA schedules preserve a separate split per query.
        const bool packable_decode_mla = q->dtype() == DataType::kBFloat16 && heads_ == 8 && tp_size_ == 8 && (ratio_ == 0 || ratio_ == 128);
        const auto *prefill_mla_reference = std::getenv("INFINILM_DSV4_PREFILL_MLA_REFERENCE");
        const std::string_view prefill_mla_mode = prefill_mla_reference ? prefill_mla_reference : "";
        const bool packed_prefill_reference = !packed_int4_ && !rt.isGraphRecording() && !batch.packed_decode && q->dtype() == DataType::kBFloat16 && heads_ == 8 && tp_size_ == 8 && batch.query_offsets.size() > 2 && rows <= 8192 && (prefill_mla_mode == "all" || (prefill_mla_mode == "swa" && ratio_ == 0));
        if (packed_int4_ || (batch.grouped_verify_mla && rows <= batch.verify_mla_tile)) {
            packed_attention = attend({0, rows});
        } else if (batch.grouped_verify_mla) {
            // Keep every query's own sparse indices, lengths and output row.
            std::vector<size_t> groups;
            for (size_t first = 0; first < rows; first += batch.verify_mla_tile) {
                groups.push_back(first);
            }
            groups.push_back(rows);
            packed_attention = project_requests(rt, groups, attend);
        } else if (packed_prefill_reference || batch.fresh_short_pack || (packable_decode_mla && (batch.packed_decode_mla || batch.packed_all_flashmla)) || (ratio_ == 4 && batch.packed_c4_flashmla)) {
            packed_attention = attend({0, rows});
        } else if (!rt.isGraphRecording()
                   && !batch.packed_decode && q->dtype() == DataType::kBFloat16 && heads_ == 8 && tp_size_ == 8
                   && batch.query_offsets.size() > 2) {
            // Prefer the wide Hygon kernel once enough prefill rows can share the launch.
            const size_t min_request_rows = env_enabled("INFINILM_DSV4_PACK_MEDIUM_PREFILL_MLA") ? 1024 : 4096;
            constexpr size_t min_group_rows = 4096;
            constexpr size_t max_group_rows = 32768;
            const auto *setting = std::getenv("INFINILM_DSV4_PACKED_PREFILL_MLA");
            if (!setting || std::string_view(setting) != "0") {
                bool long_requests = true;
                for_each_request(batch.query_offsets, [&](const RequestRows &part) {
                    long_requests = long_requests && part.count >= min_request_rows;
                });
                if (long_requests && rows >= min_group_rows && rows <= max_group_rows) {
                    packed_attention = attend({0, rows});
                } else if (env_enabled("INFINILM_DSV4_PACKED_RAGGED_PREFILL_MLA")) {
                    std::vector<RequestRows> group;
                    size_t group_rows = 0;
                    const auto submit_group = [&] {
                        if (group.size() >= 2 && group_rows >= min_group_rows) {
                            const auto &first = group.front();
                            const auto &last = group.back();
                            Tensor attended;
                            if (last.first + last.count - first.first == group_rows) {
                                attended = attend({first.first, group_rows});
                            } else {
                                const auto pack = [&](const Tensor &input) -> Tensor {
                                    if (!input) {
                                        return {};
                                    }
                                    auto shape = input->shape();
                                    shape[0] = group_rows;
                                    auto packed = Tensor::empty(rt, shape, input->dtype());
                                    size_t offset = 0;
                                    for (const auto &part : group) {
                                        const RequestRows target{offset, part.count};
                                        target.slice(packed)->copy_from(rt, part.slice(input));
                                        offset += part.count;
                                    }
                                    return packed;
                                };
                                attended = sparse_mla(rt, pack(q), cache, pack(batch.swa_indices),
                                                      pack(batch.swa_lengths), sink_, pack(indices),
                                                      pack(lengths), 1.0 / std::sqrt(double(kV4HeadDim)), {},
                                                      batch.first_prefill_page, batch.prefill_pages);
                            }
                            // Keep request order for RoPE and the shape-sensitive wo_a.
                            size_t offset = 0;
                            for (const auto &part : group) {
                                const RequestRows source{offset, part.count};
                                prefill_attention_parts.emplace_back(part.first, source.slice(attended));
                                offset += part.count;
                            }
                        }
                        group.clear();
                        group_rows = 0;
                    };
                    for_each_request(batch.query_offsets, [&](const RequestRows &part) {
                        if (part.count < min_request_rows || part.count > max_group_rows) {
                            return;
                        }
                        if (group_rows + part.count > max_group_rows) {
                            submit_group();
                        }
                        group.push_back(part);
                        group_rows += part.count;
                    });
                    submit_group();
                }
            }
        }
        std::array<Tensor, 8> partial_attention{};
        if (batch.partial_decode_mla_rows && packable_decode_mla) {
            const auto mask = batch.partial_decode_mla_rows;
            for (size_t first = 0; first < rows;) {
                if (!(mask & (1u << first))) {
                    ++first;
                    continue;
                }
                size_t end = first + 1;
                while (end < rows && (mask & (1u << end))) {
                    ++end;
                }
                auto grouped = attend({first, end - first});
                for (size_t row = first; row < end; ++row) {
                    partial_attention[row] = grouped->narrow({{0, row - first, 1}});
                }
                first = end;
            }
        }
        const auto attend_request = [&](const RequestRows &part) {
            if (packed_attention) {
                return part.slice(packed_attention);
            }
            if (batch.partial_decode_mla_rows && partial_attention[part.first]) {
                return partial_attention[part.first];
            }
            return attend(part);
        };
        Tensor local;
        if (batch.batch_decode_wo_a && heads_ == 8 && tp_size_ == 8) {
            auto attended = packed_attention ? packed_attention
                                             : project_requests(rt, batch.query_offsets, attend_request);
            auto flat = attended->view({rows, heads_ * kV4HeadDim});
            if (oa_nn_ && flat->is_contiguous() && flat->dtype() == DataType::kBFloat16) {
                auto a = Tensor::empty(rt, flat->shape(), DataType::kInt8);
                auto scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
                local = Tensor::empty(rt, {rows, 1024}, DataType::kBFloat16);
#ifdef INFINI_OPS_BASE_INVERSE_ROPE_QUANT_INFINILM_H_
                using RotateQuant = infini::ops::InverseRopeQuantInfinilm;
                if (packed_int4_ && rt.isGraphRecording() && rows > 0 && rows <= 256
                    && execution::has_implementation<RotateQuant>(rt.device().type())) {
                    submit<RotateQuant>(rt, attended, batch.position, frequencies, a, scale);
                    if (tp_rank_ == 0 && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                        static thread_local bool seen[257]{};
                        if (!seen[rows]) {
                            seen[rows] = true;
                            std::fprintf(stderr, "DSV4_INVERSE_ROPE_QUANT rows=%zu\n", static_cast<size_t>(rows));
                        }
                    }
                } else
#endif
                {
                    apply_rotary_tail(rt, attended, batch.position, frequencies, true);
                    submit<infini::ops::PerChannelQuantI8>(rt, flat, a, scale);
                }
                submit<infini::ops::I8Gemm>(rt, local, a, scale, oa_nn_,
                                            wo_a_->get_parameter_ref("weight_scale").tensor(), std::optional<Tensor>{});
            } else {
                apply_rotary_tail(rt, attended, batch.position, frequencies, true);
                local = wo_a_->forward(rt, flat);
            }
        } else if (batch.direct_decode_wo_a && tp_size_ == 8 && heads_ == 8
                   && wo_a_->weight()->dtype() == DataType::kBFloat16 && wo_a_->weight()->size(0) == 1024) {
            const auto weight = wo_a_->weight()->contiguous(rt);
            local = Tensor::empty(rt, {rows, weight->size(0)}, weight->dtype());
            // Keep request-local rotary execution in mixed-position batches.
            const bool packed_rope = packed_attention && batch.uniform_decode_positions;
            if (packed_rope) {
                apply_rotary_tail(rt, packed_attention, batch.position, frequencies, true);
            }
            // Keep the individual BLAS calls. Changing the batch count can
            // change the accumulation even while each logical GEMM remains M=1.
            for_each_request(batch.query_offsets, [&](const RequestRows &part) {
                auto attended = attend_request(part);
                if (!packed_rope) {
                    apply_rotary_tail(rt, attended, part.slice(batch.position), frequencies, true);
                }
                auto flattened = attended->view({part.count, heads_ * kV4HeadDim});
                layers::linear::dense_projection(rt, flattened, weight, std::nullopt, wo_a_->alpha(),
                                                 std::nullopt, false, part.slice(local));
            });
        } else {
            auto prefill = prefill_attention_parts.begin();
            local = project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
                auto attended = prefill != prefill_attention_parts.end() && prefill->first == part.first
                                  ? (prefill++)->second
                                  : attend_request(part);
                apply_rotary_tail(rt, attended, part.slice(batch.position), frequencies, true);
                auto flattened = attended->view({part.count, heads_ * kV4HeadDim});
                return wo_a_->forward(rt, flattened);
            });
        }
        Tensor contribution;
        const bool widen_wo_b = batch.widen_wo_b_prefill && !rt.isGraphRecording() && rows >= 1024;
        if ((widen_wo_b || batch.native_attention_matrix) && local->dtype() == DataType::kBFloat16 && local->is_contiguous() && local->size(1) == 1024 && wo_b_->weight()->size(0) == 4096 && wo_b_->alpha() == 1.0f && !wo_b_->has_bias() && wo_b_->weight()->dtype() == DataType::kInt8 && wo_b_->weight()->size(1) == 1024) {
            auto input_i8 = Tensor::empty(rt, local->shape(), DataType::kInt8);
            auto scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
            contribution = Tensor::empty(rt, {rows, 4096},
                                         widen_wo_b ? DataType::kFloat32 : DataType::kBFloat16);
            const auto weight = wo_b_->weight()->permute({1, 0});
            const auto weight_scale = wo_b_->get_parameter_ref("weight_scale").tensor();
            using Op = infini::ops::I8Gemm;
            infini::ops::DeepseekV4WoBFloatConfig prefill_config;
            infini::ops::DeepseekV4WqBMatrixConfig decode_config;
            auto &config = widen_wo_b ? static_cast<infini::ops::Config &>(prefill_config)
                                      : static_cast<infini::ops::Config &>(decode_config);
            config.set_implementation_index(Op::DefaultConfig(rt.device().type()).implementation_index());
            submit<infini::ops::PerChannelQuantI8>(rt, local, input_i8, scale);
            // WQ_B and WO_B use the same 1024x4096 matrix kernel. Coalesce
            // only whole 16-row tiles to preserve the tail scaling policy.
            const bool wide_wo = batch.tile_verify_projections && !widen_wo_b
                              && (rows == 32 || rows == 48) && env_enabled("IND03_QKV_WIDE")
                              && env_enabled("IND03_WOB48");
            const size_t tile_rows = batch.tile_verify_projections && !widen_wo_b && !wide_wo ? 16 : rows;
            for (size_t first = 0; first < rows; first += tile_rows) {
                const RequestRows part{first, std::min(tile_rows, rows - first)};
                execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config,
                                      part.slice(contribution), part.slice(input_i8), part.slice(scale),
                                      weight, weight_scale, std::optional<Tensor>{});
            }
            if (widen_wo_b) {
                if (!rt.isGraphRecording() && batch.fresh_short_pack && contribution->size(0) == 2048 && (env_enabled("IND03_ATTN_RN") || env_enabled("IND03_ATTN_BF16"))) {
                    return prefill_sum(rt, packed_int4_, contribution, comm_, env_enabled("IND03_ATTN_BF16"));
                }
                if (batch.scatter_attn_prefill) {
                    return scatter_gather_attn_prefill(rt, contribution, comm_, batch.query_offsets);
                }
                return reduce_tp_rounded(rt, contribution, DataType::kBFloat16, comm_, batch.query_offsets,
                                         batch.fresh_short_reduce || batch.packed_decode_collectives || batch.packed_collectives);
            }
        } else {
            contribution = static_cast<const nn::BaseLinear &>(*wo_b_).forward(rt, local);
        }
        if (batch.sequence_parallel) {
            return scatter_prefill_rows(rt, contribution, comm_, batch.stream_ordered_sp);
        }
        if (!rt.isGraphRecording() && batch.fresh_short_pack && contribution->size(0) == 2048 && (env_enabled("IND03_ATTN_RN") || env_enabled("IND03_ATTN_BF16"))) {
            return prefill_sum(rt, packed_int4_, contribution, comm_, env_enabled("IND03_ATTN_BF16"));
        }
        if (batch.scatter_attn_prefill && !rt.isGraphRecording()) {
            return scatter_gather_attn_prefill(rt, cast(rt, contribution, DataType::kFloat32),
                                               comm_, batch.query_offsets);
        }
        return reduce_tp(rt, packed_int4_, contribution, comm_, batch.query_offsets,
                         batch.fresh_short_reduce || batch.packed_decode_collectives || batch.packed_collectives);
    }

private:
    Tensor index_balanced(Runtime &rt, const Tensor &x, const Tensor &q_lora, const Tensor &key,
                          const BatchMetadata &batch, const Tensor &cache,
                          const Tensor &frequencies) const {
        constexpr auto top = C4SequentialIndex::kMaxCandidates;
        const auto &plan = *batch.c4_score_plan;
        const auto &spans = plan.scored[tp_rank_];
        const auto count = plan.row_counts[tp_rank_];
        auto output = Tensor::empty(rt, {x->size(0), top}, DataType::kInt32);
        const auto empty_key = key->narrow({{0, 0, 0}});
        const auto empty_slots = batch.c4_slots->narrow({{0, 0, 0}});

        for (size_t i = 0; i < plan.sequential.size(); ++i) {
            const auto &span = plan.sequential[i];
            submit<C4SequentialIndex>(rt, i == 0 ? key : empty_key,
                                      i == 0 ? batch.c4_slots : empty_slots, span.slice(batch.page_table),
                                      span.slice(batch.c4_lengths), cache, span.slice(output));
        }

        const auto pack = [&](const Tensor &tensor, size_t origin = 0) {
            auto shape = tensor->shape();
            shape[0] = count;
            auto packed = Tensor::empty(rt, shape, tensor->dtype());
            size_t first = 0;
            for (const auto &span : spans) {
                const RequestRows source{span.first - origin, span.count};
                packed->narrow({{0, first, span.count}})->copy_from(rt, source.slice(tensor));
                first += span.count;
            }
            return packed;
        };
        // Match the unsharded single-request W8A8 projection geometry.
        // The plan indexes absolute rows; the projection starts at the scored suffix.
        const auto origin = batch.c4_query_begin;
        const bool project_local = origin == 0 && env_enabled("INFINILM_DSV4_C4_PROJECT_LOCAL");
        auto query_input = project_local ? pack(q_lora)
                                         : RequestRows{origin, q_lora->size(0) - origin}.slice(q_lora);
        auto projected = index_query_->forward(rt, query_input);
        auto query = (project_local ? projected : pack(projected, origin))->view({count, index_heads_, 128});
        auto positions = pack(batch.position);
        apply_rotary_tail(rt, query, positions, frequencies);
        auto weights = project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
            auto input = part.slice(x);
            return index_weights_->forward(rt, input);
        });
        auto local = Tensor::empty(rt, {plan.gathered_rows, top}, DataType::kInt32);
        submit<infini::ops::C4IndexInfinilm>(rt, empty_key, empty_slots, query, pack(weights),
                                             pack(batch.page_table), pack(batch.c4_lengths), cache, local->narrow({{0, 0, count}}));
        if (count < plan.gathered_rows) {
            auto padding = local->narrow({{0, count, plan.gathered_rows - count}});
            rt.setDeviceMemoryAsync(padding->data(), 0, padding->nbytes(), rt.stream());
        }

        auto gathered = Tensor::empty(rt, {C4ScorePlan::ranks * plan.gathered_rows, top}, DataType::kInt32);
        engine::distributed::allgather_(rt, gathered, local, comm_);
        for (size_t rank = 0; rank < C4ScorePlan::ranks; ++rank) {
            size_t first = rank * plan.gathered_rows;
            for (const auto &span : plan.scored[rank]) {
                span.slice(output)->copy_from(rt, gathered->narrow({{0, first, span.count}}));
                first += span.count;
            }
        }
        return output;
    }

    Tensor index_sharded(Runtime &rt, const Tensor &x, const Tensor &q_lora, const Tensor &key,
                         const BatchMetadata &batch, const Tensor &cache,
                         const Tensor &frequencies) const {
        constexpr auto top = C4SequentialIndex::kMaxCandidates;
        const auto rows = x->size(0);
        const auto prefix_rows = batch.c4_query_begin;
        const auto scored_rows = rows - prefix_rows;
        const auto shard_rows = (scored_rows + tp_size_ - 1) / tp_size_;
        const auto shard_offset = tp_rank_ * shard_rows;
        const auto first = prefix_rows + shard_offset;
        const auto count = std::min(shard_rows, rows - first);
        const auto take = [](const Tensor &tensor, size_t begin, size_t count) {
            return tensor->narrow({{0, begin, count}});
        };

        const auto gathered_rows = tp_size_ * shard_rows;
        auto gathered = Tensor::empty(rt, {prefix_rows + gathered_rows, top}, DataType::kInt32);
        // The sequential provider writes all keys and can emit the existing
        // common prefix. For packed requests the gathered rows cover it all.
        const auto write_rows = std::max<size_t>(prefix_rows, 1);
        submit<C4SequentialIndex>(rt, key, batch.c4_slots, take(batch.page_table, 0, write_rows),
                                  take(batch.c4_lengths, 0, write_rows), cache,
                                  take(gathered, 0, write_rows));

        const bool multi_request = batch.query_offsets.size() > 2;
        // A fresh single-request prefill uses W8A8 with rowwise scales.
        // Only the scored suffix is divided among the ranks. Project that
        // rank's contiguous slice, keeping the full cache and the separate
        // BF16 head-weight projection in their original request geometry.
        const auto &weight = index_query_->weight();
        const bool local_int8 = packed_int4_ && !multi_request && count >= 128
                             && rt.device().type() == infini::rt::Device::Type::kIluvatar
                             && q_lora->dtype() == DataType::kBFloat16 && q_lora->is_contiguous()
                             && weight->dtype() == DataType::kInt8 && !index_query_->has_bias()
                             && index_query_->alpha() == 1.f;
        const bool project_full = packed_int4_ ? !local_int8
                                              : (multi_request && !env_enabled("INFINILM_DSV4_C4_PROJECT_LOCAL"));
        if (local_int8 && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
            static thread_local bool logged = false;
            if (!logged) {
                logged = true;
                std::fprintf(stderr, "DSV4_LOCAL_INDEX rank=%zu full=%zu first=%zu count=%zu\n",
                             tp_rank_, rows, first, count);
            }
        }
        auto query_input = project_full ? q_lora : take(q_lora, first, count);
        auto projected = index_query_->forward(rt, query_input);
        auto query = (project_full ? take(projected, first, count) : projected)
                         ->view({count, index_heads_, 128});
        apply_rotary_tail(rt, query, take(batch.position, first, count), frequencies);
        auto weights = project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
            auto input = part.slice(x);
            return index_weights_->forward(rt, input);
        });
        auto local = Tensor::empty(rt, {shard_rows, top}, DataType::kInt32);
        submit<infini::ops::C4IndexInfinilm>(
            rt, take(key, 0, 0), take(batch.c4_slots, 0, 0), query, take(weights, first, count),
            take(batch.page_table, first, count), take(batch.c4_lengths, first, count), cache,
            take(local, 0, count));
        if (count < shard_rows) {
            // The collective needs equal counts. Padding never reaches the attention op.
            auto padding = take(local, count, shard_rows - count);
            rt.setDeviceMemoryAsync(padding->data(), 0, padding->nbytes(), rt.stream());
        }
        engine::distributed::allgather_(rt, take(gathered, prefix_rows, gathered_rows),
                                        local, comm_);
        return take(gathered, 0, rows);
    }

    infinicclComm_t comm_;
    size_t ratio_, heads_, index_heads_;
    size_t tp_rank_, tp_size_;
    double eps_;
    Tensor sink_, q_ones_, kv_norm_fp32_;
    std::shared_ptr<Linear> wq_a_, wkv_, index_query_, index_weights_;
    Tensor joined_qkv_weight_, joined_qkv_scale_, joined_compressor_;
    Tensor oa_nn_;
    std::shared_ptr<ColumnLinear> wq_b_, wo_a_;
    std::shared_ptr<RowLinear> wo_b_;
    std::shared_ptr<RMSNorm> q_norm_, kv_norm_;
    std::shared_ptr<Compressor> compressor_, index_compressor_;
};

RoutedExperts make_shared_expert_route(Runtime &rt, size_t rows) {
    auto weights = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
    auto indices = Tensor::empty(rt, {rows, 1}, DataType::kInt64);
    submit<infini::ops::Fill>(rt, weights, 1.0, weights);
    submit<infini::ops::Fill>(rt, indices, 0.0, indices);
    return {std::move(weights), std::move(indices)};
}

class FeedForward final : public weights::ModelWeights {
    const bool packed_int4_;

public:
    FeedForward(Runtime &rt, const V4Config &c, const Rank &rank, size_t layer)
        : packed_int4_(c.packed_int4), tp_rank_(rank.tp_rank), topk_(c.topk), scale_(c.route_scale), limit_(c.swiglu_limit), comm_(rank.comm) {
        const auto bf = DataType::kBFloat16;
        gate_ = bind_child("gate", std::make_shared<Linear>(rt, c.hidden, c.experts, false, bf, DataType::kFloat32));
        if (layer < c.hash_layers) {
            hash_ = bind_weight("gate.tid2eid", Weight(rt, {c.vocab, c.topk}, DataType::kInt64));
        } else {
            bias_ = bind_weight("gate.bias", Weight(rt, {c.experts}, DataType::kFloat32));
        }
        experts_ = bind_child("experts", std::make_shared<W8A8ExpertWeights>(
                                             rt, c.experts, c.hidden, c.intermediate, rank.tp_rank, rank.tp_size, false, c.packed_int4));
        shared_one_ = Tensor::empty(rt, {1, 1}, DataType::kFloat32);
        shared_zero_ = Tensor::empty(rt, {1, 1}, DataType::kInt64);
        const float one = 1.f;
        const int64_t zero = 0;
        rt.memcpyH2D(shared_one_->data(), &one, sizeof(one), false);
        rt.memcpyH2D(shared_zero_->data(), &zero, sizeof(zero), false);
        const bool packed_shared_rows = packed_shared_constants_enabled()
                                     && (c.classic_mtp_target || (c.is_mtp && (env_enabled("INFINILM_MTP_K1_GRAPH_SEED") || env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED"))));
        if (packed_shared_rows || (c.is_mtp && k3_draft_seed_enabled())) {
            const Shape shape{kPackedSharedExpertRows, 1};
            std::array<float, kPackedSharedExpertRows> ones;
            ones.fill(1.f);
            const std::array<int64_t, kPackedSharedExpertRows> zeros{};
            packed_shared_ones_ = Tensor::empty(rt, shape, DataType::kFloat32);
            packed_shared_zeros_ = Tensor::empty(rt, shape, DataType::kInt64);
            rt.memcpyH2D(packed_shared_ones_->data(), ones.data(), sizeof(ones), false);
            rt.memcpyH2D(packed_shared_zeros_->data(), zeros.data(), sizeof(zeros), false);
        }
        shared_ = bind_child("shared_experts", std::make_shared<W8A8ExpertWeights>(
                                                   rt, 1, c.hidden, c.intermediate, rank.tp_rank, rank.tp_size, true, c.packed_int4));
    }

    using Pack = infini::ops::PackExpertsInfinilm;
    std::unique_ptr<infini::ops::Operator<Pack>> pack_;

    void process_weights_after_loading(Runtime &rt, bool) override {
        if (packed_int4_ || pack_ || !env_enabled("IND03_FULL_ROUTED") || topk_ != 6 || std::getenv("IND03_DISABLE_PACK16") || Pack::active_implementation_indices(rt.device().type()).empty()) {
            return;
        }
        const auto gate = experts_->gate_up(), down = experts_->down();
        if (gate->shape() != Shape{256, 512, 4096} || down->shape() != Shape{256, 4096, 256}
            || gate->dtype() != DataType::kInt8 || down->dtype() != DataType::kInt8
            || !gate->is_contiguous() || !down->is_contiguous()) {
            return;
        }
        rt.assertOwnerThread();
        infini::rt::DeviceGuard guard{rt.device().type(), rt.device().index(), true};
        auto gate_view = execution::detail::view(gate);
        auto down_view = execution::detail::view(down);
        auto op = Pack::Make(Pack::DefaultConfig(rt.device().type()), gate_view, down_view);
        auto scratch = rt.allocateMemory(op->workspace_size_in_bytes());
        infini::ops::Handle handle;
        handle.set_stream(rt.stream());
        handle.set_workspace(scratch->data());
        handle.set_workspace_size_in_bytes(scratch->size());
        (*op)(handle, gate_view, down_view);
        pack_ = std::move(op);
    }

    Tensor forward(Runtime &rt, Tensor x, const Tensor &tokens, const BatchMetadata &batch) const {
        if (batch.sequence_parallel) {
#if defined(INFINI_OPS_BASE_ENCODE_EXPERT_ROWS_INFINILM_H_) && defined(INFINI_OPS_BASE_DECODE_EXPERT_ROUTES_INFINILM_H_)
            using Encode = infini::ops::EncodeExpertRowsInfinilm;
            using Decode = infini::ops::DecodeExpertRoutesInfinilm;
            const size_t local = x->size(0), rows = local * kV4TensorParallelSize;
            // Keep the router on BF16 input. Each rank owns whole rows and
            // can prepare both expert activations before the collectives.
            if (packed_int4_ && !rt.isGraphRecording() && topk_ == 6
                && rt.device().type() == infini::rt::Device::Type::kIluvatar
                && rows >= 1024 && rows <= 4096 && batch.query_offsets.size() == 2
                && tokens->numel() == rows && tokens->is_contiguous()
                && x->dtype() == DataType::kBFloat16 && x->is_contiguous()
                && x->size(1) == 4096 && !env_enabled("INFINILM_DSV4_DISABLE_MOE_FOLD")
                && execution::has_implementation<Encode>(rt.device().type())
                && execution::has_implementation<Decode>(rt.device().type())) {
                const auto logits = gate_->forward(rt, x);
                using Opt = std::optional<Tensor>;
                const Shape shape{local, topk_};
                auto weights = Tensor::empty(rt, shape, DataType::kFloat32);
                auto indices = Tensor::empty(rt, shape, DataType::kInt64);
                Opt ids;
                if (hash_) {
                    ids = RequestRows{tp_rank_ * local, local}.slice(tokens->view({rows}));
                }
                submit<infini::ops::RouteInfinilm>(rt, logits, bias_ ? Opt{bias_} : Opt{},
                                                   ids, hash_ ? Opt{hash_} : Opt{}, 1.0, weights, indices);
                auto encoded = Tensor::empty(rt, {local, Encode::kRowBytes}, DataType::kUInt8);
                submit<Encode>(rt, x, weights, indices, encoded);
                auto gathered = gather_prefill_rows(rt, encoded, comm_, batch.stream_ordered_sp);
                RoutedExperts routed{Tensor::empty(rt, {rows, topk_}, DataType::kFloat32),
                                     Tensor::empty(rt, {rows, topk_}, DataType::kInt64)};
                submit<Decode>(rt, gathered, routed.weights, routed.indices);
                auto shared = run_routed_experts(rt, gathered, make_shared_expert_route(rt, rows),
                                                 *shared_, limit_, std::nullopt, 0, true);
                auto sum = run_routed_experts(rt, gathered, routed, *experts_, limit_, scale_, 0, false, shared);
                if (env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                    static thread_local bool seen[2]{};
                    if (!seen[bool(hash_)]) {
                        seen[bool(hash_)] = true;
                        std::fprintf(stderr, "DSV4_EXPERT_EXCHANGE rank=%zu rows=%zu bytes=%zu hash=%d\n",
                                     tp_rank_, rows, gathered->nbytes(), int(bool(hash_)));
                    }
                }
                return scatter_prefill_rows(rt, sum, comm_, batch.stream_ordered_sp);
            }
#endif
            x = gather_prefill_rows(rt, x, comm_, batch.stream_ordered_sp);
        }
        auto shared_route = batch.shared_expert_route                        ? *batch.shared_expert_route
                          : batch.packed_shared_constants || x->size(0) == 1 ? RoutedExperts{shared_one_, shared_zero_}
                                                                             : make_shared_expert_route(rt, x->size(0));
        if (batch.packed_shared_constants) {
            const auto rows = x->size(0);
            // The shared expert always consumes weight 1 and expert ID 0.
            auto ones = packed_shared_ones_->narrow({{0, 0, rows}});
            auto zero = packed_shared_zeros_->narrow({{0, 0, rows}});
            shared_route = {std::move(ones), std::move(zero)};
        }
        Tensor shared, routed;
        const bool fold = packed_int4_ && !env_enabled("INFINILM_DSV4_DISABLE_MOE_FOLD");
        // While the primary stream computes the shared contribution, the
        // auxiliary stream can select experts. Join before grouped GEMM so
        // its epilogue can still add the shared result in-place.
        const bool parallel = fold && rt.isGraphRecording() && batch.packed_moe_gate
                           && env_enabled("INFINILM_DSV4_OVERLAP_SHARED");
        // A late join lets sorting, input expansion and the grouped up
        // projection issue independently of the shared expert. Keep separate
        // BF16 partials until both branches finish. The subsequent TP sum
        // sees exactly the same locally rounded sum as the fused epilogue.
        const bool late_join = parallel && env_enabled("INFINILM_DSV4_PARALLEL_EXPERTS");
        RoutedExperts route;
        auto select_experts = [&] {
#ifdef INFINI_OPS_BASE_ROUTE_GATE_INFINILM_H_
            // Preserve the hash-based layers and the regular projection when
            // split-K or graph capture is disabled.
            if (packed_int4_ && rt.isGraphRecording() && batch.packed_moe_gate && !hash_ && bias_
                && topk_ == 6 && x->ndim() == 2 && x->size(0) && x->size(0) <= 64 && x->size(1) == 4096
                && x->is_contiguous() && x->dtype() == DataType::kBFloat16
                && gate_->weight()->shape() == Shape{256, 4096} && gate_->weight()->is_contiguous()
                && gate_->weight()->dtype() == x->dtype() && bias_->dtype() == DataType::kFloat32
                && bias_->is_contiguous() && rt.device().type() == infini::rt::Device::Type::kIluvatar
                && env_enabled("INFINIOPS_DSV4_SPLIT_GATE") && env_enabled("INFINILM_DSV4_ROUTE_GATE")
                && execution::has_implementation<infini::ops::RouteGateInfinilm>(rt.device().type())) {
                const Shape routes{x->size(0), topk_};
                route = {Tensor::empty(rt, routes, DataType::kFloat32),
                         Tensor::empty(rt, routes, DataType::kInt64)};
                submit<infini::ops::RouteGateInfinilm>(rt, x, gate_->weight(), bias_, route.weights, route.indices);
                if (env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                    static thread_local bool seen[65]{};
                    if (!seen[x->size(0)]) {
                        seen[x->size(0)] = true;
                        std::fprintf(stderr, "DSV4_ROUTE_GATE rows=%zu\n", static_cast<size_t>(x->size(0)));
                    }
                }
                return;
            }
#endif
            auto logits = batch.packed_moe_gate
                            ? gate_->forward(rt, x)
                            : project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
                                  auto input = part.slice(x);
                                  return gate_->forward(rt, input);
                              });
            using Opt = std::optional<Tensor>;
            const Shape routes{x->size(0), topk_};
            route = {Tensor::empty(rt, routes, DataType::kFloat32),
                     Tensor::empty(rt, routes, DataType::kInt64)};
            submit<infini::ops::RouteInfinilm>(rt, logits, bias_ ? Opt{bias_} : Opt{},
                                               hash_ ? Opt{tokens} : Opt{}, hash_ ? Opt{hash_} : Opt{}, 1.0, route.weights, route.indices);
        };
        auto compute_routed = [&] {
            routed = run_routed_experts(rt, x, route, *experts_, limit_, scale_,
                                        batch.tile_verify_routed_experts, false, fold && !late_join ? shared : Tensor{});
        };
        auto compute_shared = [&] {
            shared = run_routed_experts(rt, x, shared_route, *shared_, limit_, std::nullopt,
                                        batch.tile_verify_shared_expert, fold);
        };
        if (late_join) {
            rt.recordGraphParallelBranches(compute_shared, [&] {
                select_experts();
                compute_routed();
            });
        } else if (parallel) {
            rt.recordGraphParallelBranches(select_experts, compute_shared);
            compute_routed();
        } else if (fold) {
            compute_shared();
            select_experts();
            compute_routed();
        } else {
            select_experts();
            compute_routed();
            compute_shared();
        }
        auto sum = fold && !late_join ? routed : add(rt, routed, shared);
        if (batch.sequence_parallel) {
            return scatter_prefill_rows(rt, sum, comm_, batch.stream_ordered_sp);
        }
        if (!rt.isGraphRecording() && batch.fresh_short_pack && sum->size(0) == 2048 && (env_enabled("IND03_FFN_RN") || env_enabled("IND03_FFN_BF16"))) {
            return prefill_sum(rt, packed_int4_, sum, comm_, env_enabled("IND03_FFN_BF16"));
        }
        return reduce_tp(rt, packed_int4_, sum, comm_, batch.query_offsets,
                         batch.fresh_short_reduce || batch.packed_decode_collectives || batch.packed_collectives);
    }

private:
    size_t tp_rank_, topk_;
    double scale_, limit_;
    infinicclComm_t comm_;
    Tensor hash_, bias_, shared_one_, shared_zero_;
    Tensor packed_shared_ones_, packed_shared_zeros_;
    std::shared_ptr<Linear> gate_;
    std::shared_ptr<W8A8ExpertWeights> experts_, shared_;
};

HyperConnectionMix run_mhc(Runtime &rt, bool packed_int4_, const Tensor &x, const MixWeights &w,
                           double norm_eps, double mix_eps, size_t iterations,
                           const BatchMetadata &batch, size_t *packed_mhc_calls) {
    const auto rows = x->size(0), streams = x->size(1);
    HyperConnectionMix out{Tensor::empty(rt, {rows, x->size(2)}, x->dtype()),
                           Tensor::empty(rt, {rows, streams}, DataType::kFloat32),
                           Tensor::empty(rt, {rows, streams, streams}, DataType::kFloat32)};
    const auto submit_mix = [&](const Tensor &input, const Tensor &activation,
                                const Tensor &post, const Tensor &combination) {
        submit<infini::ops::MhcPreInfinilm>(
            rt, input, w.projection, w.scale, w.base, norm_eps, mix_eps,
            static_cast<int64_t>(iterations), activation, post, combination);
    };
    if (packed_int4_ && x->is_contiguous() && rows <= 65535) {
        submit_mix(x, out.activation, out.post, out.combination);
        return out;
    }
    if (batch.draft_span_mhc && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && streams == 4 && x->size(2) == 4096 && reinterpret_cast<uintptr_t>(x->data()) % 8 == 0 && reinterpret_cast<uintptr_t>(w.projection->data()) % 16 == 0) {
        if (!iterations) {
            // The head kernel handles each row in its own workgroup.
            submit_mix(x, out.activation, out.post, out.combination);
            return out;
        }
        const auto &off = batch.query_offsets;
        for (size_t i = 0; i + 1 < off.size();) {
            const bool q1 = off[i + 1] - off[i] == 1;
            size_t end = i + 1;
            while (end + 1 < off.size() && (off[end + 1] - off[end] == 1) == q1 && (!q1 || end - i < 8)) {
                ++end;
            }
            const RequestRows span{off[i], off[end] - off[i]};
            if (q1 && span.count > 1) {
                using Op = infini::ops::MhcPreInfinilm;
                infini::ops::MhcPreInfinilmSingleTokenBatchConfig config;
                config.set_implementation_index(Op::DefaultConfig(rt.device().type()).implementation_index());
                execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config,
                                      span.slice(x), w.projection, w.scale, w.base, norm_eps, mix_eps,
                                      static_cast<int64_t>(iterations), span.slice(out.activation),
                                      span.slice(out.post), span.slice(out.combination));
            } else {
                submit_mix(span.slice(x), span.slice(out.activation),
                           span.slice(out.post), span.slice(out.combination));
            }
            i = end;
        }
        return out;
    }
    if (batch.batched_decode_mhc_pre && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && rows >= 2 && rows <= 8 && streams == 4 && x->size(2) == 4096 && reinterpret_cast<uintptr_t>(x->data()) % 8 == 0 && reinterpret_cast<uintptr_t>(w.projection->data()) % 16 == 0) {
        if (iterations == 0) {
            // The head already applies its single-row reduction independently.
            submit_mix(x, out.activation, out.post, out.combination);
        } else {
            using Op = infini::ops::MhcPreInfinilm;
            infini::ops::MhcPreInfinilmSingleTokenBatchConfig config;
            config.set_implementation_index(Op::DefaultConfig(rt.device().type()).implementation_index());
            execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config,
                                  x, w.projection, w.scale, w.base, norm_eps, mix_eps,
                                  static_cast<int64_t>(iterations), out.activation, out.post, out.combination);
        }
        return out;
    }
    // The large prefill reference selects its MHC split over the entire token batch.
    if (!packed_int4_ && iterations > 0 && !batch.packed_decode && !rt.isGraphRecording() && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && rows >= 8192 && rows <= 65535 && streams == 4 && x->size(2) == 4096 && env_enabled("INFINIOPS_DSV4_MHC_WIDE_PREFILL_REFERENCE")) {
        submit_mix(x, out.activation, out.post, out.combination);
        return out;
    }
    if (iterations > 0 && batch.pack_mhc_prefill && !rt.isGraphRecording() && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && rows <= 65535 && streams == 4 && x->size(2) == 4096) {
        // Restrict every projection to the original 32-way split kernel.
        if (batch.fresh_short_pack && rows == 2048 && env_enabled("IND03_MHC_WHOLE")) {
            submit_mix(x, out.activation, out.post, out.combination);
            return out;
        }
        if (batch.fresh_short_pack && rows % 1024 == 0) {
            for (size_t offset = 0; offset < rows; offset += 1024) {
                const RequestRows part{offset, 1024};
                submit_mix(part.slice(x), part.slice(out.activation),
                           part.slice(out.post), part.slice(out.combination));
            }
            return out;
        }
        // Keep the original 32-way projection and occupancy for short requests.
        bool all_tiled = true;
        for_each_request(batch.query_offsets, [&](const RequestRows &part) {
            all_tiled = all_tiled && part.count > 1024;
        });
        if (all_tiled) {
            submit_mix(x, out.activation, out.post, out.combination);
            return out;
        }
    }
    // Each q2–q4 span uses the same Hygon per-row split reduction as the
    // combined batch. The separate q1 reduction is not eligible here.
    if (!packed_int4_ && batch.packed_mhc_pre && x->ndim() == 3 && x->dtype() == DataType::kBFloat16 && x->is_contiguous() && rows >= 6 && rows <= kMtpWideOwners * 4 && streams == 4 && x->size(2) == 4096) {
        submit_mix(x, out.activation, out.post, out.combination);
        if (packed_mhc_calls) {
            ++*packed_mhc_calls;
        }
        return out;
    }
    for_each_request(batch.query_offsets, [&](const RequestRows &part) {
        submit_mix(part.slice(x), part.slice(out.activation),
                   part.slice(out.post), part.slice(out.combination));
    });
    return out;
}

Tensor run_mhc_post(Runtime &rt, const Tensor &x, const Tensor &residual, const HyperConnectionMix &mix) {
    auto out = Tensor::empty(rt, residual->shape(), residual->dtype());
    submit<infini::ops::MhcPost>(rt, x, residual, mix.post, mix.combination, out);
    return out;
}

class Decoder final : public weights::ModelWeights {
    const bool packed_int4_;
    infinicclComm_t comm_;

public:
    Decoder(Runtime &rt, const V4Config &c, const Rank &rank, size_t layer)
        : packed_int4_(c.packed_int4), comm_(rank.comm), norm_eps_(c.rms_eps), mix_eps_(c.hc_eps), iterations_(c.iterations) {
        const size_t mix = (2 + c.streams) * c.streams;
        const auto fp = DataType::kFloat32;
        auto bind_mix = [&](const std::string &prefix) {
            return MixWeights{bind_weight(prefix + "_fn", Weight(rt, {mix, c.streams * c.hidden}, fp)),
                              bind_weight(prefix + "_scale", Weight(rt, {3}, fp)),
                              bind_weight(prefix + "_base", Weight(rt, {mix}, fp))};
        };
        attn_mix_ = bind_mix("hc_attn");
        ffn_mix_ = bind_mix("hc_ffn");
        attn_norm_ = bind_child("attn_norm", std::make_shared<RMSNorm>(rt, c.hidden, c.rms_eps, DataType::kBFloat16));
        ffn_norm_ = bind_child("ffn_norm", std::make_shared<RMSNorm>(rt, c.hidden, c.rms_eps, DataType::kBFloat16));
        attn_ = bind_child("attn", std::make_shared<Attention>(rt, c, rank, c.ratios.at(layer)));
        ffn_ = bind_child("ffn", std::make_shared<FeedForward>(rt, c, rank, layer));
    }

    Tensor forward(Runtime &rt, const Tensor &residual, const Tensor &tokens,
                   const BatchMetadata &batch, const LayerPagedCache &cache, const Tensor &frequencies,
                   size_t *packed_mhc_calls, bool cache_write_only) const {
        bool normalized_mix = false;
        Tensor mix_i8, mix_scale;
        auto prepare = [&](Sublayer branch, const Tensor &input) {
            const auto &weights = branch == Sublayer::Attention ? attn_mix_ : ffn_mix_;
#ifdef INFINI_OPS_BASE_MHC_PRE_NORM_INFINILM_H_
            // Only the graph path has a single contiguous batch of projections.
            // Keep the head, sequence-parallel prefill and cache-only path unchanged.
            const bool attention = branch == Sublayer::Attention;
            const auto &norm = attention ? attn_norm_ : ffn_norm_;
            const auto rows = input->size(0);
            normalized_mix = packed_int4_ && rt.isGraphRecording() && !cache_write_only
                             && !batch.sequence_parallel && !batch.vector_attention_rms
                             && rt.device().type() == infini::rt::Device::Type::kIluvatar
                             && rows >= 12 && rows <= 64 && iterations_ && input->ndim() == 3
                             && input->size(1) == 4 && input->size(2) == 4096 && input->is_contiguous()
                             && input->dtype() == DataType::kBFloat16 && norm->weight()->dtype() == input->dtype()
                             && norm->weight()->is_contiguous() && reinterpret_cast<uintptr_t>(input->data()) % 16 == 0
                             && reinterpret_cast<uintptr_t>(norm->weight()->data()) % 16 == 0
                             && env_enabled("INFINILM_DSV4_MHC_NORM")
                             && execution::has_implementation<infini::ops::MhcPreNormInfinilm>(rt.device().type());
            if (normalized_mix) {
                HyperConnectionMix out{Tensor::empty(rt, {rows, 4096}, input->dtype()),
                                       Tensor::empty(rt, {rows, 4}, DataType::kFloat32),
                                       Tensor::empty(rt, {rows, 4, 4}, DataType::kFloat32)};
                std::optional<Tensor> packed, scale;
                if (attention && batch.joined_decode_qkv && env_enabled("INFINILM_DSV4_INPUT_RMS_QUANT")) {
                    mix_i8 = Tensor::empty(rt, {rows, 4096}, DataType::kInt8);
                    mix_scale = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
                    packed = mix_i8;
                    scale = mix_scale;
                }
                submit<infini::ops::MhcPreNormInfinilm>(
                    rt, input, weights.projection, weights.scale, weights.base, norm_eps_, mix_eps_,
                    static_cast<int64_t>(iterations_), norm->weight(), static_cast<float>(norm->eps()),
                    out.activation, out.post, out.combination, packed, scale);
                if (env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                    static thread_local bool seen[65][2]{};
                    if (!seen[rows][attention]) {
                        seen[rows][attention] = true;
                        std::fprintf(stderr, "DSV4_MHC_NORM rows=%zu attention=%d quant=%d\n",
                                     static_cast<size_t>(rows), int(attention), int(packed.has_value()));
                    }
                }
                return out;
            }
#endif
            return mix(rt, input, weights, batch, packed_mhc_calls);
        };
        auto normalize = [&](const HyperConnectionMix &state) {
            return normalize_attention(rt, state.activation, batch.vector_attention_rms);
        };
        if (cache_write_only) {
            const auto state = prepare(Sublayer::Attention, residual);
            attn_->write_swa(rt, normalize(state), batch, cache, frequencies);
            return {};
        }
        return forward_decoder_layer(
            residual, prepare,
            [&](const HyperConnectionMix &state) {
                Tensor normalized, normalized_i8, normalized_scale;
                const auto &activation = state.activation;
                // Both graph branches consume the same rounded BF16 input. Prepare
                // its quantized representation in the normalization pass before
                // they diverge, and keep the compressor input in BF16.
                if (normalized_mix) {
                    normalized = activation;
                    normalized_i8 = std::move(mix_i8);
                    normalized_scale = std::move(mix_scale);
                } else if (packed_int4_ && rt.isGraphRecording()
                           && batch.joined_decode_qkv && !cache_write_only && !batch.vector_attention_rms
                    && activation->ndim() == 2 && activation->size(1) == 4096 && activation->is_contiguous()
                    && activation->dtype() == DataType::kBFloat16 && attn_norm_->weight()->dtype() == DataType::kBFloat16
                    && env_enabled("INFINILM_DSV4_INPUT_RMS_QUANT")) {
                    normalized = Tensor::empty(rt, activation->shape(), DataType::kBFloat16);
                    normalized_i8 = Tensor::empty(rt, activation->shape(), DataType::kInt8);
                    normalized_scale = Tensor::empty(rt, {activation->size(0), 1}, DataType::kFloat32);
                    submit<infini::ops::QLoraQuantInfinilm>(rt, activation, attn_norm_->weight(),
                                                            static_cast<float>(attn_norm_->eps()), normalized, normalized_i8, normalized_scale);
                } else {
                    normalized = normalize_attention(rt, activation, batch.vector_attention_rms);
                }
                if (batch.sequence_parallel) {
                    normalized = gather_prefill_rows(rt, normalized, comm_, batch.stream_ordered_sp);
                }
                return attn_->forward(rt, normalized, batch, cache, frequencies, normalized_i8, normalized_scale);
            },
            [&](const HyperConnectionMix &state) {
                auto normalized = normalized_mix ? state.activation : ffn_norm_->forward(rt, state.activation);
                return ffn_->forward(rt, normalized, tokens, batch);
            },
            [&](Sublayer, const Tensor &input, const HyperConnectionMix &state, const Tensor &output) {
                return run_mhc_post(rt, output, input, state);
            });
    }

private:
    Tensor normalize_attention(Runtime &rt, const Tensor &activation, bool vector_rms) const {
        if (!vector_rms || activation->dtype() != DataType::kBFloat16 || activation->ndim() != 2 || activation->size(1) != 4096) {
            return attn_norm_->forward(rt, activation);
        }
        using Op = infini::ops::RmsNorm;
        infini::ops::DeepseekV4AttentionRmsNormConfig config;
        config.set_implementation_index(Op::DefaultConfig(rt.device().type()).implementation_index());
        auto output = Tensor::empty(rt, activation->shape(), activation->dtype());
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, config,
                              activation, attn_norm_->weight(), float(attn_norm_->eps()), output);
        INFINILM_TRACE_OP(RMSNorm, output);
        return output;
    }

    HyperConnectionMix mix(Runtime &rt, const Tensor &x, const MixWeights &w,
                           const BatchMetadata &batch, size_t *packed_mhc_calls) const {
        return run_mhc(rt, packed_int4_, x, w, norm_eps_, mix_eps_, iterations_, batch, packed_mhc_calls);
    }
    double norm_eps_, mix_eps_;
    size_t iterations_;
    MixWeights attn_mix_, ffn_mix_;
    std::shared_ptr<RMSNorm> attn_norm_, ffn_norm_;
    std::shared_ptr<Attention> attn_;
    std::shared_ptr<FeedForward> ffn_;
};

class Backbone final : public weights::ModelWeights {
    const bool packed_int4_;
    infinicclComm_t comm_;
    size_t tp_rank_;

public:
    Backbone(Runtime &rt, const V4Config &c, const Rank &rank)
        : packed_int4_(c.packed_int4), comm_(rank.comm), tp_rank_(rank.tp_rank), hidden_(c.hidden), streams_(c.streams), rms_eps_(c.rms_eps), hc_eps_(c.hc_eps), is_mtp_(c.is_mtp) {
        embedding_ = bind_child("embed_tokens", std::make_shared<layers::Embedding>(
                                                    rt, c.vocab, c.hidden, std::nullopt, DataType::kBFloat16));
        norm_ = bind_child("norm", std::make_shared<RMSNorm>(rt, c.hidden, c.rms_eps, DataType::kBFloat16));
        if (is_mtp_) {
            enorm_ = bind_child("enorm", std::make_shared<RMSNorm>(rt, c.hidden, c.rms_eps, DataType::kBFloat16));
            hnorm_ = bind_child("hnorm", std::make_shared<RMSNorm>(rt, c.hidden, c.rms_eps, DataType::kBFloat16));
            e_proj_ = bind_child("e_proj", std::make_shared<Linear>(rt, c.hidden, c.hidden, c.quant, false, DataType::kBFloat16));
            h_proj_ = bind_child("h_proj", std::make_shared<Linear>(rt, c.hidden, c.hidden, c.quant, false, DataType::kBFloat16));
        }
        const auto fp = DataType::kFloat32;
        head_ = {bind_weight("hc_head_fn", Weight(rt, {c.streams, c.streams * c.hidden}, fp)),
                 bind_weight("hc_head_scale", Weight(rt, {1}, fp)),
                 bind_weight("hc_head_base", Weight(rt, {c.streams}, fp))};
        for (size_t i = 0; i < c.ratios.size(); ++i) {
            layers_.push_back(bind_child("layers." + std::to_string(i), std::make_shared<Decoder>(rt, c, rank, i)));
        }
    }

    std::pair<Tensor, Tensor> forward(Runtime &rt, Tensor tokens, const BatchMetadata &batch,
                                      const std::vector<LayerPagedCache> &caches,
                                      const Tensor &swa_rope, const Tensor &compressed_rope,
                                      const Tensor &target_hc, bool return_hc, bool cache_only = false,
                                      size_t *packed_mhc_calls = nullptr, bool eager_cache_write_only = false) const {
        const auto rows = tokens->numel();
        const bool fresh_write = cache_only && batch.fresh_swa_only && !return_hc
                              && is_mtp_ && layers_.size() == 1 && caches.size() == 1
                              && caches.front().compression_ratio == 0;
        const bool cache_write_only = fresh_write || eager_cache_write_only || (cache_only && batch.query_offsets.size() != 2);
        if (cache_write_only) {
            constexpr std::array<size_t, 2> eager_offsets{0, 1};
            constexpr std::array<size_t, 4> packed_offsets{0, 1, 2, 3};
            const auto &offsets = batch.query_offsets;
            const bool layout_ok = fresh_write
                                     ? offsets.size() >= 2 && offsets.size() <= kMtpWideOwners + 1 && offsets.front() == 0
                                           && offsets.back() == rows && (offsets.size() == 2 || env_enabled("IND03_DRAFT_PREFILL_PACK"))
                                 : eager_cache_write_only
                                     ? rows == 1 && std::equal(offsets.begin(), offsets.end(), eager_offsets.begin(), eager_offsets.end())
                                     : rows == 3 && std::equal(offsets.begin(), offsets.end(), packed_offsets.begin(), packed_offsets.end());
            if (!cache_only || !is_mtp_ || layers_.size() != 1 || caches.size() != 1 || caches.front().compression_ratio != 0 || !layout_ok) {
                throw std::invalid_argument("Classic NextN output-free repair requires one SWA layer and a supported q1 layout");
            }
        }
        const Shape hc_shape{rows, streams_, hidden_};
        if (is_mtp_ && (!target_hc || target_hc->shape() != hc_shape || target_hc->dtype() != DataType::kBFloat16 || target_hc->device() != rt.device())) {
            throw std::invalid_argument("Classic NextN requires rank-local BF16 Target HC [tokens,4,hidden]");
        }
        if (fresh_write && batch.query_offsets.size() > 2) {
            // One rank dispatch, one final synchronization. Keep E/H, MHC
            // and WKV projections at the original owner shapes, even for
            // uneven lengths. No attention, FFN, HC post-mix or head is read.
            for_each_request(batch.query_offsets, [&](const RequestRows &part) {
                BatchMetadata local{};
                local.query_offsets = {0, part.count};
                local.position = part.slice(batch.position);
                local.swa_slots = part.slice(batch.swa_slots);
                local.fresh_swa_only = true;
                forward(rt, part.slice(tokens), local, caches, swa_rope, compressed_rope,
                        part.slice(target_hc), false, true);
            });
            return {};
        }
        // A fresh NextN cache fill has no cross-row attention. Bound its
        // expanded 4-stream scratch without changing absolute positions or
        // slot mappings. Do not tile verification, repair or decode.
        constexpr size_t kDraftFillRows = 2048;
        if (fresh_write && rows > kDraftFillRows && !rt.isGraphRecording()
            && packed_int4_
            && env_enabled("INFINILM_DSV4_TILE_DRAFT_FILL")) {
            for (size_t first = 0; first < rows; first += kDraftFillRows) {
                const RequestRows part{first, std::min(kDraftFillRows, rows - first)};
                BatchMetadata local{};
                local.query_offsets = {0, part.count};
                local.position = part.slice(batch.position);
                local.swa_slots = part.slice(batch.swa_slots);
                local.fresh_swa_only = true;
                forward(rt, part.slice(tokens), local, caches, swa_rope, compressed_rope,
                        part.slice(target_hc), false, true);
            }
            return {};
        }
        auto embedded = embedding_->forward(rt, tokens)->view({rows, hidden_});
        const auto expand = [&](const Tensor &value) {
            return value->as_strided(hc_shape, {static_cast<runtime::Stride>(hidden_), 0, 1})->contiguous(rt);
        };
        Tensor residual;
        if (is_mtp_) {
            auto normalized_embedding = enorm_->forward(rt, embedded);
            auto e = e_proj_->forward(rt, normalized_embedding);
            // The caller completes the Target producer stream before dispatch.
            auto hc = Tensor::empty(rt, hc_shape, DataType::kBFloat16);
            hc->copy_from(rt, target_hc);
            auto normalized_hc = hnorm_->forward(rt, hc->view({rows * streams_, hidden_}));
            auto h = h_proj_->forward(rt, normalized_hc);
            residual = add(rt, h->view(hc_shape), expand(e));
        } else {
            residual = expand(embedded);
        }
        // A complete, equal shard per TP rank. Preserve the full request
        // metadata, route IDs, page positions and draft state contract.
        std::optional<BatchMetadata> sharded;
        if (packed_int4_ && !is_mtp_ && !rt.isGraphRecording() && !cache_only
            && !batch.widen_wo_b_prefill && !batch.scatter_attn_prefill
            && rows >= 1024 && rows % kV4TensorParallelSize == 0
            && rt.device().type() == infini::rt::Device::Type::kIluvatar
            && env_enabled("INFINILM_DSV4_BF16_TP")
            && env_enabled("INFINILM_DSV4_SEQUENCE_PARALLEL")) {
            const size_t count = rows / kV4TensorParallelSize;
            residual = RequestRows{tp_rank_ * count, count}.slice(residual);
            sharded.emplace(batch);
            sharded->sequence_parallel = true;
            sharded->stream_ordered_sp = env_enabled("INFINILM_DSV4_ORDERED_SP");
            if (tp_rank_ == 0 && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
                std::fprintf(stderr, "DSV4_PREFILL_SP rows=%zu local=%zu layers=%zu ordered=%d\n", rows, count, layers_.size(), int(sharded->stream_ordered_sp));
            }
        }
        residual = forward_decoder_layers(residual, layers_.size(), [&](size_t i, const Tensor &input) {
            return layers_[i]->forward(rt, input, tokens, sharded ? *sharded : batch, caches[i],
                                       caches[i].compression_ratio ? compressed_rope : swa_rope,
                                       packed_mhc_calls, cache_write_only);
        });
        if (cache_only) {
            return {};
        }
        if (sharded) {
            residual = gather_prefill_rows(rt, residual, comm_);
        }
        Tensor hc_output;
        if (return_hc) {
            hc_output = Tensor::empty(rt, hc_shape, DataType::kBFloat16);
            hc_output->copy_from(rt, residual);
        }
        auto normalized = norm_->forward(rt, run_mhc(
                                                 rt, packed_int4_, residual, head_, rms_eps_, hc_eps_, 0, batch, packed_mhc_calls)
                                                 .activation);
        return {std::move(normalized), std::move(hc_output)};
    }

private:
    size_t hidden_, streams_;
    double rms_eps_, hc_eps_;
    bool is_mtp_;
    MixWeights head_;
    std::shared_ptr<layers::Embedding> embedding_;
    std::shared_ptr<RMSNorm> norm_, enorm_, hnorm_;
    std::shared_ptr<Linear> e_proj_, h_proj_;
    std::vector<std::shared_ptr<Decoder>> layers_;
};

class DeepseekV4ForCausalLM final : public InfinilmModel {
public:
    DeepseekV4ForCausalLM(Runtime &rt, std::shared_ptr<ModelConfig> config, const Rank &rank,
                          backends::AttentionBackend backend, const layers::moe::EPConfig &ep)
        : cfg_(*config, rank), comm_(rank.comm), sampling_rank_(rank.tp_rank == 0), vocab_rank_(rank.tp_rank) {
        validate_runtime_construction(config, rt, rank);
        if (backend != backends::AttentionBackend::PAGED_ATTN || ep.backend != layers::moe::EPBackend::Disabled) {
            throw std::invalid_argument("DeepSeek V4 requires paged attention and TP expert placement");
        }
        if (cfg_.packed_int4) {
            rt.enableStreamScratchReuse();
        }
        model_config_ = std::move(config);
        const auto *reuse = std::getenv("INFINILM_MTP_REUSE_SNAPSHOT_BUFFER");
        reuse_snapshot_buffer_ = reuse && std::string_view(reuse) == "1";
        const auto *k1_seed = std::getenv("INFINILM_MTP_K1_GRAPH_SEED");
        k1_graph_seed_ = cfg_.is_mtp && k1_seed && std::string_view(k1_seed) == "1";
        packed_shared_constants_prepared_ = packed_shared_constants_enabled()
                                         && (cfg_.classic_mtp_target || k1_graph_seed_
                                             || (cfg_.is_mtp && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED")));
        draft_seed_constants_prepared_ = cfg_.is_mtp && k3_draft_seed_enabled();
        backbone_ = bind_child("model", std::make_shared<Backbone>(rt, cfg_, rank));
        head_ = bind_child("lm_head", std::make_shared<ColumnLinear>(
                                          rt, cfg_.hidden, cfg_.vocab, false, DataType::kBFloat16, rank.tp_rank, rank.tp_size));
    }

    Output forward(const Input &input, global_state::ForwardContext &ctx) const override {
        auto &rt = ctx.require_runtime();
        if (caches_.empty() || !input.input_ids || !*input.input_ids || rt.isGraphRecording()) {
            throw std::invalid_argument("DeepSeek V4 requires initialized paged cache and eager input preparation");
        }
        auto ids = (*input.input_ids)->view({(*input.input_ids)->numel()});
        // Successive large prefills can leave incompatible exact-size buffers
        // in the runtime pool. Single-token requests can retire without a
        // decode transition. Release unused storage when the next shape changes.
        if (packed_int4_ && ids->numel() >= 512
            && env_enabled("INFINILM_DSV4_TRIM_PREFILL")) {
            if (last_prefill_rows_ != 0 && last_prefill_rows_ != ids->numel()) {
                rt.syncStream();
                rt.trimMemory();
            }
            last_prefill_rows_ = ids->numel();
        }
        // Large prefill temporaries and pinned verify plans need not coexist.
        // Trim once on transition, never inside recording or a replay loop.
        if ((cfg_.classic_mtp_target || cfg_.is_mtp)
            && env_enabled("INFINILM_DSV4_TRIM_PREFILL")) {
            const bool bounded = env_enabled("INFINILM_DSV4_BOUND_MTP_PLANS");
            if (ids->numel() >= (bounded ? 3072u : 1024u)) {
                // Reclaim pinned graphs before the first large prefill of a new
                // batch. Subsequent chunks share the prefill workspace.
                if (bounded && !prefill_workspace_pending_) {
                    rt.syncStream();
                    mtp_decode_plans_ = {};
                    packed_mtp_decode_plans_ = {};
                    rt.trimMemory();
                }
                prefill_workspace_pending_ = true;
            } else if (prefill_workspace_pending_ && ctx.mtp_graph_barrier && !rt.isGraphRecording()) {
                rt.syncStream();
                rt.trimMemory();
                prefill_workspace_pending_ = false;
                last_prefill_rows_ = 0;
            }
        }
        PagedCacheWriteSet writes;
        auto batch = make_batch(rt, ids, packed_int4_, input, cfg_.classic_mtp_target, cfg_.is_mtp, ctx.model_decode_barrier != nullptr,
                                input.rollback_v4_cache ? &writes : nullptr,
                                target_pad_page_, ctx.mtp_graph_barrier ? target_pad_owners_ : 0, window_);
        if (ctx.model_decode_barrier && !batch.packed_decode && !cfg_.classic_mtp_target && !cfg_.is_mtp && !packed_int4_ && env_enabled("INFINILM_DSV4_RETIRE_DECODE")) {
            rt.syncStream();
            decode_plans_ = {};
        }
        if (!ctx.model_decode_barrier || cfg_.is_mtp) {
            batch.packed_decode_mla = false;
            batch.partial_decode_mla_rows = 0;
        }
        if (input.mtp_eager_packed_direct_commit) {
            if (!cfg_.classic_mtp_target || cfg_.is_mtp || input.target_hidden_states
                || !input.return_draft_hidden_states || !input.sample_all_positions
                || input.rollback_v4_cache || input.mtp_scratch_step || input.mtp_draft_cache_only
                || input.mtp_last_logits || input.mtp_graph_direct_commit || input.mtp_graph_draft_seed
                || ctx.model_decode_barrier || ctx.mtp_graph_barrier || ctx.mtp_snapshot_barrier
                || batch.query_offsets.size() != 4 || !short_verify_layout(batch.query_offsets, ids->numel())) {
                throw std::invalid_argument("Packed eager direct MTP requires complete three-owner Target queries");
            }
            const auto &modes = input.mtp_eager_target_modes;
            batch.packed_collectives = modes.packed_collectives;
            batch.packed_mhc_pre = modes.packed_mhc_pre;
            const auto table_width = batch.page_table->size(1);
            batch.short_c4_index = modes.short_c4_index
                                && table_width > 0 && table_width <= kC4IndexMaxUnscoredPages;
            size_t packed_mhc_calls = 0;
            auto output = forward_logits(rt, ids, batch, {}, true, false,
                                         modes.packed_mhc_pre ? &packed_mhc_calls : nullptr);
            const auto &prepared = input.deepseek_v4_host_batch;
            output.mtp_eager_target_receipt = EagerPackedTargetModes{
                batch.packed_collectives,
                prepared && bool(prepared->plans()),
                packed_mhc_calls == cfg_.ratios.size() * 2 + 1,
                batch.short_c4_index
                    && std::find(cfg_.ratios.begin(), cfg_.ratios.end(), 4) != cfg_.ratios.end(),
            };
            return output;
        }
        if (input.mtp_draft_cache_only) {
            if (!cfg_.is_mtp || input.return_draft_hidden_states || input.rollback_v4_cache || ctx.model_decode_barrier || ctx.mtp_graph_barrier) {
                throw std::invalid_argument("Classic NextN cache-only is an eager Draft write");
            }
            backbone_->forward(rt, ids, batch, caches_, swa_rope_, compressed_rope_,
                               input.target_hidden_states.value_or(Tensor{}), false, true,
                               nullptr, input.mtp_eager_c3_draft_repair_cache_only);
            Output output{};
            output.mtp_draft_cache_only_used = true;
            return output;
        }
        if (ctx.model_decode_barrier && batch.packed_decode) {
            const auto *packed = std::getenv("INFINILM_DSV4_PACKED_DECODE");
            batch.packed_decode_collectives = !packed_int4_ && !cfg_.is_mtp && ids->numel() > 1 && (!packed || std::string_view(packed) != "0");
            batch.packed_moe_gate = !packed_int4_ && !cfg_.is_mtp && !cfg_.classic_mtp_target && ids->numel() >= 2 && ids->numel() <= 16 && env_enabled("INFINILM_DSV4_PACK_MOE_GATE");
            batch.reuse_c4_flashmla_schedule = !packed_int4_ && batch.uniform_decode_positions && !cfg_.is_mtp && ids->numel() >= 2
                                            && ids->numel() <= 8 && cfg_.heads / kV4TensorParallelSize == 8
                                            && env_enabled("INFINILM_DSV4_C4_FLASHMLA_SCHEDULE")
                                            && std::find(cfg_.ratios.begin(), cfg_.ratios.end(), 4) != cfg_.ratios.end();
            batch.direct_decode_wo_a = batch.packed_decode_collectives && ids->numel() <= 8 && env_enabled("INFINILM_DSV4_DIRECT_WO_A") && (batch.uniform_decode_positions || env_enabled("INFINILM_DSV4_RAGGED_WO_A"));
            batch.batched_decode_mhc_pre = batch.packed_decode_collectives && ids->numel() <= 8 && env_enabled("INFINILM_DSV4_BATCHED_MHC_PRE") && (batch.uniform_decode_positions || env_enabled("INFINILM_DSV4_RAGGED_MHC_PRE"));
            const bool ordinary_decode = !packed_int4_ && !cfg_.is_mtp && !cfg_.classic_mtp_target && batch.packed_decode && ids->numel() <= 8;
            batch.packed_all_flashmla = ordinary_decode && batch.packed_decode_collectives && batch.swa_indices->size(1) == 128 && batch.c128_indices->size(1) <= 512 && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS");
            if (batch.packed_all_flashmla && env_enabled("INFINILM_DSV4_STABLE_PACKED_MLA_GRAPH")) {
                // All-split MLA consumes the entire batch, so the request-local
                // runs cannot contribute. Key the graph on the executed path.
                batch.packed_decode_mla = true;
                batch.partial_decode_mla_rows = 0;
            }
            batch.packed_c4_flashmla = batch.packed_all_flashmla && batch.reuse_c4_flashmla_schedule;
            batch.c4_decode_row_shard = ordinary_decode && batch.packed_decode_collectives && !batch.c4_sequential && batch.c4_query_begin == 0 && env_enabled("INFINILM_DSV4_C4_DECODE_ROW_SHARD");
            batch.fuse_c4_index_key = ordinary_decode && env_enabled("INFINILM_DSV4_FUSED_C4_INDEX_KEY");
            batch.batch_decode_wo_a = ordinary_decode && env_enabled("INFINILM_DSV4_WO_A_BATCH");
            const auto qkv_rows = ids->numel();
            const bool q_scale_first = env_enabled("INFINIOPS_DSV4_WQA_DECODE_SCALE_FIRST");
            const bool kv_scale_first = env_enabled("INFINIOPS_DSV4_WKV_DECODE_SCALE_FIRST");
            const bool qkv_epilogue_supported = qkv_rows == 1 ? q_scale_first == kv_scale_first : qkv_rows <= 16 && env_enabled("INFINIOPS_DSV4_I8_DECODE_TILE");
            batch.joined_decode_qkv = ordinary_decode && qkv_epilogue_supported && env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN");
            batch.joined_qkv_scale_first = batch.joined_decode_qkv && qkv_rows == 1 && q_scale_first;
            const bool small_attention_matrix = qkv_rows >= 2
                                             && env_enabled("INFINILM_DSV4_SMALL_BATCH_ATTN_MATRIX");
            batch.matrix_wq_b = ordinary_decode && (qkv_rows >= 4 || small_attention_matrix) && env_enabled("INFINILM_DSV4_WQ_B_MATRIX");
            batch.native_attention_matrix = ordinary_decode && (qkv_rows >= 4 || small_attention_matrix) && env_enabled("INFINILM_DSV4_NATIVE_ATTN_MATRIX");
            if (ordinary_decode && qkv_rows >= 2 && qkv_rows <= 4
                && env_enabled("INFINILM_DSV4_DECODE_C128_STATE_ONLY")) {
                batch.c128_state_only = ctx.model_decode_barrier->common_decode_slots(batch.c128_no_store ? 1u : 0u) != 0;
            }
            // Preserve request-local attention lengths and split wide decode
            // into independent schedules supported by the Hygon MLA kernels.
            const bool wide_decode = !cfg_.classic_mtp_target && batch.packed_decode_collectives
                                  && ids->numel() > 8 && ids->numel() <= 16
                                  && cfg_.heads / kV4TensorParallelSize == 8
                                  && env_enabled("INFINILM_DSV4_WIDE_GRAPH");
            if (wide_decode) {
                // The existing C4 selector can score two independent queries
                // per TP rank without changing index projection arithmetic.
                batch.c4_decode_score_shard = ids->numel() == 16 && !batch.c4_sequential
                                           && batch.c4_query_begin == 0
                                           && env_enabled("INFINILM_DSV4_C4_DECODE_ROW_SHARD");
                if (env_enabled("IND03_MLA16") && env_enabled("INFINIOPS_DSV4_FLASHMLA_H16")) {
                    batch.verify_mla_tile = 16;
                }
                batch.grouped_verify_mla = batch.swa_indices->size(1) == 128
                                        && batch.c128_indices->size(1) <= 512
                                        && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS")
                                        && env_enabled("INFINIOPS_DSV4_MLA_INDEPENDENT_SPLITS");
                batch.batch_decode_wo_a = true;
                batch.draft_span_mhc = true;
                batch.joined_decode_qkv = qkv_epilogue_supported && env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN");
                batch.fuse_c4_index_key = env_enabled("INFINILM_DSV4_FUSED_C4_INDEX_KEY");
            }
            const bool fused_greedy = ctx.model_decode_greedy
                                   && (packed_int4_ || ids->numel() == 1 || ((ordinary_decode || wide_decode) && env_enabled("INFINILM_DSV4_GRAPH_BATCH_GREEDY")));
            return decode(rt, std::move(ids), std::move(batch), *ctx.model_decode_barrier,
                          fused_greedy, {}, false, false, false, false, input.sampled_logits_only);
        }
        const auto hc = input.target_hidden_states.value_or(Tensor{});
        auto *mtp_graph_barrier = ctx.mtp_graph_barrier;
        const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config_.get());
        const bool packed_c3 = paged && paged->max_batch_size() == kMtpPackedOwners
                            && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED");
        const bool packed_c8 = paged && (paged->max_batch_size() == 8 || paged->max_batch_size() == kMtpWideOwners)
                            && env_enabled("INFINILM_MTP_GRAPH_C8") && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED");
        const bool packed_graph = packed_c3 || packed_c8;
        const size_t owner_limit = packed_c8 ? paged->max_batch_size() : kMtpPackedOwners;
        const bool short_verify = short_verify_layout(batch.query_offsets, ids->numel(), 2, 4, owner_limit);
        const bool packed_target = cfg_.classic_mtp_target && !cfg_.is_mtp && !hc
                                && (packed_graph || batch.query_offsets.size() == 2 || batch.query_offsets.size() == 4)
                                && short_verify;
        const bool direct_hc = input.mtp_graph_direct_commit && packed_target && input.return_draft_hidden_states && !input.rollback_v4_cache;
        const bool short_target = !cfg_.is_mtp && !hc && (input.mtp_scratch_step || direct_hc || (input.rollback_v4_cache && short_verify));
        const bool draft_seed_graph = input.mtp_graph_draft_seed && cfg_.is_mtp && hc && input.return_draft_hidden_states && !input.sample_all_positions && !input.rollback_v4_cache && batch.query_offsets.size() == 2 && short_verify;
        // The K1 proposal already wrote its anchor. Repair and the next seed
        // form one two-row Draft span with only the last prediction sampled.
        const bool reuse_packed_draft = packed_graph && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_REUSE");
        const bool packed_draft = packed_graph && cfg_.is_mtp && hc && !input.rollback_v4_cache
                               && !input.sample_all_positions && (reuse_packed_draft || batch.query_offsets.size() > 2)
                               && packed_shared_constants_prepared_
                               && short_verify_layout(batch.query_offsets, ids->numel(), 1,
                                                      reuse_packed_draft ? 4 : 2, owner_limit);
        const bool short_draft = packed_draft || (cfg_.is_mtp && hc && !input.rollback_v4_cache && batch.query_offsets.size() == 2 && (ids->numel() == 1 || (k1_graph_seed_ && ids->numel() == 2 && !input.sample_all_positions && batch.query_offsets.front() == 0 && batch.query_offsets.back() == 2)));
        const bool scratch_hc = input.mtp_scratch_step && input.return_draft_hidden_states && short_target && !input.rollback_v4_cache;
        // A q1 Draft proposal can export an owned HC row for the next hop.
        // The worker admits this path to the Graph barrier only in q1 mode.
        const bool draft_q1_hc = short_draft && ids->numel() == 1 && input.return_draft_hidden_states;
        const bool owned_hc = scratch_hc || direct_hc || draft_seed_graph || draft_q1_hc
                           || (packed_draft && input.return_draft_hidden_states);
        // Eligibility must agree across ranks before any capture or collective.
        const bool local_capture = (!input.return_draft_hidden_states || owned_hc) && (short_target || short_draft || draft_seed_graph);
        bool capture_mtp = false;
        if (mtp_graph_barrier && input.mtp_graph_direct_commit && (batch.query_offsets.size() == 2 || (packed_c3 && env_enabled("INFINILM_MTP_GRAPH_C3_C128_STATE_ONLY")) || (packed_c8 && env_enabled("INFINILM_MTP_GRAPH_C8_C128_STATE_ONLY")))) {
            // Choose the same C128 graph on every rank, together with Graph eligibility.
            const unsigned common = mtp_graph_barrier->common_decode_slots(
                (local_capture ? 1u : 0u) | (direct_hc && batch.c128_no_store ? 2u : 0u));
            capture_mtp = (common & 1u) != 0;
            batch.c128_state_only = capture_mtp && (common & 2u) != 0;
        } else if (mtp_graph_barrier) {
            // The single-generation intersection has the same AND semantics
            // as all(), without two more wakeups to clear an accumulator.
            capture_mtp = mtp_graph_barrier->common_decode_slots(local_capture ? 1u : 0u) != 0;
        }
        // Reuse the immutable routes rather than recording a multi-row host Fill.
        const bool k1_seed_span = short_draft && ids->numel() == 2;
        batch.packed_shared_constants = capture_mtp && packed_shared_constants_prepared_
                                     && packed_shared_constants_enabled()
                                     && ((packed_target && (input.rollback_v4_cache || direct_hc)) || k1_seed_span || packed_draft);
        if (capture_mtp && draft_seed_graph && draft_seed_constants_prepared_) {
            const auto *mode = std::getenv("INFINILM_MTP_GRAPH_K3_DRAFT_SEED_CONSTANTS");
            // The existing plan key compares this bit before replaying a graph.
            batch.packed_shared_constants = mode && std::string_view(mode) == "1";
        }
        if (input.mtp_graph_direct_commit && (!direct_hc || !batch.packed_shared_constants)) {
            throw std::runtime_error("Direct MTP requires the prepared Target Graph path");
        }
        batch.packed_collectives = capture_mtp && ((packed_draft && env_enabled("INFINILM_MTP_GRAPH_C3_PACKED_DRAFT_COLLECTIVES")) || (direct_hc && batch.query_offsets.size() == 4 && env_enabled("INFINILM_MTP_GRAPH_C3_PACKED_TARGET_COLLECTIVES")) || (packed_c8 && (direct_hc || packed_draft) && env_enabled("INFINILM_MTP_GRAPH_C8_PACKED_COLLECTIVES")));
        const auto active_rows = ids->numel();
        const bool padded_target = target_pad_page_ && direct_hc && batch.position->numel() > active_rows;
        if (padded_target) {
            const size_t span = packed_int4_ ? 2 : kTargetSpan;
            const size_t owners = packed_int4_ ? pair_bucket(target_pad_owners_, batch.query_offsets.size() - 1)
                                               : target_pad_owners_;
            const size_t expanded = owners * span;
            if (!capture_mtp || !packed_c8 || batch.position->numel() != expanded
                || !short_verify_layout(batch.query_offsets, active_rows, 2, span, owners)) {
                throw std::logic_error("Invalid packed Target graph bucket");
            }
            auto full = Tensor::empty(rt, {expanded}, ids->dtype());
            rt.setDeviceMemory(full->data(), 0, full->nbytes());
            full->narrow({{0, 0, active_rows}})->copy_from(rt, ids);
            ids = std::move(full);
            // For packed Target execution only, these spans tile row-local
            // kernels. Attention and cache addressing consume the true request
            // boundaries already embedded in each row's metadata. Output is
            // sampled for every position, never the last of a physical span.
            batch.query_offsets.resize(owners + 1);
            for (size_t i = 0; i <= owners; ++i) {
                batch.query_offsets[i] = i * span;
            }
        }
        const auto verify_rows = ids->numel();
        if (!packed_int4_ && capture_mtp && packed_c8 && verify_rows > 8
            && env_enabled("IND03_MLA16") && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS")) {
            batch.verify_mla_tile = 16;
        }
        // This option only affects grouped, independently split H16 schedules.
        // The ordinary 8/16-row policy still applies outside the selected geometry.
        if (batch.verify_mla_tile == 16 && verify_rows > 16 && verify_rows <= 64
            && cfg_.heads / kV4TensorParallelSize == 8
            && env_enabled("IND03_MLA48") && env_enabled("INFINIOPS_DSV4_FLASHMLA_H16")
            && batch.swa_indices && batch.swa_indices->size(1) == 128
            && batch.c128_indices && batch.c128_indices->size(1) <= 512) {
            batch.verify_mla_tile = 64;
        }
        if (!packed_int4_ && capture_mtp && packed_c8 && packed_draft && batch.packed_collectives
            && env_enabled("IND03_DRAFT_HEAD")) {
            batch.packed_logits_matrix = true;
        }
        if (!packed_int4_ && capture_mtp && packed_c8 && packed_draft
            && env_enabled("INFINILM_MTP_GRAPH_C8_PACKED_DRAFT_ATTN")) {
            // Project Draft logits for the whole pack before the rank gather.
            batch.packed_logits_matrix = batch.packed_collectives;
            if (batch.packed_decode && verify_rows > 1
                && cfg_.heads / kV4TensorParallelSize == 8) {
                // Each one-row request keeps its own sparse indices and split.
                batch.packed_all_flashmla = batch.swa_indices->size(1) == 128
                                         && batch.c128_indices->size(1) <= 512
                                         && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS");
                batch.packed_c4_flashmla = batch.packed_all_flashmla
                                        && env_enabled("INFINILM_DSV4_C4_FLASHMLA_SCHEDULE");
                batch.batch_decode_wo_a = true;
                batch.packed_moe_gate = env_enabled("INFINILM_DSV4_PACK_MOE_GATE");
                batch.joined_decode_qkv = env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN")
                                       && env_enabled("INFINIOPS_DSV4_I8_DECODE_TILE");
            }
        }
        if (!packed_int4_ && capture_mtp && packed_c8 && packed_draft && batch.packed_collectives && cfg_.ratios.size() == 1 && cfg_.ratios.front() == 0 && cfg_.heads / kV4TensorParallelSize == 8 && verify_rows > 1 && verify_rows <= kPackedSharedExpertRows && batch.swa_indices->size(1) == 128 && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS") && env_enabled("INFINIOPS_DSV4_MLA_INDEPENDENT_SPLITS") && env_enabled("IND03_DRAFT_PACK")) {
            // SWA indices, lengths and output slots remain per row. Slice the
            // device schedule by its actual upper bound for q1 and ragged repair.
            batch.packed_all_flashmla = verify_rows <= 8;
            batch.grouped_verify_mla = verify_rows > 8;
            batch.packed_c4_flashmla = false;
            batch.partial_decode_mla_rows = 0;
            batch.batch_decode_wo_a = !env_enabled("IND03_DRAFT_LOCAL_WOA");
            batch.packed_moe_gate = env_enabled("INFINILM_DSV4_PACK_MOE_GATE") && !env_enabled("IND03_DRAFT_LOCAL_GATE");
            batch.tile_verify_projections = true;
            batch.joined_decode_qkv = env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN") && env_enabled("INFINIOPS_DSV4_I8_DECODE_TILE") && !env_enabled("IND03_DRAFT_LOCAL_QKV");
            batch.matrix_wq_b = env_enabled("INFINILM_DSV4_WQ_B_MATRIX");
            batch.native_attention_matrix = env_enabled("INFINILM_DSV4_NATIVE_ATTN_MATRIX");
            batch.fuse_q_lora_quant = env_enabled("INFINILM_DSV4_FUSE_Q_LORA_QUANT");
            batch.vector_attention_rms = env_enabled("INFINILM_DSV4_VECTOR_ATTN_RMS");
            batch.draft_span_mhc = !env_enabled("IND03_DRAFT_LOCAL_MHC");
        }
        const bool c3_batched_verify = packed_c3 && verify_rows <= 12
                                    && env_enabled("INFINILM_MTP_GRAPH_C3_TARGET_BATCH");
        const bool c8_batched_verify = packed_c8 && verify_rows <= kMtpWideOwners * 4
                                    && env_enabled("INFINILM_MTP_GRAPH_C8_TARGET_BATCH");
        if (!packed_int4_ && capture_mtp && direct_hc
            && verify_rows >= 4 && (c3_batched_verify || c8_batched_verify)) {
            // The verify metadata already carries attention and compression
            // indices for every query row. Group independent projections and
            // schedule one FlashMLA launch for each compression ratio.
            const bool reference_gate = c8_batched_verify
                                     && env_enabled("INFINILM_MTP_GRAPH_C8_REFERENCE_GATE");
            const bool reference_qkv = c8_batched_verify
                                    && env_enabled("INFINILM_MTP_GRAPH_C8_REFERENCE_QKV");
            const bool reference_output = c8_batched_verify
                                       && env_enabled("INFINILM_MTP_GRAPH_C8_REFERENCE_OUTPUT");
            batch.packed_collectives = true;
            batch.packed_moe_gate = !reference_gate && env_enabled("INFINILM_DSV4_PACK_MOE_GATE");
            batch.direct_decode_wo_a = !reference_output && env_enabled("INFINILM_DSV4_DIRECT_WO_A");
            batch.batched_decode_mhc_pre = !reference_qkv && verify_rows <= 8
                                        && env_enabled("INFINILM_DSV4_BATCHED_MHC_PRE");
            batch.tile_verify_projections = c8_batched_verify
                                         && env_enabled("INFINILM_MTP_GRAPH_C8_PROJECTION_TILES");
            batch.joined_decode_qkv = !reference_qkv && (verify_rows <= 16 || batch.tile_verify_projections)
                                   && env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN")
                                   && env_enabled("INFINIOPS_DSV4_I8_DECODE_TILE");
            batch.fuse_q_lora_quant = !reference_qkv && env_enabled("INFINILM_DSV4_FUSE_Q_LORA_QUANT");
            batch.matrix_wq_b = !reference_qkv && env_enabled("INFINILM_DSV4_WQ_B_MATRIX");
            batch.vector_attention_rms = !reference_qkv && env_enabled("INFINILM_DSV4_VECTOR_ATTN_RMS");
            if (c8_batched_verify && !reference_qkv && batch.tile_verify_projections
                && (verify_rows == 32 || verify_rows == 48)) {
                if (env_enabled("IND03_QNORM48")) {
                    batch.fuse_q_lora_quant = true;
                }
                if (env_enabled("IND03_ATTN_RMS48")) {
                    batch.vector_attention_rms = true;
                }
                if (env_enabled("IND03_WQB48") && env_enabled("IND03_QKV_WIDE")) {
                    batch.matrix_wq_b = true;
                }
            }
            if (!reference_output && env_enabled(c8_batched_verify ? "INFINILM_MTP_GRAPH_C8_TARGET_MATRIX" : "INFINILM_MTP_GRAPH_C3_TARGET_MATRIX")) {
                batch.native_attention_matrix = true;
                batch.batch_decode_wo_a = true;
                batch.packed_compressor_projection = true;
                batch.packed_logits_matrix = true;
            }
            if (verify_rows > 8 && env_enabled(c8_batched_verify ? "INFINILM_MTP_GRAPH_C8_SHARED_EXPERT_TILES" : "INFINILM_MTP_GRAPH_C3_VERIFY_SHARED_EXPERT_TILES")) {
                batch.tile_verify_shared_expert = 8;
            }
            if (c8_batched_verify && verify_rows > 8
                && env_enabled("INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILES")) {
                // Eight depth-two candidates have 24 Target rows. Two 12-row
                // tiles can use the existing Hygon M12 routed-expert kernel.
                batch.tile_verify_routed_experts = verify_rows % 12 == 0
                                                        && env_enabled("INFINILM_MTP_GRAPH_C8_ROUTED_EXPERT_TILE12")
                                                     ? 12
                                                     : 8;
            }
            batch.c4_decode_row_shard = c8_batched_verify && verify_rows % kV4TensorParallelSize == 0
                                     && env_enabled("INFINILM_MTP_GRAPH_C8_C4_ROW_SHARD");
            // M=12, M=16 and the two-row shards use the same MMAC scoring
            // kernel. The lower-memory generic path has a different reduction.
            batch.c4_decode_score_shard = c8_batched_verify && !batch.c4_sequential
                                       && !batch.c4_decode_row_shard && batch.c4_query_begin == 0
                                       && env_enabled("INFINIOPS_DSV4_C4_DECODE_HEAD_GROUPS")
                                       && env_enabled("INFINIOPS_DSV4_C4_SCORE_MMAC")
                                       && ((verify_rows == 16 && env_enabled("INFINILM_MTP_GRAPH_C8_C4_SCORE_SHARD"))
                                           || (verify_rows == 12 && env_enabled("IND03_C4_SCORE12")));
            // Scheduled Hygon FlashMLA admits at most eight query rows.
            batch.packed_all_flashmla = verify_rows <= 8 && batch.swa_indices->size(1) == 128
                                     && batch.c128_indices->size(1) <= 512
                                     && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS");
            batch.grouped_verify_mla = verify_rows > 8 && batch.swa_indices->size(1) == 128
                                    && batch.c128_indices->size(1) <= 512
                                    && env_enabled("INFINIOPS_DSV4_MLA_ALL_SPLITS")
                                    && env_enabled("INFINILM_DSV4_C4_FLASHMLA_SCHEDULE")
                                    && env_enabled(c8_batched_verify ? "INFINILM_MTP_GRAPH_C8_VERIFY_MLA_GROUPS"
                                                                     : "INFINILM_MTP_GRAPH_C3_VERIFY_MLA_GROUPS");
            batch.packed_c4_flashmla = batch.packed_all_flashmla
                                    && env_enabled("INFINILM_DSV4_C4_FLASHMLA_SCHEDULE");
        }
        constexpr std::array<size_t, 4> c3_q4_offsets{0, 4, 8, 12};
        constexpr std::array<size_t, 4> c3_q3_offsets{0, 3, 6, 9};
        const auto uniform_span = [&](const auto &offsets) {
            return std::equal(batch.query_offsets.begin(), batch.query_offsets.end(), offsets.begin(), offsets.end());
        };
        batch.packed_mhc_pre = !packed_int4_ && capture_mtp && direct_hc
                            && ((c8_batched_verify && env_enabled("INFINILM_MTP_GRAPH_C8_PACKED_MHC_PRE"))
                                || (uniform_span(c3_q4_offsets) && env_enabled("INFINILM_MTP_GRAPH_C3_PACKED_MHC_PRE"))
                                || (uniform_span(c3_q3_offsets) && env_enabled("INFINILM_MTP_GRAPH_C3_M9_MHC_PRE")));
        if (input.mtp_graph_draft_seed && !capture_mtp) {
            throw std::runtime_error("Classic NextN Graph Draft seed requires a device Graph with owned Draft HC");
        }
        if (input.rollback_v4_cache) {
            if (!ctx.mtp_snapshot_barrier) {
                throw std::invalid_argument("Classic NextN verify requires a snapshot rendezvous");
            }
            PagedCacheSnapshot snapshot(rt, caches_, writes,
                                        reuse_snapshot_buffer_ ? &snapshot_backup_ : nullptr);
            // A rank that cannot allocate its snapshot must fail before its peers
            // enter the verify collectives.
            ctx.mtp_snapshot_barrier->wait();
            auto output = capture_mtp
                            ? decode(rt, std::move(ids), std::move(batch), *mtp_graph_barrier, false, hc, true)
                            : forward_logits(rt, ids, batch, hc, input.return_draft_hidden_states);
            snapshot.rollback();
            return output;
        }
        if (capture_mtp) {
            const auto table_width = batch.page_table->size(1);
            batch.short_c4_index = !packed_int4_ && direct_hc && batch.query_offsets.size() == 2 && table_width > 0 && table_width <= kC4IndexMaxUnscoredPages && env_enabled("INFINILM_MTP_GRAPH_SHORT_C4_INDEX");
            batch.share_flashmla_schedule = !packed_int4_ && input.mtp_share_flashmla_schedule && direct_hc && batch.query_offsets.size() == 2 && ids->numel() == 4;
            const bool packed_target_argmax = packed_c8 && direct_hc
                                           && env_enabled("INFINILM_MTP_GRAPH_C8_TARGET_ARGMAX");
            if (padded_target && !packed_int4_ && !(batch.packed_collectives && batch.packed_mhc_pre && batch.packed_compressor_projection && batch.packed_logits_matrix && batch.grouped_verify_mla)) {
                throw std::logic_error("Padded Target requires packed execution");
            }
            auto out = decode(rt, std::move(ids), std::move(batch), *mtp_graph_barrier,
                              draft_seed_graph || packed_target_argmax, hc, true, owned_hc, direct_hc, draft_seed_graph,
                              input.sampled_logits_only && (packed_int4_ || !padded_target)
                                  && ((packed_c8 && direct_hc)
                                      || (cfg_.is_mtp && !input.sample_all_positions && !draft_seed_graph)));
            if (padded_target) {
                // Narrow the leading dimension of the flat matrix so the
                // restored [1,active,vocab] view also has contiguous strides.
                // Greedy vocab parallelism keeps the rank-local logits.
                const auto width = out.logits->numel() / verify_rows;
                out.logits = out.logits->view({verify_rows, width})
                                 ->narrow({{0, 0, active_rows}})
                                 ->view({1, active_rows, width});
                out.hidden_states = out.hidden_states->narrow({{0, 0, active_rows}});
                if (out.model_sampled_ids) {
                    out.model_sampled_ids = out.model_sampled_ids->narrow({{0, 0, active_rows}});
                }
            }
            return out;
        }
        const bool sampled_logits_only = input.sampled_logits_only && !input.sample_all_positions
                                      && !cfg_.is_mtp && !input.return_draft_hidden_states && !input.mtp_scratch_step;
        return forward_logits(rt, ids, batch, hc, input.return_draft_hidden_states,
                              input.mtp_last_logits, nullptr, sampled_logits_only);
    }

    bool uses_host_paged_metadata() const override {
        return packed_int4_;
    }

    bool owns_paged_decode_graph() const override {
        return !cfg_.is_mtp;
    }

    void clone_v4_cache_pages(
        const std::vector<std::pair<size_t, size_t>> &copies,
        global_state::ForwardContext &ctx, engine::RankBarrier &barrier) const override {
        const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config_.get());
        if (cfg_.is_mtp || !paged || paged->block_size() != kV4PageSize) {
            throw std::invalid_argument("V4 cache page clone requires a paged DeepSeek V4 Target");
        }
        if (target_pad_page_) {
            validate_cache_page_copies(copies, paged->num_blocks());
        }
        clone_cache_pages(ctx.require_runtime(), caches_, paged->num_blocks() + (target_pad_page_ ? 1 : 0), copies, barrier);
    }

    void reset_cache(const cache::CacheConfig *requested, global_state::ForwardContext &ctx,
                     backends::AttentionBackend backend, const Rank &rank) override {
        auto &rt = ctx.require_runtime();
        cache::validate_cache_runtime(rt, rank);
        cache::validate_backend_cache_config(requested, backend);
        phase_plans_ = {};
        decode_plans_ = {};
        mtp_decode_plans_ = {};
        packed_mtp_decode_plans_ = {};
        scored_draft_plans_ = {};
        c128_state_only_decode_plans_ = {};
        scored_verify_plans_ = {};
        draft_seed_decode_plans_ = {};
        snapshot_backup_.reset();
        if (!requested) {
            target_pad_page_ = target_pad_owners_ = 0;
            caches_.clear();
            cache_config_.reset();
            swa_rope_.reset();
            compressed_rope_.reset();
            return;
        }
        const auto *paged = dynamic_cast<const cache::PagedKVCacheConfig *>(requested);
        if (!paged || paged->block_size() != kV4PageSize || !paged->num_blocks()) {
            throw std::invalid_argument("DeepSeek V4 requires 256-token cache pages");
        }
        const auto rows = std::min(cfg_.max_positions, paged->num_blocks() * kV4PageSize);
        const auto &json = model_config_->get_config_json();
        auto swa = make_rotary_frequencies(rt, {64, rows, model_config_->get<double>("rope_theta")}, true);
        const auto &scaling = json.at("rope_scaling");
        auto compressed = make_rotary_frequencies(rt, {64, rows, model_config_->get<double>("compress_rope_theta"), scaling.at("original_max_position_embeddings").get<size_t>(), scaling.at("factor").get<double>(), scaling.at("beta_fast").get<double>(), scaling.at("beta_slow").get<double>()}, true);
        const auto owners = cfg_.classic_mtp_target && !cfg_.is_mtp
                                 && (paged->max_batch_size() == 8 || paged->max_batch_size() == kMtpWideOwners)
                              ? target_bucket_owners(paged->max_batch_size())
                              : 0;
        if (owners && paged->num_blocks() >= static_cast<size_t>(std::numeric_limits<int32_t>::max()) / kV4PageSize) {
            throw std::overflow_error("Target graph bucket exceeds cache index range");
        }
        const auto physical = paged->num_blocks() + (owners ? 1 : 0);
        const bool stage_inputs = !cfg_.classic_mtp_target && !cfg_.is_mtp
                               && packed_int4_
                               && env_enabled("INFINILM_DSV4_DEFER_COMPRESS");
        const bool stage_target = cfg_.classic_mtp_target && !cfg_.is_mtp && packed_int4_ && env_enabled("INFINILM_DSV4_STAGE_MTP_C128");
        // A staging ring stores 4096 BF16 values per row. Keep the most
        // recent three pages per request plus one partial page and space
        // for a full 8192-token prefill. Never shrink the logical KV table.
        // A larger verification graph bank competes with the uncompressed
        // sliding window for resident memory. Reserve three recent pages plus
        // a partial page per owner, one full prefill and the private scratch
        // page. The full compressed cache and logical page IDs are unchanged.
        const bool compact_verify = cfg_.classic_mtp_target && !cfg_.is_mtp && packed_int4_
                                 && env_enabled("INFINILM_DSV4_COMPACT_VERIFY_WINDOW");
        // A flat KV allocation places compressed data immediately after SWA.
        // Keep this boundary on a 16 MiB multiple (64 BF16 SWA pages).
        const size_t required_pages = 4 * paged->max_batch_size() + 8192 / kV4PageSize + 1;
        const auto verify_pages = env_enabled("INFINILM_DSV4_ALIGN_VERIFY_WINDOW")
                                    ? ((required_pages + 63) / 64) * 64
                                    : required_pages;
        const size_t window_pages = compact_verify ? verify_pages
                                  : stage_target   ? 4 * paged->max_batch_size() + 8192 / kV4PageSize
                                                   : (stage_inputs ? 128 : 192);
        const auto resident = packed_int4_
                                   && env_enabled("INFINILM_DSV4_COMPACT_WINDOW")
                                ? std::min<size_t>(physical, window_pages)
                                : physical;
        if (packed_int4_ && owners && resident < physical) {
            // Pin the scratch SWA slot outside the public free list.
            window_.reset(physical - 1, resident - 1);
            window_.mapping->push_back(resident - 1);
        } else {
            window_.reset(physical, resident);
        }
        std::vector<LayerPagedCache> pending;
        pending.reserve(cfg_.ratios.size());
        for (auto ratio : cfg_.ratios) {
            pending.push_back(allocate_layer_paged_cache(
                rt, physical, resident, ratio, 128, cfg_.classic_mtp_target, stage_inputs || (stage_target && ratio == 128)));
        }
        target_pad_owners_ = owners;
        target_pad_page_ = owners ? paged->num_blocks() : 0;
        caches_ = std::move(pending);
        swa_rope_ = std::move(swa);
        compressed_rope_ = std::move(compressed);
        cache_config_ = requested->unique_copy();
    }

private:
    struct DecodePlan {
        Tensor ids;
        BatchMetadata batch;
        Tensor target_hc;
        Tensor logits;
        Tensor hidden_states;
        Tensor sampled_ids;
        bool greedy;
        bool return_hc;
        bool shard_greedy;
        std::array<bool, 6> short_kernel_modes;
        std::shared_ptr<execution::graph::Graph> graph;
        size_t packed_mhc_calls = 0;
        size_t flashmla_schedules_prepared = 0;
    };

    static Tensor copy_graph_tensor(Runtime &rt, const Tensor &source) {
        if (!source) {
            return {};
        }
        auto stable = Tensor::empty(rt, source->shape(), source->dtype());
        stable->copy_from(rt, source);
        return stable;
    }

    Tensor gather_packed_logits(Runtime &rt, const Tensor &hidden, bool matrix) const {
        const auto rows = hidden->size(0);
        const auto local_vocab = cfg_.vocab / kV4TensorParallelSize;
        const auto copy_logits = [&](const Tensor &source, const Tensor &destination) {
            execution::submit<infini::ops::Copy>(
                rt, execution::RecordingPolicy::DeviceOnly,
                infini::ops::Copy::DefaultConfig(rt.device().type()), source, false, destination);
        };
        auto hidden_input = hidden;
        auto local = matrix ? head_->forward(rt, hidden_input)
                            : Tensor::empty(rt, {rows, local_vocab}, hidden->dtype());
        if (!matrix) {
            for (size_t row = 0; row < rows; ++row) {
                auto input = hidden->narrow({{0, row, 1}});
                copy_logits(head_->forward(rt, input), local->narrow({{0, row, 1}}));
            }
        }

        // AllGather writes [rank, row, local_vocab]. Restore the row-major token order.
        auto gathered = Tensor::empty(rt, {kV4TensorParallelSize, rows, local_vocab}, local->dtype());
        engine::distributed::allgather_(rt, gathered, local, comm_);
        auto output = Tensor::empty(rt, {rows, kV4TensorParallelSize, local_vocab}, local->dtype());
        copy_logits(gathered->permute({1, 0, 2}), output);
        return output->view({1, rows, cfg_.vocab});
    }

    // For token-only greedy requests each rank contributes one FP32 score
    // and one exactly representable local index per row. The disjoint slots
    // preserve rank order and the smallest vocabulary index wins ties.
    Output greedy_from_shards(Runtime &rt, Tensor hidden, Tensor hc,
                              const std::vector<size_t> &offsets) const {
        const auto rows = hidden->size(0);
        const auto width = cfg_.vocab / kV4TensorParallelSize;
        auto local = head_->forward(rt, hidden);
        auto scores = local->dtype() == DataType::kFloat32 ? local : cast(rt, local, DataType::kFloat32);
        auto ids = Tensor::empty(rt, {rows}, DataType::kInt64);
        using Local = infini::ops::Argmax;
        execution::submit<Local>(rt, execution::RecordingPolicy::DeviceOnly,
                                 Local::DefaultConfig(rt.device().type()),
                                 scores, std::optional<int64_t>{1}, false, ids);
        using Reduce = infini::ops::VocabParallelArgmaxInfinilm;
        auto pairs = Tensor::empty(rt, {rows, kV4TensorParallelSize, 2}, DataType::kFloat32);
        submit<Reduce>(rt, scores, ids, vocab_rank_, pairs);
        engine::distributed::allreduce_(rt, pairs, pairs, infinicclSum, comm_);
        submit<Reduce>(rt, pairs, static_cast<int64_t>(width), ids);
        Output result{local->view({1, rows, width}), std::move(hc)};
        // Draft repair may supply multiple positions per request. Preserve
        // the full head projection and HC geometry, but publish the winner
        // at each request's last position. Offsets are part of the plan key.
        if (cfg_.is_mtp && offsets.size() != rows + 1) {
            if (offsets.size() < 2 || offsets.front() || offsets.back() != rows) {
                throw std::invalid_argument("invalid packed Draft offsets");
            }
            const auto owners = offsets.size() - 1;
            const size_t span = offsets[1];
            bool uniform = true;
            for (size_t i = 0; i < owners; ++i) {
                if (offsets[i + 1] <= offsets[i] || offsets[i + 1] > rows) {
                    throw std::invalid_argument("invalid packed Draft span");
                }
                uniform = uniform && offsets[i + 1] - offsets[i] == span;
            }
            auto tail = Tensor::empty(rt, {owners}, DataType::kInt64);
            if (uniform && env_enabled("INFINILM_DSV4_DRAFT_UNIFORM_TAIL")) {
                // Keep all projected rows. Publish the last token for each
                // owner using one strided copy when the spans are identical.
                execution::submit<infini::ops::Copy>(rt, execution::RecordingPolicy::DeviceOnly,
                                                     infini::ops::Copy::DefaultConfig(rt.device().type()),
                                                     ids->view({owners, span})->narrow({{1, span - 1, 1}}), false, tail->view({owners, 1}));
            } else {
                for (size_t i = 0; i < owners; ++i) {
                    execution::submit<infini::ops::Copy>(rt, execution::RecordingPolicy::DeviceOnly,
                                                         infini::ops::Copy::DefaultConfig(rt.device().type()),
                                                         ids->narrow({{0, offsets[i + 1] - 1, 1}}), false, tail->narrow({{0, i, 1}}));
                }
            }
            ids = std::move(tail);
        }
        result.model_sampled_ids = std::move(ids);
        return result;
    }

    Output forward_logits(Runtime &rt, const Tensor &ids, const BatchMetadata &batch,
                          const Tensor &target_hc = {}, bool return_hc = false,
                          bool last_logits = false, size_t *packed_mhc_calls = nullptr,
                          bool sampled_logits_only = false, bool shard_greedy = false) const {
        auto [hidden, hc] = backbone_->forward(
            rt, ids, batch, caches_, swa_rope_, compressed_rope_, target_hc, return_hc, false, packed_mhc_calls);
        if (packed_int4_ && shard_greedy) {
            return greedy_from_shards(rt, hidden, std::move(hc), batch.query_offsets);
        }
        // A per-token projection retains the reference's M=1 accumulation boundary
        // and leaves full packed HC available to seed or repair Draft.
        if (batch.packed_collectives && !last_logits) {
            // Packed draft callers only sample the last logit of each owner.
            // Keep all HC rows intact for the next proposal. Never shrink Target scores.
            if (cfg_.is_mtp && rt.isGraphRecording() && batch.packed_logits_matrix
                && env_enabled("IND03_DRAFT_LAST") && batch.query_offsets.size() > 1
                && batch.query_offsets.size() - 1 < hidden->size(0)) {
                const size_t owners = batch.query_offsets.size() - 1;
                auto last = Tensor::empty(rt, {owners, hidden->size(1)}, hidden->dtype());
                for (size_t i = 0; i < owners; ++i) {
                    if (batch.query_offsets[i + 1] <= batch.query_offsets[i]) {
                        throw std::invalid_argument("empty packed Draft span");
                    }
                    execution::submit<infini::ops::Copy>(
                        rt, execution::RecordingPolicy::DeviceOnly,
                        infini::ops::Copy::DefaultConfig(rt.device().type()),
                        hidden->narrow({{0, batch.query_offsets[i + 1] - 1, 1}}), false,
                        last->narrow({{0, i, 1}}));
                }
                return Output{gather_packed_logits(rt, last, true), std::move(hc)};
            }
            return Output{gather_packed_logits(rt, hidden, batch.packed_logits_matrix), std::move(hc)};
        }
        const auto requests = batch.query_offsets.size() - 1;
        const bool select_last = (sampled_logits_only || last_logits) && requests < ids->numel();
        const auto rows = select_last ? requests : ids->numel();
        Tensor output;
        if (batch.packed_decode_collectives) {
            // Keep the request-local M=1 LM head projection. Gather the
            // rank-local results together, then restore request-major logits.
            auto local = project_requests(rt, batch.query_offsets, [&](const RequestRows &part) {
                auto input = part.slice(hidden);
                return head_->forward(rt, input);
            });
            const auto local_vocab = local->size(1);
            auto gathered = Tensor::empty(rt, {cfg_.vocab / local_vocab, rows, local_vocab},
                                          local->dtype());
            engine::distributed::allgather_(rt, gathered, local, comm_);
            output = gathered->permute({1, 0, 2})->contiguous(rt)->view({rows, cfg_.vocab});
        } else {
            output = Tensor::empty(rt, {rows, cfg_.vocab}, hidden->dtype());
            for (size_t out_row = 0; out_row < rows; ++out_row) {
                const auto row = select_last ? batch.query_offsets[out_row + 1] - 1 : out_row;
                auto input = hidden->narrow({{0, row, 1}});
                auto local = head_->forward(rt, input);
                engine::distributed::allgather_(rt, output->narrow({{0, out_row, 1}}), local, comm_);
            }
        }
        Output result{output->view({1, rows, cfg_.vocab}), std::move(hc)};
        result.mtp_last_logits_used = last_logits && select_last;
        // Draft needs the full prefill HC once, but only the final row of
        // each owner survives until decode. A narrow view by itself pins the
        // whole prompt allocation across consecutive prefill batches.
        if (result.mtp_last_logits_used && return_hc && !cfg_.is_mtp && !rt.isGraphRecording()
            && packed_int4_
            && env_enabled("INFINILM_DSV4_COMPACT_MTP_SEEDS")) {
            const auto &full = result.hidden_states;
            if (!full || full->ndim() != 3 || full->size(0) != ids->numel()) {
                throw std::runtime_error("Invalid Target prefill hidden states");
            }
            auto seeds = Tensor::empty(rt, {requests, full->size(1), full->size(2)}, full->dtype());
            for (size_t i = 0; i < requests; ++i) {
                auto row = batch.query_offsets[i + 1] - 1;
                execution::submit<infini::ops::Copy>(
                    rt, execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Copy::DefaultConfig(rt.device().type()),
                    full->narrow({{0, row, 1}}), false, seeds->narrow({{0, i, 1}}));
            }
            result.mtp_prefill_seeds = std::move(seeds);
        }
        return result;
    }

    RoutedExperts decode_shared_expert_route(Runtime &rt, size_t rows) const {
        if (!decode_shared_experts_.weights || decode_shared_experts_.weights->size(0) < rows) {
            const std::vector<float> ones(rows, 1.0f);
            const std::vector<int64_t> zeros(rows, 0);
            auto weights = Tensor::empty(rt, {rows, 1}, DataType::kFloat32);
            auto indices = Tensor::empty(rt, {rows, 1}, DataType::kInt64);
            rt.memcpyH2D(weights->data(), ones.data(), weights->nbytes(), false);
            rt.memcpyH2D(indices->data(), zeros.data(), indices->nbytes(), false);
            decode_shared_experts_ = {std::move(weights), std::move(indices)};
        }
        // Each plan retains its own slice if a later batch grows the backing buffer.
        const RequestRows live{0, rows};
        return {live.slice(decode_shared_experts_.weights), live.slice(decode_shared_experts_.indices)};
    }

    Output decode(Runtime &rt, Tensor ids, BatchMetadata batch, engine::RankBarrier &barrier,
                  bool greedy, const Tensor &target_hc = {}, bool classic_mtp = false,
                  bool return_hc = false, bool packed_direct = false, bool draft_seed_graph = false,
                  bool tokens_only = false) const {
        if (packed_int4_) {
            batch.packed_compressor_projection = true;
            batch.fuse_c4_index_key = env_enabled("INFINILM_DSV4_FUSED_C4_INDEX_KEY");
            batch.fuse_q_lora_quant = env_enabled("INFINILM_DSV4_FUSE_Q_LORA_QUANT");
            const size_t rows = ids->numel();
            batch.joined_decode_qkv = env_enabled("INFINILM_DSV4_GRAPH_QKV_JOIN");
            batch.c4_decode_row_shard = !batch.c4_sequential && batch.c4_query_begin == 0 && (rows <= kV4TensorParallelSize || rows % kV4TensorParallelSize == 0) && env_enabled("INFINILM_DSV4_C4_DECODE_ROW_SHARD");
        }
        // The provider accepts separate sequence indices for each query row.
        // Batch token-local work and TP transfers without merging cache ownership.
        if (packed_int4_ && ids->numel() > 1) {
            batch.packed_collectives = true;
            batch.packed_moe_gate = true;
            batch.batch_decode_wo_a = true;
            batch.packed_logits_matrix = true;
        }
        const bool shard_greedy = tokens_only && (greedy || packed_direct || cfg_.is_mtp)
                               && batch.packed_collectives && batch.packed_logits_matrix && !draft_seed_graph
                               && packed_int4_
                               && env_enabled("INFINILM_DSV4_SHARD_GREEDY");
        // Packed NextN has one SWA layer. Its attention, cache destinations,
        // projections, experts and collectives use per-row metadata. Only
        // sampling depends on which rows end a request. Keep the real spans
        // outside the graph so variable accept masks can share one recording.
        std::vector<size_t> draft_offsets;
        if (shard_greedy && classic_mtp && cfg_.is_mtp && !return_hc
            && ids->numel() > 1 && batch.query_offsets.size() != ids->numel() + 1
            && env_enabled("INFINILM_DSV4_ROW_DRAFT")) {
            draft_offsets = std::move(batch.query_offsets);
            if (draft_offsets.size() < 2 || draft_offsets.front() != 0
                || draft_offsets.back() != ids->numel()) {
                throw std::invalid_argument("Invalid packed NextN offsets");
            }
            for (size_t i = 1; i < draft_offsets.size(); ++i) {
                if (draft_offsets[i] <= draft_offsets[i - 1]) {
                    throw std::invalid_argument("Empty packed NextN span");
                }
            }
            batch.query_offsets.resize(ids->numel() + 1);
            for (size_t i = 0; i <= ids->numel(); ++i) {
                batch.query_offsets[i] = i;
            }
        }
        const unsigned phase = unsigned(batch.close4) + 2 * unsigned(batch.close128);
        // Alternating between sequential and scored C4 contexts otherwise
        // evicts the previous verification graphs. Each bank still checks
        // the actual metadata layout and the same cross-rank vote.
        const bool keep_scored = packed_int4_ && classic_mtp && packed_direct
                              && cfg_.classic_mtp_target && !cfg_.is_mtp
                              && !batch.deferred && !batch.c4_sequential
                              && env_enabled("INFINILM_DSV4_KEEP_C4_GRAPHS");
        auto &short_plans = keep_scored           ? scored_verify_plans_[unsigned(batch.c128_state_only)]
                          : batch.deferred        ? phase_plans_[phase]
                          : batch.c128_state_only ? c128_state_only_decode_plans_
                                                  : (draft_seed_graph ? draft_seed_decode_plans_.at(ids->numel() - 2)
                                                                      : (classic_mtp ? mtp_decode_plans_ : decode_plans_));
        const bool retain_draft_shapes = classic_mtp && cfg_.is_mtp && !draft_seed_graph
                                      && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED")
                                      && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PLAN_CACHE");
        const bool retain_target_shapes = classic_mtp && packed_direct && cfg_.classic_mtp_target
                                       && env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PACKED")
                                       && env_enabled("INFINILM_MTP_GRAPH_C3_TARGET_PLAN_CACHE");
        // Draft and Target have separate model instances. Bound the larger Target plans.
        // A verification batch may close different numbers of C128 windows
        // on successive steps. Its compact source tensors use power-of-two
        // capacities. Do not let the common sizes evict each other every step.
        const bool compact_plans = classic_mtp && packed_direct && batch.stage_c128 && batch.close128;
        // Each metadata-width bucket has its own bounded 32-slot vote.
        // A single 64-entry bank would overflow common_decode_slots' mask.
        const bool scored_draft = retain_draft_shapes && packed_int4_ && !batch.c4_sequential
                               && env_enabled("INFINILM_DSV4_KEEP_C4_GRAPHS");
        // Separate 1-, 2- and 8-owner plans from the usual buckets. The four
        // combinations of C4 scoring and C128 updates have different metadata.
        // The Draft model owns its own plan array. Do not alias compact or
        // variable-shape Target plans that also use this storage.
        const bool single_pair = target_pad_owners_ && ids->numel() == 2 && env_enabled("INFINILM_DSV4_SMALL_PAIR");
        const bool small_pair = target_pad_owners_ && ids->numel() == 4 && env_enabled("INFINILM_DSV4_SMALL_PAIR");
        const bool mid_pair = target_pad_owners_ > 8 && ids->numel() == 16
                           && env_enabled("INFINILM_DSV4_MID_VERIFY");
        const bool mid_plan = packed_int4_ && classic_mtp && packed_direct && !cfg_.is_mtp
                           && (single_pair || small_pair || mid_pair)
                           && !retain_target_shapes && !batch.stage_c128
                           && env_enabled("INFINILM_DSV4_K1_TAIL");
        const size_t mid_slot = (single_pair ? 8u : small_pair ? 4u : 0u)
                                + 2 * unsigned(!batch.c4_sequential) + unsigned(batch.c128_state_only);
        auto *plans = mid_plan ? &packed_mtp_decode_plans_[mid_slot]
                    : scored_draft ? scored_draft_plans_.data()
                    : retain_draft_shapes || retain_target_shapes || compact_plans
                        ? packed_mtp_decode_plans_.data()
                        : short_plans.data();
        const size_t draft_slots = env_enabled("INFINILM_MTP_GRAPH_C3_DRAFT_PLAN_CACHE_32")
                                     ? packed_mtp_decode_plans_.size()
                                     : 16;
        const size_t plan_count = mid_plan ? 1
                                : retain_draft_shapes  ? draft_slots
                                : retain_target_shapes ? (target_pad_owners_ ? 2 : 6)
                                : compact_plans        ? 4
                                                       : short_plans.size();
        auto &recent = plans[0];
        const auto incoming = batch.tensors();
        const bool twelve_rows = ids->numel() == 12;
        const std::array short_kernel_modes{
            env_enabled("INFINIOPS_V4_C128_POOL_SHORT"),
            env_enabled("INFINI_HYGON_MOE_Q4_GROUP"),
            env_enabled("INFINIOPS_V4_I8_PROJECTION_Q4"),
            twelve_rows && env_enabled("INFINI_HYGON_MOE_M12_GROUP"),
            twelve_rows && env_enabled("INFINIOPS_V4_I8_PROJECTION_M12"),
            ids->numel() == 9 && env_enabled("INFINI_HYGON_MOE_M9_GROUP"),
        };
        // Captured request-local slices use the full vector of row boundaries.
        auto matches = [&](const std::optional<DecodePlan> &plan) {
            if (!plan
                || plan->batch.packed_decode_inputs != batch.packed_decode_inputs
                || plan->shard_greedy != shard_greedy
                || plan->greedy != greedy
                || plan->return_hc != return_hc
                || plan->batch.packed_decode_collectives != batch.packed_decode_collectives
                || plan->batch.direct_decode_wo_a != batch.direct_decode_wo_a
                || plan->batch.batch_decode_wo_a != batch.batch_decode_wo_a
                || plan->batch.joined_decode_qkv != batch.joined_decode_qkv
                || plan->batch.joined_qkv_scale_first != batch.joined_qkv_scale_first
                || plan->batch.tile_verify_projections != batch.tile_verify_projections
                || plan->batch.fuse_q_lora_quant != batch.fuse_q_lora_quant
                || plan->batch.matrix_wq_b != batch.matrix_wq_b
                || plan->batch.native_attention_matrix != batch.native_attention_matrix
                || plan->batch.packed_logits_matrix != batch.packed_logits_matrix
                || plan->batch.vector_attention_rms != batch.vector_attention_rms
                || static_cast<bool>(plan->batch.packed_decode_metadata) != static_cast<bool>(batch.packed_decode_metadata)
                || plan->batch.packed_moe_gate != batch.packed_moe_gate
                || plan->batch.packed_compressor_projection != batch.packed_compressor_projection
                || (batch.direct_decode_wo_a && batch.packed_decode_mla && plan->batch.uniform_decode_positions != batch.uniform_decode_positions)
                || plan->batch.packed_decode_mla != batch.packed_decode_mla
                || plan->batch.partial_decode_mla_rows != batch.partial_decode_mla_rows
                || plan->batch.packed_all_flashmla != batch.packed_all_flashmla
                || plan->batch.c128_state_only != batch.c128_state_only
                || plan->batch.tile_verify_shared_expert != batch.tile_verify_shared_expert
                || plan->batch.tile_verify_routed_experts != batch.tile_verify_routed_experts
                || plan->batch.verify_mla_tile != batch.verify_mla_tile
                || plan->batch.grouped_verify_mla != batch.grouped_verify_mla
                || plan->batch.packed_c4_flashmla != batch.packed_c4_flashmla
                || plan->batch.c4_decode_row_shard != batch.c4_decode_row_shard
                || plan->batch.c4_decode_score_shard != batch.c4_decode_score_shard
                || plan->batch.fuse_c4_index_key != batch.fuse_c4_index_key
                || plan->batch.short_context_engine != batch.short_context_engine
                || plan->batch.c4_sequential != batch.c4_sequential
                || plan->batch.c4_query_begin != batch.c4_query_begin
                || plan->batch.query_offsets != batch.query_offsets
                || plan->batch.packed_shared_constants != batch.packed_shared_constants
                || plan->batch.short_c4_index != batch.short_c4_index
                || plan->batch.packed_collectives != batch.packed_collectives
                || plan->batch.draft_span_mhc != batch.draft_span_mhc
                || plan->batch.packed_mhc_pre != batch.packed_mhc_pre
                || plan->batch.batched_decode_mhc_pre != batch.batched_decode_mhc_pre
                || plan->batch.share_flashmla_schedule != batch.share_flashmla_schedule
                || plan->batch.reuse_c4_flashmla_schedule != batch.reuse_c4_flashmla_schedule
                || plan->short_kernel_modes != short_kernel_modes
                || ids->shape() != plan->ids->shape()
                || ids->dtype() != plan->ids->dtype()) {
                return false;
            }
            if (plan->batch.stage_c128 != batch.stage_c128 || (batch.stage_c128 && plan->batch.close128 != batch.close128)) {
                return false;
            }
            if (classic_mtp) {
                if (static_cast<bool>(plan->target_hc) != static_cast<bool>(target_hc)) {
                    return false;
                }
                if (target_hc && (plan->target_hc->shape() != target_hc->shape() || plan->target_hc->dtype() != target_hc->dtype())) {
                    return false;
                }
            }
            const auto held = plan->batch.tensors();
            for (size_t i = 0; i < held.size(); ++i) {
                if ((*held[i])->shape() != (*incoming[i])->shape() || (*held[i])->dtype() != (*incoming[i])->dtype()) {
                    return false;
                }
            }
            return true;
        };

        // Collectives must replay graphs from the same capture on every rank.
        // All ranks agree on the slot before moving it or issuing a capture.
        unsigned local_slots = 0;
        for (size_t index = 0; index < plan_count; ++index) {
            if (matches(plans[index])) {
                local_slots |= 1u << index;
            }
        }
        const unsigned common_slots = barrier.common_decode_slots(local_slots);
        if (common_slots) {
            size_t selected = 0;
            while (!(common_slots & (1u << selected))) {
                ++selected;
            }
            // Every rank promotes the same slot and keeps the others in LRU order.
            std::rotate(plans, plans + selected, plans + selected + 1);
            if (!batch.packed_decode_inputs) {
                recent->ids->copy_from(rt, ids);
            }
            if (batch.packed_decode_metadata) {
                if (!batch.packed_decode_inputs) {
                    recent->batch.position->copy_from(rt, batch.position);
                }
                recent->batch.packed_decode_metadata->copy_from(rt, batch.packed_decode_metadata);
            } else {
                const auto held = recent->batch.tensors();
                for (size_t i = 0; i < held.size(); ++i) {
                    Tensor dest = *held[i];
                    dest->copy_from(rt, *incoming[i]);
                }
            }
            if (target_hc) {
                recent->target_hc->copy_from(rt, target_hc);
            }
            // Direct verification has a mandatory graph validation vote
            // below. It already waits for the last worker to prepare inputs.
            if (!packed_direct) {
                barrier.wait();
            }
        } else {
            // During a shrinking verification batch, keep the larger
            // steady-state plan and recycle the other slot for the tail.
            // All ranks have identical plan ordering after the rendezvous.
            if (plan_count == 2 && classic_mtp && packed_direct && !cfg_.is_mtp
                && packed_int4_
                && env_enabled("INFINILM_DSV4_KEEP_LARGE_PLAN") && plans[0] && plans[1]
                && plans[1]->ids->numel() > plans[0]->ids->numel()
                && plans[1]->ids->numel() > ids->numel()) {
                std::swap(plans[0], plans[1]);
            }
            plans[plan_count - 1].reset();
            // Keep the recorded pointers independent of caller-owned inputs.
            // Packed IDs and positions already alias plan-owned storage.
            if (!batch.packed_decode_inputs) {
                ids = copy_graph_tensor(rt, ids);
                batch.position = copy_graph_tensor(rt, batch.position);
            } else if (env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG") && cfg_.is_mtp) {
                std::fprintf(stderr, "DSV4_DRAFT_PACK_INPUTS rows=%zu\n", ids->numel());
            }
            // Keep constant shared-expert routes outside the lifetime of an individual Graph.
            if (!classic_mtp && batch.packed_decode && ids->numel() > 1) {
                batch.shared_expert_route = decode_shared_expert_route(rt, ids->numel());
            }
            DecodePlan candidate{std::move(ids), std::move(batch), copy_graph_tensor(rt, target_hc), {}, {}, {}, greedy, return_hc, shard_greedy, short_kernel_modes, {}};
            barrier.wait();
            rt.startGraphRecording(true);
            try {
                if (candidate.batch.share_flashmla_schedule || candidate.batch.packed_all_flashmla || candidate.batch.grouped_verify_mla) {
                    auto &stable = candidate.batch;
                    const auto swa_width = stable.swa_indices->size(1);
                    for (const auto ratio : cfg_.ratios) {
                        auto &schedule = stable.flashmla_schedules[flashmla_schedule_index(ratio)];
                        if (schedule) {
                            continue;
                        }
                        const auto extra_lengths = ratio == 4   ? stable.c4_sparse_lengths
                                                 : ratio == 128 ? stable.c128_lengths
                                                                : Tensor{};
                        const auto extra_width = ratio == 4   ? kC4IndexTopK
                                               : ratio == 128 ? stable.c128_indices->size(1)
                                                              : 0;
                        const auto rows = stable.swa_lengths->size(0);
                        const auto prepare = [&](RequestRows part) {
                            ++candidate.flashmla_schedules_prepared;
                            return prepare_sparse_mla_schedule(rt, part.slice(stable.swa_lengths),
                                                               swa_width, part.slice(extra_lengths), extra_width);
                        };
                        schedule = prepare({0, stable.grouped_verify_mla ? std::min(stable.verify_mla_tile, rows) : rows});
                        if (stable.grouped_verify_mla) {
                            for (size_t first = stable.verify_mla_tile; first < rows; first += stable.verify_mla_tile) {
                                stable.verify_tail_schedules.at(first / stable.verify_mla_tile - 1)[flashmla_schedule_index(ratio)]
                                    = prepare({first, std::min(stable.verify_mla_tile, rows - first)});
                            }
                        }
                    }
                }
                if (candidate.batch.packed_c4_flashmla) {
                    auto &stable = candidate.batch;
                    auto &c4_schedule = stable.flashmla_schedules[flashmla_schedule_index(4)];
                    if (!c4_schedule) {
                        c4_schedule = prepare_sparse_mla_schedule(
                            rt, stable.swa_lengths, stable.swa_indices->size(1),
                            stable.c4_sparse_lengths, kC4IndexTopK);
                        ++candidate.flashmla_schedules_prepared;
                    }
                } else if (candidate.batch.reuse_c4_flashmla_schedule) {
                    auto &stable = candidate.batch;
                    // C4 keeps one-query partitions. Every C4 layer sees the same
                    // lengths, so each request can reuse its own scheduler output.
                    static_assert(kC4IndexTopK == C4SequentialIndex::kMaxCandidates);
                    const auto swa_width = stable.swa_indices->size(1);
                    stable.c4_flashmla_schedules.reserve(stable.swa_lengths->size(0));
                    for_each_request(stable.query_offsets, [&](const RequestRows &part) {
                        stable.c4_flashmla_schedules.push_back(prepare_sparse_mla_schedule(
                            rt, part.slice(stable.swa_lengths), swa_width,
                            part.slice(stable.c4_sparse_lengths), kC4IndexTopK));
                    });
                }
                auto recorded = forward_logits(
                    rt, candidate.ids, candidate.batch, candidate.target_hc, return_hc, draft_seed_graph,
                    &candidate.packed_mhc_calls, false, shard_greedy);
                candidate.logits = std::move(recorded.logits);
                candidate.hidden_states = std::move(recorded.hidden_states);
                if (packed_int4_ && shard_greedy) {
                    candidate.sampled_ids = std::move(recorded.model_sampled_ids);
                } else if (greedy && sampling_rank_) {
                    const size_t rows = candidate.logits->size(1);
                    candidate.sampled_ids = Tensor::empty(rt, {rows}, DataType::kInt64);
                    const auto scores = candidate.logits->view({rows, cfg_.vocab});
                    for (size_t row = 0; row < rows; ++row) {
                        execution::submit<infini::ops::Argmax>(
                            rt, execution::RecordingPolicy::DeviceOnly,
                            infini::ops::Argmax::DefaultConfig(rt.device().type()),
                            scores->narrow({{0, row, 1}})->view({cfg_.vocab}), std::optional<int64_t>{}, false,
                            candidate.sampled_ids->narrow({{0, row, 1}})->view({}));
                    }
                }
                // No rank may allocate or synchronously upload descriptor
                // metadata while a peer is capturing on DTK.
                barrier.wait();
                candidate.graph = rt.stopGraphRecording();
                barrier.wait();
            } catch (...) {
                rt.cancelGraphRecording();
                throw;
            }
            std::rotate(plans, plans + plan_count - 1, plans + plan_count);
            recent = std::move(candidate);
        }
        auto report = recent->graph->execution_report();
        const bool device_only = report.device_graph_segments == 1 && report.host_segments == 0;
        if (packed_direct && !barrier.common_decode_slots(device_only ? 1u : 0u)) {
            throw std::runtime_error("Packed direct MTP requires one device Graph on every TP rank");
        }
        recent->graph->run();
        if (sampling_rank_ && env_enabled("INFINILM_DSV4_GRAPH_PLAN_LOG")) {
            std::fprintf(stderr, "DSV4_DECODE_PLAN %s rows=%zu slots=%zu operators=%zu "
                                 "page_width=%zu c128_width=%zu c4_sequential=%d "
                                 "packed_all=%d packed_mla=%d partial_mla=%u draft=%d device=%zu host=%zu c128_update_only=%d\n",
                         common_slots ? "hit" : "capture", recent->ids->numel(),
                         plan_count, report.operator_count, recent->batch.page_table->size(1),
                         recent->batch.c128_indices->size(1), static_cast<int>(recent->batch.c4_sequential),
                         static_cast<int>(recent->batch.packed_all_flashmla),
                         static_cast<int>(recent->batch.packed_decode_mla), recent->batch.partial_decode_mla_rows,
                         int(cfg_.is_mtp), size_t(report.device_graph_segments), size_t(report.host_segments),
                         int(recent->batch.c128_state_only));
        }
        // Publish a new allocation from the recording worker's stream. Its
        // return-HC completion fence runs before the Draft consumes this tensor.
        auto hidden_states = return_hc ? copy_graph_tensor(rt, recent->hidden_states) : Tensor{};
        if (classic_mtp && env_enabled("INFINILM_MTP_GRAPH_PLAN_RECEIPT")) {
            report.mtp_graph_plan = common_slots ? "hit" : "capture";
            if (packed_direct) {
                report.mtp_packed_mhc_calls = recent->packed_mhc_calls;
            }
            report.mtp_c128_state_only = recent->batch.c128_state_only;
            report.mtp_flashmla_schedules_prepared = recent->flashmla_schedules_prepared;
        }
        Output output{recent->logits, std::move(hidden_states)};
        output.model_graph_execution = std::move(report);
        output.model_sampled_ids = recent->sampled_ids;
        if (!draft_offsets.empty() && sampling_rank_) {
            // The worker stream orders these copies after graph replay.
            // Coalesce consecutive winners without reading unused proposals.
            const size_t count = draft_offsets.size() - 1;
            auto selected = Tensor::empty(rt, {count}, DataType::kInt64);
            // Uniform accepted spans can publish all winners with one
            // strided copy, as in the non-canonicalized Draft path.
            const size_t span = draft_offsets[1];
            bool uniform = true;
            for (size_t i = 1; i < count; ++i) {
                uniform &= draft_offsets[i + 1] - draft_offsets[i] == span;
            }
            if (uniform && env_enabled("INFINILM_DSV4_DRAFT_UNIFORM_TAIL")) {
                execution::submit<infini::ops::Copy>(
                    rt, execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Copy::DefaultConfig(rt.device().type()),
                    recent->sampled_ids->view({count, span})->narrow({{1, span - 1, 1}}),
                    false, selected->view({count, 1}));
                output.model_sampled_ids = std::move(selected);
                output.mtp_last_logits_used = draft_seed_graph;
                return output;
            }
            for (size_t first = 0; first < count;) {
                size_t end = first + 1;
                while (end < count && draft_offsets[end + 1] == draft_offsets[end] + 1) {
                    ++end;
                }
                execution::submit<infini::ops::Copy>(
                    rt, execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Copy::DefaultConfig(rt.device().type()),
                    recent->sampled_ids->narrow({{0, draft_offsets[first + 1] - 1, end - first}}),
                    false, selected->narrow({{0, first, end - first}}));
                first = end;
            }
            output.model_sampled_ids = std::move(selected);
        }
        output.mtp_last_logits_used = draft_seed_graph;
        return output;
    }

    V4Config cfg_;
    const bool packed_int4_ = cfg_.packed_int4;
    std::shared_ptr<Backbone> backbone_;
    std::shared_ptr<ColumnLinear> head_;
    infinicclComm_t comm_;
    const bool sampling_rank_;
    const int64_t vocab_rank_;
    mutable WindowPages window_;
    std::vector<LayerPagedCache> caches_;
    size_t target_pad_page_ = 0;
    size_t target_pad_owners_ = 0;
    bool reuse_snapshot_buffer_ = false;
    bool packed_shared_constants_prepared_ = false;
    bool draft_seed_constants_prepared_ = false;
    mutable bool prefill_workspace_pending_ = false;
    mutable size_t last_prefill_rows_ = 0;
    bool k1_graph_seed_ = false;
    // The rank worker serializes verify calls; rollback synchronizes before
    // the next request can reuse or resize this device buffer.
    mutable Tensor snapshot_backup_;
    Tensor swa_rope_, compressed_rope_;
    // These graphs hold pointers to this model instance's current KV cache.
    // The two most recent shapes cover both sides of adjacent page boundaries.
    mutable RoutedExperts decode_shared_experts_{};
    mutable std::array<std::array<std::optional<DecodePlan>, 2>, 4> phase_plans_;
    mutable std::array<std::optional<DecodePlan>, 2> decode_plans_;
    mutable std::array<std::optional<DecodePlan>, 2> mtp_decode_plans_;
    mutable std::array<std::optional<DecodePlan>, 32> packed_mtp_decode_plans_;
    mutable std::array<std::optional<DecodePlan>, 32> scored_draft_plans_;
    // State-only and publishing graphs have different operator lists.
    mutable std::array<std::optional<DecodePlan>, 2> c128_state_only_decode_plans_;
    mutable std::array<std::array<std::optional<DecodePlan>, 2>, 2> scored_verify_plans_;
    // q2, q3 and q4 repair plans do not evict the proposal plans or one another.
    mutable std::array<std::array<std::optional<DecodePlan>, 2>, 3> draft_seed_decode_plans_;
};

} // namespace

std::shared_ptr<config::ModelConfig> configure_channel(std::shared_ptr<config::ModelConfig> config) {
    return create_deepseek_v4_model_config(std::move(config));
}

std::shared_ptr<InfinilmModel> create_channel(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                              engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                              layers::moe::EPConfig ep, bool /*use_mla*/) {
    return std::make_shared<DeepseekV4ForCausalLM>(runtime, std::move(config), rank, backend, ep);
}

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(deepseek_v4_mtp, DeepseekV4ForCausalLM,
                                           create_deepseek_v4_mtp_model_config);
} // namespace infinilm::models::deepseek_v4
