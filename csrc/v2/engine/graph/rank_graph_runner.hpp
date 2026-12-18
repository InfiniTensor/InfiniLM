#pragma once

#include "../execution_ticket.hpp"
#include "../expert_parallel.hpp"
#include "capture_plan.hpp"
#include "engine/compiler/graph_compiler.hpp"
#include "engine/compiler/prepare_state_guard.hpp"
#include "layers/moe/fused_moe.hpp"
#include "padded_prefill.hpp"
#include "piecewise_prefill.hpp"
#include "prefill_body.hpp"
#if __has_include(<base/hygon_moe_policy.h>)
#include <base/hygon_moe_policy.h>
#endif
#include <cstdlib>
#include <map>
#include <spdlog/spdlog.h>

namespace infinilm::v2 {
// Decode uses exact shapes. Prefill may opt into padded full-body capture.
class RankGraphRunner {
    using Shape = GraphShape;
    using Graph = execution::graph::Graph;
    using Tensor = runtime::Tensor;
    struct Plan {
        std::shared_ptr<runtime::Memory> arena;
        std::shared_ptr<Graph> graph;
        Tensor result;
        std::shared_ptr<PiecewisePrefill> piecewise;
        size_t width;
        size_t padded_rows{};
        size_t hits{};
    };
    std::map<size_t, std::unique_ptr<layers::moe::FusedMoE>> capture_runners_;
    std::map<Shape, Plan> plans_;
    size_t width_{};
    size_t row_capacity_{};
    size_t scratch_page_{};
    PaddedPrefillInputs padded_inputs_;
    bool padded_full_{};
    std::unique_ptr<PrefillBody> prefill_body_;

public:
    RankGraphRunner(InfinilmModel &model, runtime::Runtime &rt, global_state::ForwardContext &ctx, ::infinilm::engine::RankBarrier &ranks,
                    size_t tp_size, const GraphCaptureOptions &graphs) : padded_full_(graphs.padded_full) {
        const auto *cfg = dynamic_cast<const cache::PagedKVCacheConfig *>(model.get_cache_config());
        if (!cfg || !model.supports_kv_only_prepare()) {
            throw std::invalid_argument("V2 CUDA graphs require an ordinary paged KV model");
        }
        const size_t pages = cfg->num_blocks(), page = cfg->block_size();
        scratch_page_ = pages - 1;
        width_ = graph_page_table_width(model.get_model_config()->get<size_t>("max_position_embeddings"), page, pages);
        size_t initial_free{}, total{};
        INFINILM_CHECK_ERROR(infini::rt::runtime::MemGetInfo(&initial_free, &total));
        const auto requested_limit = graphs.decode_limit();
        const auto groups = active_experts ? active_experts->rank.tp_size / active_experts->attention_tp : 1;
        if (active_experts && (graphs.padded_full || !graphs.prefill_tokens.empty())) {
            throw std::invalid_argument("DP+EP supports decode graphs only");
        }
        size_t limit = requested_limit.value_or(auto_decode_graph_limit(total >> 20, tp_size));
        if (active_experts && !requested_limit) {
            // All nodes must capture identical plans, independent of local memory tiers.
            limit = cfg->max_batch_size();
        } else if (!requested_limit && tp_size > 1) {
            // Heterogeneous TP ranks must agree on every NCCL capture.
            for (size_t tier : {512, 256, 160, 48, 32, 8}) {
                if (ranks.all(limit >= tier)) {
                    limit = tier;
                    break;
                }
            }
        }
        // Graph coverage is independent of scheduler capacity. By default
        // keep the direct-route limit to bound graph-pinned workspaces.
        const auto &config = *model.get_model_config();
        if (config.get<std::string>("model_type") == "qwen3_moe") {
#if __has_include(<base/hygon_moe_policy.h>)
            const auto topk = config.get<size_t>("num_experts_per_tok");
            const auto local_experts = config.get<size_t>("num_experts") / (active_experts ? active_experts->rank.tp_size : 1);
            // Dense EP sees all groups' routes but only this rank's weights.
            auto routes = infini::ops::hygon_moe::SparseRouteLimit(local_experts) / groups;
#ifdef INFINIOPS_HYGON_MOE_GROUPED_CAPTURE
            // One tile per route is the worst case for the GEMM grid's Y
            // dimension. Only expand coverage on explicit request, and only
            // for the bias-free BF16 path with a compatible AOT provider.
            if (requested_limit && config.get_dtype() == runtime::DataType::kBFloat16 && infini::ops::hygon_moe::HasGroupedCapture() && infini::ops::hygon_moe::GroupedShape(config.get<size_t>("hidden_size"), config.get<size_t>("moe_intermediate_size"), config.get_or<size_t>("moe_align_block_size", 16))) {
                routes = 65535 / groups;
            }
#endif
            if (!topk || topk > routes) {
                throw std::invalid_argument("Invalid Qwen3 MoE route count for decode graphs");
            }
            limit = std::min(limit, routes / topk);
#else
            throw std::invalid_argument("Qwen3 MoE graphs require InfiniOps with Hygon sparse decode support");
#endif
        }
        // Warmup and recording use the same rank-local dispatcher. Its
        // workspace is reused in stream order; weights still belong to each
        // layer. Restore the ordinary EP context even if capture fails.
        std::optional<ExpertParallel> capture;
        std::optional<ExpertScope> scope_ep;
        if (active_experts && active_experts->graph_comm) {
            capture.emplace(*active_experts);
            capture->rank.comm = capture->rank.world_comm = capture->graph_comm;
            scope_ep.emplace(&*capture);
        }
        const auto usable = pages - size_t(padded_full_ || active_experts);
        const auto cap = std::min({usable, cfg->max_batch_size(), limit});
        row_capacity_ = std::min(usable, cfg->max_batch_size());
        auto descriptors = graph_capture_plan(cap, std::getenv("INFINILM_V2_GRAPH_SHAPES"), graphs.decode_sizes);
        const auto prefill_tokens = normalized_prefill_tokens(graphs.prefill_tokens);
        for (auto n : prefill_tokens) {
            descriptors.emplace_back(0, n);
        }
        if (!prefill_tokens.empty()) {
            prefill_body_ = std::make_unique<PrefillBody>(model, rt);
        }
        spdlog::info("V2 graph coverage: scheduler_rows={} graph_max_bs={} policy={} shapes={} page_size={} table_width={}", cfg->max_batch_size(), cap, requested_limit ? "explicit" : "auto", descriptors.size(), page, width_);
        auto free_bytes = [] {
            size_t free{}, total{};
            INFINILM_CHECK_ERROR(infini::rt::runtime::MemGetInfo(&free, &total));
            return free;
        };

        const auto budget = std::getenv("INFINILM_V2_GRAPH_BUDGET_MIB");
        const size_t budget_mib = budget ? positive_graph_parameter(budget) : 0;
        // RCCL network queues must not switch back to eager operations
        // after the first replay. Warm up every bucket before recording any.
        auto prepare = [&](Shape shape, bool warm_only) {
            const auto [key_rows, tokens] = shape;
            if (capture) {
                if (warm_only) {
                    capture_runners_.emplace(tokens, std::make_unique<layers::moe::FusedMoE>(
                                                         rt, model.get_model_config(), capture->rank, capture->placement, 0));
                }
                capture->capture_runner = capture_runners_.at(tokens).get();
            }
            if (active_experts) {
                active_experts->tokens.assign(groups, tokens);
                active_experts->global_has_prefill = false;
            }
            const bool full_bucket = !key_rows && padded_full_;
            auto piece = key_rows || full_bucket ? nullptr : std::make_shared<PiecewisePrefill>();
            const auto rows = key_rows ? key_rows : full_bucket ? std::min({row_capacity_ + 1, tokens - 1, pages})
                                                                : size_t{1};
            const size_t longest = (tokens + rows - 1) / rows;
            const auto page_count = [page](size_t n) { return (n + page - 1) / page; };
            const size_t more = tokens % rows;
            const size_t touched = more * page_count(longest) + (rows - more) * page_count(tokens / rows);
            const size_t width = !key_rows ? std::max(width_, page_count(tokens)) : width_;
            if (page_count(longest) > width || touched > pages) {
                throw std::invalid_argument("V2 graph warmup exceeds paged KV capacity");
            }
            ::infinilm::engine::PrepareStateGuard restore(rt, ctx, ::infinilm::engine::paged_prepare_views(rt, ctx, pages, page, touched, std::min(page, longest)));
            std::vector<int64_t> ids(tokens, 0), pos(tokens), slots(tokens);
            std::vector<int32_t> past(rows, 0), lengths(rows), offsets(rows + 1), table(rows * width, -1);
            size_t first_page = 0;
            for (size_t r = 0; r < rows; ++r) {
                lengths[r] = static_cast<int32_t>(tokens / rows + (r < tokens % rows));
                offsets[r + 1] = offsets[r] + lengths[r];
                const auto blocks = page_count(lengths[r]);
                for (size_t p = 0; p < blocks; ++p) {
                    table[r * width + p] = static_cast<int32_t>(first_page + p);
                }
                for (int32_t j = 0; j < lengths[r]; ++j) {
                    pos[offsets[r] + j] = j;
                    slots[offsets[r] + j] = first_page * page + j;
                }
                first_page += blocks;
            }
            auto host = [](auto &v, runtime::Shape shape) -> std::optional<Tensor> {
                return Tensor::from_blob(v.data(), shape, sizeof(v[0]) == 8 ? runtime::DataType::kInt64 : runtime::DataType::kInt32, runtime::Device{runtime::Device::Type::kCpu});
            };
            std::array<std::optional<Tensor>, 8> h{host(ids, {1, tokens}), host(pos, {tokens}), host(past, {rows}), host(lengths, {rows}), host(offsets, {rows + 1}), host(offsets, {rows + 1}), host(table, {rows, width}), host(slots, {tokens})};
            RankTicket dummy;
            try {
                auto v = dummy.stage(rt, {&h[0], &h[1], &h[2], &h[3], &h[4], &h[5], &h[6], &h[7]}, {}, {}, *h[6], {}, width, piece ? std::min(row_capacity_, tokens - 1) : 0);
                InfinilmModel::Input input{};
                input.input_ids = v[0];
                input.position_ids = v[1];
                input.past_sequence_lengths = v[2];
                input.total_sequence_lengths = v[3];
                input.input_offsets = v[4];
                input.cu_seqlens = v[5];
                input.block_tables = v[6];
                input.slot_mapping = v[7];
                ctx.attn_metadata = {v[2], v[3], v[4], v[5], v[6], v[7], tokens, width * page};
                // NCCL warmup, capture, and first replay must be collective on the same ranks.
                ranks.wait();
                if (warm_only || !capture) {
                    (void)model.forward(input, ctx);
                    rt.syncStream();
                    if (warm_only) {
                        restore.restore();
                        spdlog::info("V2 EP graph warmup complete rows={}", rows);
                        return;
                    }
                }
                ::infinilm::engine::GraphRecordingGuard recording(rt);
                PiecewisePrefill::Scope scope(piece.get());
                auto output = !key_rows ? prefill_body_->forward(input, ctx) : model.forward(input, ctx).logits;
                ranks.wait();
                auto graph = recording.finish();
                const auto report = graph->execution_report();
                if (!report.device_graph_segments || report.host_segments) {
                    throw std::runtime_error("V2 full capture did not produce a device-only graph: " + report.fallback_reason);
                }
                auto result = execution::graph::GraphTensor(rt, output, execution::graph::GraphTensor::SnapshotPolicy::kBlob);
                ranks.wait();
                if (piece) {
                    piece->run(rt, *graph, v, longest, longest);
                } else {
                    graph->run();
                }
                rt.syncStream();
                restore.restore();
                spdlog::info("V2 captured {} rows={} tokens={} segments={} input_bytes={}", rows == tokens ? "decode" : "extend", rows, tokens, report.device_graph_segments, dummy.gpu->size());
                if (piece) {
                    spdlog::info("V2 piecewise prefill bucket tokens={} attention_boundaries={}", tokens, piece->boundaries());
                }
                plans_.emplace(Shape{key_rows, tokens}, Plan{dummy.gpu, std::move(graph), std::move(result), std::move(piece), width, full_bucket ? rows : 0});
                const size_t remaining = free_bytes();
                const auto used = initial_free - std::min(initial_free, remaining);
                spdlog::info("V2 graph startup device memory delta={:.1f} MiB after rows={} tokens={}", used / 1048576.0, rows, tokens);
                if (budget_mib && used / 1048576.0 > budget_mib) {
                    throw std::runtime_error("V2 graph startup exceeded INFINILM_V2_GRAPH_BUDGET_MIB; reduce capture shapes");
                }
            } catch (...) {
                ranks.abort(std::current_exception());
                // The warmup ticket owns an asynchronous upload source. Drain
                // even when forward or recording fails before its normal fence.
                try {
                    rt.syncStream();
                } catch (...) { std::terminate(); }
                throw;
            }
        };
        if (capture) {
            for (auto shape : descriptors) {
                prepare(shape, true);
            }
        }
        for (auto shape : descriptors) {
            prepare(shape, false);
        }
    }

    size_t decode_bucket(size_t rows) const {
        auto it = plans_.lower_bound({rows, rows});
        return it != plans_.end() && it->first.first == it->first.second ? it->first.first : 0;
    }

    Tensor replay(runtime::Runtime &rt, RankTicket &ticket, const RankTicket::Fields &fields,
                  const Tensor &previous, const ExecutionTicket &batch, Graph::ExecutionReport &report) {
        auto shape = Shape{fields[3]->value()->numel(), fields[0]->value()->numel()};
        auto it = plans_.find(shape);
        if ((it == plans_.end() || fields[6]->value()->size(1) > width_) && shape.first < shape.second && shape.first <= row_capacity_) {
            it = plans_.find({0, shape.second});
            if (padded_full_) {
                it = plans_.lower_bound({0, shape.second});
                while (it != plans_.end() && it->first.first == 0 && (fields[6]->value()->size(1) > it->second.width || shape.first > it->second.padded_rows || (shape.second < it->first.second && shape.first == it->second.padded_rows))) {
                    ++it;
                }
                if (it != plans_.end() && it->first.first != 0) {
                    it = plans_.end();
                }
            }
        }
        if (it == plans_.end() || fields[6]->value()->size(1) > it->second.width) {
            return {};
        }
        auto &plan = it->second;
        auto physical = plan.padded_rows ? padded_inputs_.pack(fields, it->first.second, plan.padded_rows, plan.width, scratch_page_) : fields;
        auto v = ticket.stage(rt, physical, previous, batch.source_rows, batch.source_table, plan.arena, plan.width, plan.piecewise ? row_capacity_ : 0);
        ticket.padded_prefill_graph = plan.padded_rows != 0;
        if (plan.piecewise) {
            const auto *offsets = reinterpret_cast<const int32_t *>(fields[4]->value()->data());
            const auto *lengths = reinterpret_cast<const int32_t *>(fields[3]->value()->data());
            int32_t max_q = 0;
            for (size_t i = 0; i < shape.first; ++i) {
                max_q = std::max(max_q, offsets[i + 1] - offsets[i]);
            }
            plan.piecewise->run(rt, *plan.graph, v, max_q, *std::max_element(lengths, lengths + shape.first));
        } else {
            plan.graph->run();
        }
        report = plan.graph->execution_report();
        if (plan.piecewise) {
            report.device_graph_segments += plan.piecewise->boundaries();
        }
        if (!plan.hits++) {
            spdlog::info("V2 first CUDA graph replay rows={} tokens={}", shape.first, shape.second);
        }
        auto result = plan.result->resume_from_blob_(rt);
        if (plan.padded_rows) {
            return prefill_body_->project(rt, result, v[4]->narrow({{0, 0, shape.first + 1}}));
        }
        return plan.piecewise ? prefill_body_->project(rt, result, v[4]) : result;
    }
};
} // namespace infinilm::v2
