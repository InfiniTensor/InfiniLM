#pragma once

#include "../execution_ticket.hpp"
#include "engine/compiler/graph_compiler.hpp"
#include "engine/compiler/prepare_state_guard.hpp"
#include <charconv>
#include <map>
#include <set>
#include <spdlog/spdlog.h>
#include <sstream>

namespace infinilm::v2 {
// Keep both axes exact. Padding live decode into a different GEMM/attention
// shape changed greedy IDs on a real-weight mixed regression.
class RankGraphRunner {
    using Shape = std::pair<size_t, size_t>;
    using Graph = execution::graph::Graph;
    using Tensor = runtime::Tensor;
    struct Plan {
        std::shared_ptr<runtime::Memory> arena;
        std::shared_ptr<Graph> graph;
        Tensor logits;
        size_t hits{};
    };
    std::map<Shape, Plan> plans_;
    size_t width_{};

    static size_t positive(std::string_view s) {
        size_t n{};
        auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
        if (ec != std::errc{} || p != s.data() + s.size() || !n) {
            throw std::invalid_argument("V2 graph shapes must be positive rows:tokens");
        }
        return n;
    }

    static std::set<Shape> shapes(size_t max_rows) {
        std::set<Shape> out;
        if (auto value = std::getenv("INFINILM_V2_GRAPH_SHAPES")) {
            std::stringstream list(value);
            std::string item;
            while (std::getline(list, item, ',')) {
                auto colon = item.find(':');
                if (colon == std::string::npos) {
                    throw std::invalid_argument("V2 graph shape requires rows:tokens");
                }
                auto r = positive(std::string_view(item).substr(0, colon));
                auto t = positive(std::string_view(item).substr(colon + 1));
                if (r > max_rows || t < r || t > INT32_MAX) {
                    throw std::invalid_argument("V2 graph shape outside configured capacity");
                }
                out.emplace(r, t);
            }
        } else {
            const auto r = std::min<size_t>(max_rows, 8);
            if (r) {
                out.emplace(r, r);
            }
        }
        if (out.empty()) {
            throw std::invalid_argument("no eligible V2 graph shapes");
        }
        return out;
    }

public:
    RankGraphRunner(InfinilmModel &model, runtime::Runtime &rt, global_state::ForwardContext &ctx, ::infinilm::engine::RankBarrier &ranks) {
        const auto *cfg = dynamic_cast<const cache::PagedKVCacheConfig *>(model.get_cache_config());
        if (!cfg || !model.supports_kv_only_prepare()) {
            throw std::invalid_argument("V2 CUDA graphs require an ordinary paged KV model");
        }
        const size_t pages = cfg->num_blocks(), page = cfg->block_size();
        width_ = std::min<size_t>(pages, 16);
        const auto descriptors = shapes(std::min(pages, cfg->max_batch_size()));
        auto free_bytes = [] {
            size_t free{}, total{};
            INFINILM_CHECK_ERROR(infini::rt::runtime::MemGetInfo(&free, &total));
            return free;
        };
        const auto initial_free = free_bytes();
        const auto budget = std::getenv("INFINILM_V2_GRAPH_BUDGET_MIB");
        const size_t budget_mib = budget ? positive(budget) : 512;
        for (auto [rows, tokens] : descriptors) {
            const size_t longest = (tokens + rows - 1) / rows;
            const auto page_count = [page](size_t n) { return (n + page - 1) / page; };
            const size_t more = tokens % rows;
            const size_t touched = more * page_count(longest) + (rows - more) * page_count(tokens / rows);
            if (page_count(longest) > width_ || touched > pages) {
                throw std::invalid_argument("V2 graph warmup exceeds paged KV capacity");
            }
            ::infinilm::engine::PrepareStateGuard restore(rt, ctx, ::infinilm::engine::paged_prepare_views(rt, ctx, pages, page, touched, std::min(page, longest)));
            std::vector<int64_t> ids(tokens, 0), pos(tokens), slots(tokens);
            std::vector<int32_t> past(rows, 0), lengths(rows), offsets(rows + 1), table(rows * width_, -1);
            size_t first_page = 0;
            for (size_t r = 0; r < rows; ++r) {
                lengths[r] = static_cast<int32_t>(tokens / rows + (r < tokens % rows));
                offsets[r + 1] = offsets[r] + lengths[r];
                const auto blocks = page_count(lengths[r]);
                for (size_t p = 0; p < blocks; ++p) {
                    table[r * width_ + p] = static_cast<int32_t>(first_page + p);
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
            std::array<std::optional<Tensor>, 8> h{host(ids, {1, tokens}), host(pos, {tokens}), host(past, {rows}), host(lengths, {rows}), host(offsets, {rows + 1}), host(offsets, {rows + 1}), host(table, {rows, width_}), host(slots, {tokens})};
            RankTicket dummy;
            try {
                auto v = dummy.stage(rt, {&h[0], &h[1], &h[2], &h[3], &h[4], &h[5], &h[6], &h[7]}, {}, {}, *h[6]);
                InfinilmModel::Input input{};
                input.input_ids = v[0];
                input.position_ids = v[1];
                input.past_sequence_lengths = v[2];
                input.total_sequence_lengths = v[3];
                input.input_offsets = v[4];
                input.cu_seqlens = v[5];
                input.block_tables = v[6];
                input.slot_mapping = v[7];
                ctx.attn_metadata = {v[2], v[3], v[4], v[5], v[6], v[7], tokens, width_ * page};
                // NCCL warmup, capture, and first replay must be collective on the same ranks.
                ranks.wait();
                (void)model.forward(input, ctx);
                rt.syncStream();
                ::infinilm::engine::GraphRecordingGuard recording(rt);
                auto output = model.forward(input, ctx);
                ranks.wait();
                auto graph = recording.finish();
                const auto report = graph->execution_report();
                if (!report.device_graph_segments || report.host_segments) {
                    throw std::runtime_error("V2 full capture did not produce a device-only graph: " + report.fallback_reason);
                }
                auto logits = execution::graph::GraphTensor(rt, output.logits, execution::graph::GraphTensor::SnapshotPolicy::kBlob);
                ranks.wait();
                graph->run();
                rt.syncStream();
                restore.restore();
                spdlog::info("V2 captured {} rows={} tokens={} segments={} input_bytes={}", rows == tokens ? "decode" : "extend", rows, tokens, report.device_graph_segments, dummy.gpu->size());
                plans_.emplace(Shape{rows, tokens}, Plan{dummy.gpu, std::move(graph), std::move(logits)});
                const size_t remaining = free_bytes();
                const auto used = initial_free - std::min(initial_free, remaining);
                spdlog::info("V2 graph startup device memory delta={:.1f} MiB after rows={} tokens={}", used / 1048576.0, rows, tokens);
                if (used / 1048576.0 > budget_mib) {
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
        }
    }

    Tensor replay(runtime::Runtime &rt, RankTicket &ticket, const RankTicket::Fields &fields,
                  const Tensor &previous, const ExecutionTicket &batch, Graph::ExecutionReport &report) {
        auto shape = Shape{fields[3]->value()->numel(), fields[0]->value()->numel()};
        auto it = plans_.find(shape);
        if (it == plans_.end() || fields[6]->value()->size(1) > width_) {
            return {};
        }
        auto &plan = it->second;
        ticket.stage(rt, fields, previous, batch.source_rows, batch.source_table, plan.arena, width_);
        plan.graph->run();
        report = plan.graph->execution_report();
        if (!plan.hits++) {
            spdlog::info("V2 first CUDA graph replay rows={} tokens={}", shape.first, shape.second);
        }
        return plan.logits->resume_from_blob_(rt);
    }
};
} // namespace infinilm::v2
