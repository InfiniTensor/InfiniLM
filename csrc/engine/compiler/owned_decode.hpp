#pragma once
#include "../../models/mamba/mamba_state_routing.hpp"
#include "graph_compiler.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::engine {

// A single worker owns these decode plans and runs them on its own stream.
// No synthetic NSA owner or indexing of live recurrent state during capture.
class OwnedDecode {
    using Tensor = runtime::Tensor;
    using Opt = std::optional<Tensor>;
    using Model = InfinilmModel;
    using Context = global_state::ForwardContext;
    struct Plan {
        Model::Input in{};
        Model::Output out{};
        std::vector<Tensor> state;
        std::shared_ptr<execution::graph::Graph> graph;
        size_t replays = 0;
    };
    std::map<size_t, Plan> plans_;
    static void stage(runtime::Runtime &rt, Opt &dst, const Opt &src) {
        if (!src || !*src || (*src)->device() != rt.device() || !(*src)->is_contiguous()) {
            throw std::invalid_argument("Decode graph input must be contiguous and on the worker device");
        }
        if (!dst) {
            dst = Tensor::empty(rt, (*src)->shape(), (*src)->dtype());
        }
        if ((*dst)->shape() != (*src)->shape() || (*dst)->dtype() != (*src)->dtype()) {
            throw std::invalid_argument("Decode graph input signature changed");
        }
        (*dst)->copy_from(rt, *src);
    }
    static std::vector<int64_t> host_rows(const Opt &t) {
        if (!t || !*t || (*t)->device().type() != runtime::Device::Type::kCpu
            || (*t)->ndim() != 1 || !(*t)->is_contiguous()
            || (*t)->dtype() != runtime::DataType::kInt32) {
            throw std::invalid_argument("Expected CPU int32 state routing");
        }
        auto data = reinterpret_cast<const int32_t *>((*t)->data());
        return std::vector<int64_t>(data, data + (*t)->numel());
    }

public:
    void clear(runtime::Runtime &rt) {
        if (!plans_.empty()) {
            rt.syncStream();
            plans_.clear();
        }
    }
    template <class Host>
    Model::Output run(Model &model, Context &ctx, const Model::Input &in, const Host &host, bool recurrent) {
        auto &rt = *ctx.runtime;
        rt.assertOwnerThread();
        if (!in.input_ids || !in.total_sequence_lengths || !in.block_tables || in.input_ids.value()->numel() != in.total_sequence_lengths.value()->numel() || in.input_ids.value()->ndim() != 2 || in.input_ids.value()->size(0) != 1 || (in.pixel_values && !in.pixel_values->empty()) || in.sample_all_positions || (!recurrent && (!ctx.nsa_owner || !ctx.nsa_owner->one_tail))) {
            return model.forward(in, ctx);
        }
        const size_t b = in.total_sequence_lengths.value()->numel();
        const size_t pages = in.block_tables.value()->size(1);
        if (b == 0 || b > 16 || pages == 0 || pages > 256) {
            return model.forward(in, ctx);
        }
        // Keep graph inputs stable across page boundaries up to 8192 tokens (256/page).
        const size_t plan_pages = pages <= 32 ? 32 : pages;
        auto &p = plans_[b];
        if (!recurrent && p.in.block_tables && (*p.in.block_tables)->size(1) != plan_pages) {
            rt.syncStream();
            p.graph.reset();
            p = Plan{};
        }
        stage(rt, p.in.input_ids, in.input_ids);
        Context local;
        local.runtime = &rt;
        local.pre_transpose = ctx.pre_transpose;
        std::optional<models::mamba::state_routing::Plan> route;
        if (recurrent) {
            if (ctx.kv_cache_vec.empty() || !ctx.kv_cache_vec.front()) {
                throw std::invalid_argument("Missing recurrent pools");
            }
            const auto nrows = ctx.kv_cache_vec.front()->size(0);
            route = models::mamba::state_routing::make_plan(1, b, nrows,
                                                            host_rows(host.input_offsets), host_rows(host.mamba_init_state_indices),
                                                            host_rows(host.mamba_final_state_indices));
            if (route->length != 1 || route->requests != b) {
                throw std::invalid_argument("Expected one token per request");
            }
            for (auto row : route->final) {
                if (row == 0) {
                    throw std::invalid_argument("State row zero is immutable");
                }
            }
            if (p.state.empty()) {
                for (const auto &pool : ctx.kv_cache_vec) {
                    if (!pool || !pool->is_contiguous() || pool->size(0) != nrows) {
                        throw std::invalid_argument("Incompatible Mamba state pool");
                    }
                    auto shape = pool->shape();
                    shape[0] = b;
                    p.state.emplace_back(Tensor::empty(rt, shape, pool->dtype()));
                }
            }
            local.kv_cache_vec = p.state;
        } else {
            stage(rt, p.in.position_ids, in.position_ids);
            stage(rt, p.in.past_sequence_lengths, in.past_sequence_lengths);
            stage(rt, p.in.total_sequence_lengths, in.total_sequence_lengths);
            stage(rt, p.in.input_offsets, in.input_offsets);
            stage(rt, p.in.cu_seqlens, in.cu_seqlens);
            stage(rt, p.in.slot_mapping, in.slot_mapping);
            const auto &table = in.block_tables.value();
            if (!table || table->ndim() != 2 || table->size(0) != b || !table->is_contiguous() || table->dtype() != runtime::DataType::kInt32 || table->device() != rt.device()) {
                throw std::invalid_argument("Expected compact device int32 page table");
            }
            if (!p.in.block_tables) {
                p.in.block_tables = Tensor::empty(rt, {b, plan_pages}, table->dtype());
            }
            auto &fixed = p.in.block_tables.value();
            rt.setDeviceMemoryAsync(fixed->data(), 0, fixed->nbytes(), rt.stream());
            for (size_t row = 0; row < b; ++row) {
                rt.memcpyD2D(reinterpret_cast<unsigned char *>(fixed->data()) + row * plan_pages * sizeof(int32_t),
                             reinterpret_cast<const unsigned char *>(table->data()) + row * pages * sizeof(int32_t),
                             pages * sizeof(int32_t));
            }
            local.kv_cache_vec = ctx.kv_cache_vec;
            local.nsa_owner = ctx.nsa_owner;
            local.attn_metadata = {p.in.past_sequence_lengths, p.in.total_sequence_lengths,
                                   p.in.input_offsets, p.in.cu_seqlens, p.in.block_tables, p.in.slot_mapping};
        }
        auto transfer = [&](bool store) {
            if (!recurrent) {
                return;
            }
            for (size_t j = 0; j < p.state.size(); ++j) {
                const size_t bytes = p.state[j]->nbytes() / b;
                auto *pool = reinterpret_cast<unsigned char *>(ctx.kv_cache_vec.at(j)->data());
                auto *scratch = reinterpret_cast<unsigned char *>(p.state[j]->data());
                for (size_t r = 0; r < b; ++r) {
                    if (store) {
                        rt.memcpyD2D(pool + route->final[r] * bytes, scratch + r * bytes, bytes);
                    } else {
                        rt.memcpyD2D(scratch + r * bytes, pool + route->initial[r] * bytes, bytes);
                    }
                }
            }
        };
        if (!p.graph) {
            auto args = p.in;
            if (recurrent) {
                args.input_ids = p.in.input_ids.value()->view({b, 1});
            }
            // Warm up exclusively on scratch state. For a dense decoder the
            // exact same slot is overwritten by the same token during replay.
            transfer(false);
            (void)model.forward(args, local);
            rt.syncStream();
            GraphRecordingGuard recording(rt, true);
            p.out = model.forward(args, local);
            p.graph = recording.finish();
            if (recurrent) {
                p.out.logits = p.out.logits->view({1, b, p.out.logits->size(2)});
                p.out.hidden_states = p.out.hidden_states->view({1, b, p.out.hidden_states->size(2)});
            }
        }
        transfer(false);
        p.graph->run();
        transfer(true);
        auto rep = p.graph->execution_report();
        p.out.model_graph_execution = rep;
        ++p.replays;
        if (std::getenv("INFINILM_LOG_GRAPH_LOOKUP")) {
            std::fprintf(stderr, "OWNED_DECODE model=%s batch=%zu pages=%zu replays=%zu device=%zu host=%zu\n",
                         recurrent ? "mamba" : "videonsa", b, pages, p.replays,
                         rep.device_graph_segments, rep.host_segments);
        }
        return p.out;
    }
};
} // namespace infinilm::engine
