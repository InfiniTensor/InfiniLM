// Standalone test module; no test API is linked into the serving extension.
#include "config/config_factory.hpp"
#include "models/model_factory.hpp"
#include "v2/engine/graph/rank_graph_runner.hpp"
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace infinilm;

PYBIND11_MODULE(_packed_graph_probe, m) {
    m.def("run", [](std::string config, py::function weight, py::list batches, bool capture, bool padded, bool pad_eager) {
        auto rt = runtime::Runtime::create({runtime::Device::Type::kNvidia, 0});
        rt->activate();
        v2::DeviceResourceCache resources;
        global_state::ForwardContext ctx{};
        ctx.runtime = rt.get();
        cache::PagedKVCacheConfig cache(12, 256, 4);
        auto model = InfinilmModelFactory::createModel(config::ConfigFactory::createConfig(config), *rt,
                                                       engine::distributed::RankInfo(rt->device()), backends::AttentionBackend::FLASH_ATTN, {}, &cache, ctx, false);
        for (const auto &[name, w] : model->state_dict()) {
            if (!w.checkpoint_required()) {
                continue;
            }
            auto data = weight(name).cast<py::array>();
            runtime::Shape dims(data.shape(), data.shape() + data.ndim());
            if (dims != w->shape() || data.itemsize() != 2 || w->dtype() != runtime::DataType::kBFloat16) {
                throw std::runtime_error("unexpected checkpoint layout: " + name);
            }
            auto src = runtime::Tensor::from_blob(data.mutable_data(), dims, w->dtype(), {runtime::Device::Type::kCpu});
            model->load_parameter(*rt, name, src);
        }
        model->process_weights_after_loading(*rt, false);
        // Defined, nonzero contents also make an unexpected write observable.
        for (auto &kv : ctx.kv_cache_vec) {
            std::vector<uint16_t> initial(kv->numel(), 0x3c80);
            rt->memcpyH2D(kv->data(), initial.data(), kv->nbytes(), false);
        }
        engine::RankBarrier ranks(1);
        std::unique_ptr<v2::RankGraphRunner> runner;
        if (capture) {
            runner = std::make_unique<v2::RankGraphRunner>(*model, *rt, ctx, ranks, 1, v2::GraphCaptureOptions{1, {}, {256}, padded});
        }
        auto dump = [&](const runtime::Tensor &t) {
            if (!t->is_contiguous()) {
                throw std::logic_error("expected contiguous test tensor");
            }
            std::string bytes(t->nbytes(), 0);
            rt->memcpyD2H(bytes.data(), t->data(), bytes.size());
            return py::bytes(bytes);
        };
        v2::PaddedPrefillInputs storage;
        v2::PrefillBody body(*model, *rt);
        py::list results;
        for (auto item : batches) {
            auto arrays = py::cast<std::vector<py::array>>(item);
            std::array<std::optional<runtime::Tensor>, 8> h;
            v2::RankTicket::Fields fields;
            for (size_t i = 0; i < h.size(); ++i) {
                auto &a = arrays.at(i);
                runtime::Shape dims(a.shape(), a.shape() + a.ndim());
                auto type = i == 0 || i == 1 || i == 7 ? runtime::DataType::kInt64 : runtime::DataType::kInt32;
                h[i] = runtime::Tensor::from_blob(a.mutable_data(), dims, type, {runtime::Device::Type::kCpu});
                fields[i] = &h[i];
            }
            v2::ExecutionTicket batch(1);
            batch.source_table = *h[6];
            auto &ticket = batch.ranks.front();
            runtime::Tensor logits;
            execution::graph::Graph::ExecutionReport report;
            if (capture) {
                logits = runner->replay(*rt, ticket, fields, {}, batch, report);
            }
            if (!logits) {
                if (capture) {
                    throw std::runtime_error("unexpected graph miss in packed oracle");
                }
                auto physical = pad_eager ? storage.pack(fields, 256, 5, 12, 11) : fields;
                auto v = ticket.stage(*rt, physical, {}, {}, batch.source_table);
                InfinilmModel::Input in{};
                in.input_ids = v[0];
                in.position_ids = v[1];
                in.slot_mapping = v[7];
                in.input_offsets = v[4];
                in.total_sequence_lengths = v[3];
                in.past_sequence_lengths = v[2];
                in.block_tables = v[6];
                in.cu_seqlens = v[5];
                auto lens = arrays[3].unchecked<int32_t, 1>(), past = arrays[2].unchecked<int32_t, 1>();
                size_t q = 0, k = 0;
                for (py::ssize_t i = 0; i < lens.size(); ++i) {
                    q = std::max(q, size_t(lens(i) - past(i)));
                    k = std::max(k, size_t(lens(i)));
                }
                ctx.attn_metadata = {v[2], v[3], v[4], v[5], v[6], v[7], q, k};
                if (pad_eager) {
                    ctx.attn_metadata = {v[2], v[3], v[4], v[5], v[6], v[7], 256, 12 * 256};
                    auto hidden = body.forward(in, ctx);
                    logits = body.project(*rt, hidden, v[4]->narrow({{0, 0, static_cast<size_t>(lens.size() + 1)}}));
                } else {
                    logits = model->forward(in, ctx).logits;
                }
            }
            rt->syncStream();
            py::list pools;
            for (auto &kv : ctx.kv_cache_vec) {
                pools.append(dump(kv));
            }
            results.append(py::make_tuple(dump(logits), pools, report.device_graph_segments));
        }
        return results;
    });
}
