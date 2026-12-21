// Test-only Python bridge: borrow contiguous, live checkpoint tensors and
// expose stage outputs. Execution and both TP reductions stay in InfiniLM.
#include "v2/models/deepseek_v41/decoder_block.hpp"
#include "v2/models/deepseek_v41/scheduled_state.hpp"
#include <cstring>
#include <map>
#include <numeric>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;
using T = runtime::Tensor;
using D = runtime::DataType;

static py::bytes unique_id() {
    infinicclUniqueId id{};
    if (infinicclGetUniqueId(&id) != infinicclSuccess) {
        throw std::runtime_error("GetUniqueId");
    }
    return py::bytes(reinterpret_cast<char *>(&id), sizeof(id));
}

static void run(runtime::Runtime &rt, int world, const std::string &raw, const std::string &config,
                int first, py::list blocks, py::dict tensors, bool graph) {
    const auto c = nlohmann::json::parse(config);
    int rank = rt.device().index();
    rt.activate();
    rt.enableOwnerDrainFailStop();
    engine::distributed::RankInfo group(rt.device());
    group.tp_size = world;
    group.tp_rank = rank;
    infinicclUniqueId id{};
    if (raw.size() != sizeof(id)) {
        throw std::invalid_argument("invalid CCL id");
    }
    std::memcpy(&id, raw.data(), sizeof(id));
    if (infinicclCommInitRank(&group.comm, world, id, rank) != infinicclSuccess) {
        throw std::runtime_error("InitRank");
    }
    struct Guard {
        infinicclComm_t comm;
        ~Guard() { infinicclCommDestroy(comm); }
    } guard{group.comm};

    auto borrow = [&](py::handle x) {
        const static std::map<std::string, D> types = {{"torch.bfloat16", D::kBFloat16}, {"torch.uint8", D::kUInt8}, {"torch.int32", D::kInt32}, {"torch.int64", D::kInt64}, {"torch.float32", D::kFloat32}};
        if (!x.attr("is_cuda").cast<bool>() || x.attr("get_device")().cast<int>() != rank || !x.attr("is_contiguous")().cast<bool>()) {
            throw std::runtime_error("tensor layout/device");
        }
        return T::from_blob(reinterpret_cast<void *>(x.attr("data_ptr")().cast<uintptr_t>()),
                            x.attr("shape").cast<runtime::Shape>(), types.at(py::str(x.attr("dtype")).cast<std::string>()), rt.device());
    };
    DecoderState state{borrow(tensors["streams"]), borrow(tensors["mixes"])};
    const size_t n = state.streams->size(0), page = 64, pages = (n + page - 1) / page;
    StatePlan plan(c);
    GlobalCache cache(rt, plan, {pages * page, pages * page, c.at("head_dim"), c.at("index_head_dim")});
    auto req = std::make_shared<RequestState>();
    req->block_table.resize(pages);
    std::iota(req->block_table.rbegin(), req->block_table.rend(), 0);
    req->state_tables = {{0}, req->block_table};
    ScheduleBatch batch;
    batch.requests = {req};
    batch.ends = {n};
    batch.input_token_count = n;
    WindowLayout layout{plan.window, 2 * plan.window, 1, 1, int(n)};
    DecoderBucket decoder(rt, c, group, layout, 32, n);
    ScheduledState meta;
    meta.prepare(batch, layout, page, page);
    auto upload = [&](const auto &v) {
        auto t = T::empty(rt, {v.size()}, sizeof(v.front()) == 8 ? D::kInt64 : D::kInt32);
        rt.memcpyH2D(t->data(), v.data(), t->nbytes(), false);
        return t;
    };
    auto &desc = decoder.attention.window.descriptors();
    rt.memcpyH2D(desc->data(), meta.windows.data(), desc->nbytes(), false);
    AttentionBatch inputs{upload(meta.full_rope), borrow(tensors["rope"]), {}, {}};
    auto table = upload(req->block_table)->view({1, pages}), requests = upload(meta.requests);
    inputs.pairs = {{table, requests, upload(meta.pair_lengths), page}, upload(meta.pair_writes), upload(meta.pair_rope)};
    std::vector<DecoderLayer> layers;
    std::vector<std::vector<T>> snapshots;
    for (auto obj : blocks) {
        auto b = py::reinterpret_borrow<py::dict>(obj);
        auto t = [&](std::string k) { return b.contains(k.c_str()) ? borrow(b[k.c_str()]) : T{}; };
        auto hc = [&](std::string k) { return HyperConnections{t(k + "_fn"), t(k + "_scale"), t(k + "_base"), c.at("rms_norm_eps"), c.at("hc_eps"), c.at("hc_sinkhorn_iters")}; };
        const int layer = first + int(layers.size());
        if (plan.layers.at(layer).ratio == 1) {
            throw std::runtime_error("probe expects local or 2:1 layers");
        }
        AttentionLayer a;
        a.weights = {t("wq_a"), t("q_norm"), t("wq_b"), t("wkv"), t("kv_norm"), t("wo_a"), t("wo_b"), t("sink"), t("index_q"), t("index_weights")};
        a.compression = {t("kw"), t("gw"), t("norm"), t("iw"), t("knorm")};
        a.ring = T::empty(rt, {size_t(layout.capacity), 1, c.at("head_dim")}, D::kBFloat16);
        a.carry = T::empty(rt, {1, 2, c.at("head_dim")}, D::kFloat32);
        layers.push_back({layer, a, hc("hc_attn"), hc("hc_ffn"), t("attn_norm"), t("ffn_norm"), t("gate_weight"), t("gate_bias"), t("expert_weight"), t("expert_scale"), rank == 0 ? std::make_optional(t("shared")) : std::nullopt});
        snapshots.push_back({t("attention"), t("expert_input"), t("ids"), t("moe"), t("output"), t("coeff")});
        if (b.contains("engram_table")) {
            layers.back().engram = EngramLayer{t("engram_table"), t("engram_scales"), t("engram_wkv"), t("engram_gate")};
            snapshots.back().push_back(t("injected"));
        }
    }
    std::optional<EngramState> engram;
    T tokens, hashes;
    if (tensors.contains("tokens")) {
        tokens = borrow(tensors["tokens"]);
        hashes = borrow(tensors["hashes"]);
        engram = EngramState{borrow(tensors["vocab"]), borrow(tensors["multipliers"]), borrow(tensors["primes"]), borrow(tensors["offsets"]), borrow(tensors["history"])};
    }
    auto step = [&]() {
        if (engram) {
            decoder.begin_batch(rt, tokens, *engram);
            hashes->copy_from(rt, decoder.engram.ids());
        } else {
            decoder.begin_batch(rt);
        }
        for (size_t j = 0; j < layers.size(); j++) {
            decoder.forward(rt, layers[j], cache, inputs, state, state);
            auto &s = snapshots[j];
            s[0]->copy_from(rt, decoder.attention_output());
            s[1]->copy_from(rt, decoder.expert_input());
            s[2]->copy_from(rt, decoder.expert_ids());
            s[3]->copy_from(rt, decoder.expert_output());
            s[4]->copy_from(rt, state.streams);
            s[5]->copy_from(rt, state.mixes);
            if (layers[j].engram) {
                s[6]->copy_from(rt, decoder.engram.injected());
            }
        }
    };
    if (graph) {
        rt.startGraphRecording(true);
        step();
        auto g = rt.stopGraphRecording();
        auto stats = g->execution_report();
        if (stats.device_graph_segments != 1 || stats.host_segments) {
            throw std::runtime_error("not a single device graph");
        }
        g->run();
        rt.syncStream();
    } else {
        step();
        rt.syncStream();
    }
}
PYBIND11_MODULE(decoder_test, m) {
    m.def("unique_id", &unique_id);
    // Keep the owner stream alive across all eager and graph calls.
    py::class_<runtime::Runtime, std::shared_ptr<runtime::Runtime>>(m, "Rank", py::module_local())
        .def(py::init([](int rank) { return runtime::Runtime::create({runtime::Device::Type::kHygon, rank}); }))
        .def("run", &run);
}
