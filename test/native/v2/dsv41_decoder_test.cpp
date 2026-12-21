// Test-only Python bridge: borrow contiguous, live checkpoint tensors and
// expose stage outputs. Execution and both TP reductions stay in InfiniLM.
#include "v2/models/deepseek_v41/scheduled_state.hpp"
#include "v2/models/deepseek_v41/text_model.hpp"
#include "v2/scheduler/cache_manager.hpp"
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

// Exercise the same leased slots, operator path and metadata refresh under
// eager and graph execution. Small pages force both maps to cross boundaries.
static void connected(runtime::Runtime &rt, const engine::distributed::RankInfo &rank, const nlohmann::json &c,
                      std::vector<DecoderLayer> layers, std::optional<EngramState> engram,
                      const DecoderState &seed, const T &tokens, const T &hashes,
                      const T &local_rope, const T &compressed_rope, const std::vector<int64_t> &prompt,
                      std::vector<std::vector<T>> &snapshots, const T &restored, bool graph) {
    constexpr size_t slots = 3, page = 3, pair_page = 2;
    const size_t n = prompt.size(), pages = (n + page - 1) / page, pairs = (n / 2 + pair_page - 1) / pair_page;
    if (n != 13) {
        throw std::invalid_argument("expected the 13-token fixture");
    }
    const StatePlan plan(c);
    WindowLayout layout{plan.window, plan.window, slots, 1, 5};
    CacheManager leases(slots * pages, page, false, plan.groups(slots, slots * pairs, pair_page));
    DecoderCache cache(rt, c, layout, page, pair_page,
                       {slots * pages * page, slots * pairs * pair_page, c.at("head_dim"), c.at("index_head_dim")},
                       std::move(layers), std::move(engram));
    using Req = std::shared_ptr<RequestState>;
    size_t next = 0;
    auto create = [&](size_t len) {
        auto r = std::make_shared<RequestState>();
        r->admission_id = ++next;
        r->prompt_token_ids.assign(prompt.begin(), prompt.begin() + len);
        r->max_new_tokens = 1;
        return r;
    };
    auto reserve = [&](const Req &r, size_t end) {
        if (!leases.extend(*r, end)) {
            throw std::runtime_error("probe lease exhausted");
        }
    };
    auto clone = [&](const Req &src, size_t length) {
        auto dst = create(length);
        size_t end = src->num_committed_tokens;
        reserve(dst, end);
        cache.copy_prefix(rt, *src, *dst);
        // With fewer rows than top-k a bad index key need not change the
        // attention result. Check both packed stores directly on each fork.
        auto same = [&](const T &value, size_t i, size_t j, size_t count) {
            const size_t stride = value->nbytes() / value->size(0);
            std::vector<std::byte> left(count * stride), right(count * stride);
            rt.memcpyD2H(left.data(), value->data() + i * stride, left.size());
            rt.memcpyD2H(right.data(), value->data() + j * stride, right.size());
            if (left != right) {
                throw std::runtime_error("restored cache bytes differ");
            }
        };
        const size_t a = src->state_tables[0][0], b = dst->state_tables[0][0];
        if (cache.engram) {
            same(cache.engram->history, a, b, 1);
        }
        for (auto &layer : cache.layers) {
            same(layer.attention.ring, a * layout.capacity, b * layout.capacity, end);
            const auto spec = plan.layers[layer.index];
            if (spec.kv_source != layer.index) {
                continue;
            }
            bool paired = spec.ratio == 2;
            if (paired && end % 2) {
                same(layer.attention.carry, a, b, 1);
            }
            for (size_t pos = paired ? 1 : 0; pos < end; pos += spec.ratio) {
                auto row = [&](const Req &r) { return StatePlan::global_row(*r, spec.ratio, pos, paired ? pair_page : page); };
                same(cache.global.packed_kv(layer.index), row(src), row(dst), 1);
                same(cache.global.packed_keys(layer.index), row(src), row(dst), 1);
            }
        }
        dst->num_computed_tokens = dst->num_committed_tokens = end;
        return dst;
    };

    struct TestBucket {
        std::unique_ptr<DecoderStep> step;
        DecoderState work;
        T ids;
        std::vector<std::vector<T>> stages;
        std::shared_ptr<execution::graph::Graph> replay;
    };
    std::map<size_t, TestBucket> buckets;
    auto execute = [&](const Req &r, size_t end, int replay, bool poison = false) {
        const size_t start = r->num_computed_tokens, count = end - start;
        auto &b = buckets[count];
        if (!b.step) {
            layout.rows = int(count);
            b.step = std::make_unique<DecoderStep>(rt, c, rank, cache, layout, 32, n, local_rope, compressed_rope);
            auto allocate = [&](const T &like) {
                auto shape = like->shape();
                shape[0] = count;
                return T::empty(rt, shape, like->dtype());
            };
            b.work = {allocate(seed.streams), allocate(seed.mixes)};
            if (tokens) {
                b.ids = allocate(tokens);
            }
            for (auto &snapshot : snapshots) {
                b.stages.emplace_back();
                for (auto &t : snapshot) {
                    b.stages.back().push_back(allocate(t));
                }
            }
        }
        reserve(r, end);
        ScheduleBatch batch;
        batch.requests = {r};
        batch.ends = {end};
        batch.input_token_count = count;
        batch.num_decode_requests = count == 1;
        b.step->stage(rt, batch);
        auto slice = [&](const T &x, size_t offset) { return x->narrow({{0, offset, count}}); };
        b.work.streams->copy_from(rt, slice(seed.streams, poison ? n - count : start));
        b.work.mixes->copy_from(rt, slice(seed.mixes, start));
        if (tokens) {
            b.ids->copy_from(rt, slice(tokens, start));
        }
        if (!graph || !b.replay) {
            if (graph) {
                rt.startGraphRecording(true);
            }
            size_t j = 0;
            b.step->forward(rt, b.ids, b.work, [&](const DecoderLayer &layer, const DecoderBucket &bucket, const DecoderState &out) {
                auto &s = b.stages[j++];
                s[0]->copy_from(rt, bucket.attention_output());
                s[1]->copy_from(rt, bucket.expert_input());
                s[2]->copy_from(rt, bucket.expert_ids());
                s[3]->copy_from(rt, bucket.expert_output());
                s[4]->copy_from(rt, out.streams);
                s[5]->copy_from(rt, out.mixes);
                if (layer.engram) {
                    s[6]->copy_from(rt, bucket.engram.injected());
                }
            });
            if (graph) {
                b.replay = rt.stopGraphRecording();
                auto stats = b.replay->execution_report();
                if (stats.device_graph_segments != 1 || stats.host_segments) {
                    throw std::runtime_error("host graph segment");
                }
            }
        }
        if (graph) {
            b.replay->run();
        }
        b.step->submitted(batch);
        if (!poison) {
            if (replay < 0) {
                for (size_t j = 0; j < snapshots.size(); ++j) {
                    for (size_t k = 0; k < snapshots[j].size(); ++k) {
                        slice(snapshots[j][k], start)->copy_from(rt, b.stages[j][k]);
                    }
                }
                if (hashes) {
                    hashes->narrow({{1, start, count}})->copy_from(rt, b.step->bucket.engram.ids());
                }
            } else {
                slice(restored, replay * n + start)->copy_from(rt, b.work.streams);
            }
        }
        rt.syncStream();
        r->num_computed_tokens = r->num_committed_tokens = end;
    };

    auto live = create(n);
    live->prompt_token_ids.resize(5);
    live->max_new_tokens = n - 5 + 1;
    execute(live, 5, -1);
    auto odd = clone(live, 5);
    for (size_t i = 6; i <= 8; ++i) {
        live->generated_token_ids.push_back(prompt[i - 1]);
        execute(live, i, -1);
    }
    auto even = clone(live, 8);
    for (size_t i = 9; i <= n; ++i) {
        live->generated_token_ids.push_back(prompt[i - 1]);
        execute(live, i, -1);
    }
    auto original = live->state_tables.at(0);
    leases.release(*live);
    for (int trial = 0; trial < 2; ++trial) {
        const auto &saved = trial ? even : odd;
        auto other = create(n);
        execute(other, 5, 0, true);
        execute(other, 6, 0, true);
        execute(other, 7, 0, true);
        if (other->state_tables.at(0) != original) {
            throw std::runtime_error("expected slot reuse");
        }
        leases.release(*other);
        auto mismatch = create(n);
        reserve(mismatch, saved->num_committed_tokens);
        mismatch->prompt_token_ids[0]++;
        bool rejected = false;
        try {
            cache.copy_prefix(rt, *saved, *mismatch);
        } catch (const std::invalid_argument &) { rejected = true; }
        if (!rejected) {
            throw std::runtime_error("accepted wrong prefix");
        }
        leases.release(*mismatch);
        auto branch = clone(saved, n);
        ++branch->kv_epoch;
        bool stale = false;
        try {
            cache.validate(*branch, branch->num_computed_tokens);
        } catch (const std::logic_error &) { stale = true; }
        --branch->kv_epoch;
        if (!stale) {
            throw std::runtime_error("accepted a stale slot");
        }
        for (size_t i = saved->num_committed_tokens + 1; i <= n; ++i) {
            execute(branch, i, trial);
        }
        leases.release(*branch);
    }
    leases.release(*odd);
    leases.release(*even);
    if (leases.free_count() != slots * pages || leases.states().available(0) != slots || leases.states().available(1) != slots * pairs) {
        throw std::runtime_error("leaked state");
    }
}

// One request, fixed generation length. Only the prompt is supplied by the
// caller. Later embedding and n-gram inputs are the preceding GPU samples.
static void generate(runtime::Runtime &rt, const engine::distributed::RankInfo &rank,
                     const nlohmann::json &c, std::vector<DecoderLayer> layers,
                     std::optional<EngramState> engram, TextWeights weights, T prompt,
                     T local_rope, T compressed_rope, T logits, T sampled, T norms,
                     T residuals, T coeffs, T hashes, bool graph) {
    const size_t length = prompt->numel(), rounds = sampled->numel();
    if (!length || !rounds) {
        throw std::invalid_argument("empty generation fixture");
    }
    const size_t n = length + rounds - 1, page = 4, pages = (n + page - 1) / page,
                 pairs = std::max<size_t>(1, (n / 2 + page - 1) / page);
    StatePlan plan(c);
    WindowLayout layout{plan.window, plan.window, 1, 1, int(length)};
    CacheManager leases(pages, page, false, plan.groups(1, pairs, page));
    DecoderCache cache(rt, c, layout, page, page,
                       {pages * page, pairs * page, c.at("head_dim"), c.at("index_head_dim")},
                       std::move(layers), std::move(engram));
    auto r = std::make_shared<RequestState>();
    r->admission_id = 1;
    r->max_new_tokens = rounds;
    r->prompt_token_ids.resize(length);
    struct Bucket {
        std::unique_ptr<TextModelBucket> model;
        T tokens, tail;
        std::shared_ptr<execution::graph::Graph> replay;
    } prefill, decode;
    T previous = prompt;
    for (size_t i = 0; i < rounds; ++i) {
        auto &b = i ? decode : prefill;
        size_t count = i ? 1 : length, end = length + i;
        if (!b.model) {
            layout.rows = int(count);
            b.model = std::make_unique<TextModelBucket>(rt, c, rank, cache, layout, 32, n, local_rope, compressed_rope, weights, 1);
            b.tokens = T::empty(rt, {count}, D::kInt64);
            b.tail = T::empty(rt, {1}, D::kInt64);
            int64_t last = int64_t(count) - 1;
            rt.memcpyH2D(b.tail->data(), &last, sizeof(last), false);
        }
        if (!leases.extend(*r, end)) {
            throw std::runtime_error("model fixture lease exhausted");
        }
        ScheduleBatch batch;
        batch.requests = {r};
        batch.ends = {end};
        batch.input_token_count = count;
        batch.num_decode_requests = i != 0;
        b.model->step.stage(rt, batch);
        b.tokens->copy_from(rt, previous);
        if (!graph || !b.replay) {
            if (graph) {
                rt.startGraphRecording(true);
            }
            b.model->forward(rt, b.tokens, b.tail);
            b.model->greedy(rt);
            if (graph) {
                b.replay = rt.stopGraphRecording();
                auto report = b.replay->execution_report();
                if (report.device_graph_segments != 1 || report.host_segments) {
                    throw std::runtime_error("non-device model graph");
                }
            }
        }
        if (graph) {
            b.replay->run();
        }
        b.model->step.submitted(batch);
        previous = b.model->sampled();
        auto store = [&](T dst, const T &src) { dst->narrow({{0, i, 1}})->copy_from(rt, src); };
        store(sampled, previous);
        store(logits, b.model->logits());
        store(norms, b.model->normalized());
        store(residuals, b.model->state().streams->narrow({{0, count - 1, 1}}));
        store(coeffs, b.model->state().mixes->narrow({{0, count - 1, 1}}));
        hashes->narrow({{1, end - count, count}})->copy_from(rt, b.model->step.bucket.engram.ids());
        r->num_computed_tokens = end;
    }
    rt.syncStream();
    r->num_committed_tokens = n;
    leases.release(*r);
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
    const bool generation = tensors.contains("head");
    const bool scheduled = generation || tensors.contains("restored");
    const size_t n = generation ? 0 : borrow(tensors["streams"])->size(0), page = 64, pages = (n + page - 1) / page;
    StatePlan plan(c);
    WindowLayout layout{plan.window, 2 * plan.window, 1, 1, int(n)};
    std::vector<DecoderLayer> layers;
    std::vector<std::vector<T>> snapshots;
    for (auto obj : blocks) {
        auto b = py::reinterpret_borrow<py::dict>(obj);
        auto t = [&](std::string k) { return b.contains(k.c_str()) ? borrow(b[k.c_str()]) : T{}; };
        auto hc = [&](std::string k) { return HyperConnections{t(k + "_fn"), t(k + "_scale"), t(k + "_base"), c.at("rms_norm_eps"), c.at("hc_eps"), c.at("hc_sinkhorn_iters")}; };
        const int layer = first + int(layers.size());
        if (!scheduled && plan.layers.at(layer).ratio == 1) {
            throw std::runtime_error("probe expects local or 2:1 layers");
        }
        AttentionLayer a;
        a.weights = {t("wq_a"), t("q_norm"), t("wq_b"), t("wkv"), t("kv_norm"), t("wo_a"), t("wo_b"), t("sink"), t("index_q"), t("index_weights")};
        a.compression = {t("kw"), t("gw"), t("norm"), t("iw"), t("knorm")};
        if (!scheduled) {
            a.ring = T::empty(rt, {size_t(layout.capacity), 1, c.at("head_dim")}, D::kBFloat16);
            a.carry = T::empty(rt, {1, 2, c.at("head_dim")}, D::kFloat32);
        }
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
    if (generation) {
        auto get = [&](const char *k) { return borrow(tensors[k]); };
        generate(rt, group, c, std::move(layers), engram, {get("embedding"), get("norm"), get("head")}, tokens,
                 get("local_rope"), get("compressed_rope"), get("logits"), get("sampled"), get("normalized"), get("residuals"), get("coeffs"), hashes, graph);
        return;
    }
    DecoderState state{borrow(tensors["streams"]), borrow(tensors["mixes"])};
    if (tensors.contains("restored")) {
        connected(rt, group, c, std::move(layers), engram, state, tokens, hashes, borrow(tensors["local_rope"]),
                  borrow(tensors["compressed_rope"]), tensors["prompt"].cast<std::vector<int64_t>>(),
                  snapshots, borrow(tensors["restored"]), graph);
        return;
    }
    GlobalCache cache(rt, plan, {pages * page, pages * page, c.at("head_dim"), c.at("index_head_dim")});
    auto req = std::make_shared<RequestState>();
    req->block_table.resize(pages);
    std::iota(req->block_table.rbegin(), req->block_table.rend(), 0);
    req->state_tables = {{0}, req->block_table};
    ScheduleBatch batch;
    batch.requests = {req};
    batch.ends = {n};
    batch.input_token_count = n;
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
