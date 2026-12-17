#if defined(INFINILM_V4_DSPARK) && defined(WITH_MARS)
#include "global_state/forward_context.hpp"
#include "models/infinilm_model.hpp"
#include "models/models_registry.hpp"
#include <base/dspark_accept.h>
#include <base/dspark_advance.h>
#include <base/dspark_attention.h>
#include <base/dspark_commit.h>
#include <base/dspark_concat.h>
#include <base/dspark_embed.h>
#include <base/dspark_feed_forward.h>
#include <base/dspark_head.h>
#include <base/dspark_increment.h>
#include <base/dspark_markov.h>
#include <base/dspark_post.h>
#include <base/dspark_pre.h>
#include <base/dspark_rope_table.h>
#include <base/dspark_tail.h>
#include <base/dspark_tp_greedy.h>
#include <base/dspark_update.h>
#include <common/dspark_workspace.h>
#include <infini/ops.h>
#include <infiniccl/comm.h>
#include <iostream>
#include <map>
#include <numeric>

namespace infinilm::models::deepseek_v4 {
namespace {
namespace rt = infini::rt::runtime;
using namespace infini::ops;
using T = runtime::Tensor;
using V = std::vector<T>;
using W = DSparkWeights;
using D = runtime::DataType;
constexpr auto bf = D::kBFloat16, fp = D::kFloat32, i64 = D::kInt64;
using I = int64_t;
static void check(bool ok, const char *why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}
static auto arg(T t) { return t->view(); }
static auto arg(V tensors) {
    std::vector<infini::ops::Tensor> views;
    for (auto t : tensors) {
        views.push_back(arg(t));
    }
    return views;
}
static double arg(double x) { return x; }
template <class A>
static I arg(A n) { return I(n); }
struct Replay {
    T token, start, output, features;
    V retained;
    std::unique_ptr<DsparkWorkspace> workspace;
    rt::Graph graph = nullptr;
    rt::GraphExec exec = nullptr;
    ~Replay() {
        if (exec) {
            rt::GraphExecDestroy(exec);
        }
        if (graph) {
            rt::GraphDestroy(graph);
        }
    }
};

class DsparkModel final : public InfinilmModel {
    runtime::Runtime &r;
    infinicclComm_t comm;
    size_t local, k, noise, vocab;
    std::vector<int> ratios;
    DsparkTpHandle handle;
    W global;
    std::vector<W> layers, draft;
    std::vector<V> caches, windows;
    T tables[2], positions, one, token, start;
    bool compact = false;
    size_t remaining = 0;
    std::map<std::pair<size_t, bool>, Replay> graphs;
    Replay *recording = nullptr;
    Replay *active = nullptr;
    bool prefill_compact = false;
    std::unique_ptr<Replay> prefill_graph;

    template <class Op, class... A>
    void run(A... a) {
        Op::Call(handle, Op::DefaultConfig(infini::rt::Device::Type::kMars), arg(a)...);
    }
    T alloc(runtime::Shape shape, D dtype = bf) {
        auto t = T::empty(r, shape, dtype);
        if (recording) {
            recording->retained.push_back(t);
        }
        return t;
    }
    T upload(const std::vector<I> &ids, runtime::Shape shape) {
        auto dst = alloc(shape, i64);
        check(ids.size() == dst->numel(), "invalid host data");
        r.memcpyH2D(dst->data(), ids.data(), dst->nbytes(), false);
        return dst;
    }
    T zeros(runtime::Shape shape, D dtype = bf) {
        auto t = alloc(shape, dtype);
        r.setDeviceMemoryAsync(t->data(), 0, t->nbytes(), r.stream());
        return t;
    }
    T join(V tensors, size_t axis) {
        if (tensors.size() == 1) {
            return tensors[0];
        }
        auto shape = tensors.at(0)->shape();
        shape.at(axis) = 0;
        for (auto t : tensors) {
            shape[axis] += t->size(axis);
        }
        auto out = alloc(shape, tensors[0]->dtype());
        run<DsparkConcat>(tensors, axis, out);
        return out;
    }
    void reduce(T t) {
        check(t->dtype() == bf && t->is_contiguous(), "invalid TP partial");
        check(infinicclAllReduce(t->data(), t->data(), t->numel(), infinicclBFloat16, infinicclSum, comm, r.stream()) == infinicclSuccess, "TP reduction");
    }
    T greedy(T logits, size_t b) {
        auto n = logits->size(0);
        auto out = alloc({b, n / b}, i64);
        run<DsparkTpGreedy>(logits, local, out);
        return out;
    }
    V cache(int ratio) {
        size_t slack = k ? 8 : 0;
        V state{zeros({16, 128 + slack + (ratio > 0 ? (8192 + slack) / ratio : 0), 512})};
        if (ratio > 0) {
            state.push_back(zeros({16, (ratio == 4 ? 8 : ratio) + slack, ratio == 4 ? 2048u : 1024u}, fp));
        }
        if (ratio == 4) {
            state.push_back(zeros({16, 2048 + slack / 4, 128}));
            state.push_back(zeros({16, 8 + slack, 512}, fp));
        }
        return state;
    }
    void validate_weights() const {
        auto expect = [](const W &w, const std::string &key, D dtype, runtime::Shape shape) {
            const auto &t = w.at(key);
            if (t->dtype() != dtype || t->shape() != shape) {
                throw std::invalid_argument("invalid DSpark tensor: " + key);
            }
        };
        auto head = [&](const W &w) {
            expect(w, "hc_head_fn", fp, {4, 16384});
            expect(w, "hc_head_scale", fp, {1});
            expect(w, "hc_head_base", fp, {4});
            expect(w, "norm.weight", bf, {4096});
        };
        expect(global, "embed.weight", bf, {vocab, 4096});
        expect(global, "head.weight", bf, {vocab / 8, 4096});
        head(global);
        bool packed = model_config_->get<std::string>("expert_dtype") == "int4";
        if (k) {
            auto &first = draft.front();
            auto &last = draft.back();
            expect(first, "main_proj", bf, {4096, 12288});
            expect(first, "main_norm", bf, {4096});
            expect(last, "markov1", bf, {vocab, 256});
            expect(last, "markov2", bf, {vocab / 8, 256});
            if (packed) {
                expect(first, "draft_embed", bf, {vocab, 4096});
                expect(last, "draft_head", bf, {vocab / 8, 4096});
            }
            head(last);
        }
        for (size_t i = 0; i < layers.size() + draft.size(); ++i) {
            bool proposal = i >= layers.size();
            auto &w = proposal ? draft.at(i - layers.size()) : layers.at(i);
            for (std::string h : {"attn", "ffn"}) {
                expect(w, h + "0", fp, {24, 16384});
                expect(w, h + "1", fp, {3});
                expect(w, h + "2", fp, {24});
                expect(w, h + "3", bf, {4096});
            }
            auto matrix = [&](std::string key, size_t rows, size_t cols) {
                expect(w, key + "0", D::kInt8, {rows, cols});
                expect(w, key + "1", fp, {rows, 1});
            };
            matrix("qkv", 1536, 4096);
            matrix("qb", 4096, 1024);
            matrix("ob", 4096, 1024);
            matrix("shared", 4096, 4096);
            matrix("shared_down", 4096, 2048);
            expect(w, "qn", bf, {1024});
            expect(w, "kn", bf, {512});
            expect(w, "sink", fp, {8});
            expect(w, "oa", bf, {1024, 4096});
            expect(w, "gate", bf, {256, 4096});
            if (i < 3) {
                expect(w, "route", i64, {vocab, 6});
            } else {
                expect(w, "route", fp, {256});
            }
            auto expert = [&](std::string key, size_t rows, size_t cols) {
                expect(w, key + "0", packed ? D::kInt32 : D::kInt8, {256, rows, packed ? cols / 8 : cols});
                expect(w, key + "1", fp, packed ? runtime::Shape{256, 1, rows} : runtime::Shape{256, rows, 1});
            };
            expert("up", 512, 4096);
            expert("down", 4096, 256);
            if (proposal || i < 2) {
                continue;
            }
            size_t ratio = ratios.at(i);
            auto compress = [&](std::string key, size_t dim) {
                size_t depth = ratio == 4 ? 2 * dim : dim;
                expect(w, key + "0", bf, {2 * depth, 4096});
                expect(w, key + "1", fp, {ratio, depth});
                expect(w, key + "2", bf, {dim});
            };
            compress("compress", 512);
            if (ratio == 4) {
                compress("index", 128);
                matrix("iq", 8192, 1024);
                expect(w, "iw", bf, {64, 4096});
            }
        }
    }

    void load(const W &shard) {
        check(global.empty(), "DSpark weights already loaded");
        layers.resize(43);
        draft.resize(k ? 3 : 0);
        for (auto &[name, t] : shard) {
            check(t && t->device() == r.device() && t->is_contiguous(), "invalid DSpark shard");
            auto sep = name.find('/');
            if (sep == std::string::npos) {
                global.emplace(name, t);
            } else {
                auto &group = name.front() == 'd' ? draft : layers;
                group.at(std::stoul(name.substr(1, sep - 1))).emplace(name.substr(sep + 1), t);
            }
        }
        validate_weights();
        std::vector<I> ids(8200);
        std::iota(ids.begin(), ids.end(), 0);
        positions = upload(ids, {8200});
        one = upload({1}, {1});
        for (size_t i = 0; i < 2; ++i) {
            tables[i] = alloc({8200, 32, 2}, fp);
            run<DsparkRopeTable>(global.at("embed.weight"), i, tables[i]);
        }
        for (size_t i = 0; i < 43; ++i) {
            caches.push_back(cache(ratios.at(i)));
        }
        for (size_t i = 0; i < draft.size(); ++i) {
            windows.push_back(cache(-1));
        }
        r.syncStream();
        if (!local) {
            std::cerr << "InferEngine RankWorker DsparkModel TP8 k=" << k << " expert=" << model_config_->get<std::string>("expert_dtype") << std::endl;
        }
    }
    std::pair<T, T> project(T ids, T pos, bool pre = false, size_t off = 0, bool proposal = false) {
        size_t b = ids->size(0), s = ids->size(1), n = b * s;
        auto &blocks = proposal ? draft : layers;
        auto &state = proposal ? windows : caches;
        auto x = alloc({n, 4, 4096});
        run<DsparkEmbed>(ids, proposal && blocks.front().count("draft_embed") ? blocks.front().at("draft_embed") : global.at("embed.weight"), x);
        V tails;
        auto h = alloc({n, 4096}), alpha = alloc({n, 4}, fp), beta = alloc({n, 16}, fp);
        auto y = alloc({n, 4096}), shared = alloc({n, 4096}), residual = alloc({n, 4, 4096});
        for (size_t i = 0; i < blocks.size(); ++i) {
            auto &w = blocks[i];
            int ratio = proposal ? -1 : ratios[i];
            V a;
            for (auto key : {"qkv0", "qkv1", "qn", "kn", "qb0", "qb1", "sink", "oa", "ob0", "ob1"}) {
                a.push_back(w.at(key));
            }
            if (ratio > 0) {
                for (auto key : {"compress0", "compress1", "compress2"}) {
                    a.push_back(w.at(key));
                }
            }
            if (ratio == 4) {
                for (auto key : {"index0", "index1", "index2", "iq0", "iq1", "iw"}) {
                    a.push_back(w.at(key));
                }
            }
            run<DsparkPre>(x, w.at("attn0"), w.at("attn1"), w.at("attn2"), w.at("attn3"), h, alpha, beta);
            run<DsparkAttention>(h, tables[!proposal && i >= 2], pos, a, ratio, k ? 136 : 128, pre, off, b, s, compact, y, state[i]);
            reduce(y);
            run<DsparkPost>(x, alpha, beta, y, residual);
            run<DsparkPre>(residual, w.at("ffn0"), w.at("ffn1"), w.at("ffn2"), w.at("ffn3"), h, alpha, beta);
            run<DsparkFeedForward>(h, ids, w.at("gate"), w.at("route"), w.at("up0"), w.at("up1"), w.at("down0"), w.at("down1"), w.at("shared0"), w.at("shared1"), w.at("shared_down0"), w.at("shared_down1"), !proposal && i < 3, y, shared);
            reduce(y);
            run<Add>(y, shared, 1.0, y);
            run<DsparkPost>(residual, alpha, beta, y, x);
            if (k && !proposal && i >= 40) {
                tails.push_back(alloc({b, std::min<size_t>(s, 128), 4096}));
                run<DsparkTail>(x, b, s, tails.back());
            }
        }
        auto &p = proposal ? blocks.back() : global;
        auto logits = alloc({pre ? b : n, vocab / 8});
        run<DsparkHead>(x, p.at("hc_head_fn"), p.at("hc_head_scale"), p.at("hc_head_base"), p.at("norm.weight"), p.count("draft_head") ? p.at("draft_head") : global.at("head.weight"), b, s, pre, logits);
        if (proposal) {
            return {logits, {}};
        }
        return {greedy(logits, b), k ? join(tails, 2) : T{}};
    }
    void update(T features, T pos, V accepted) {
        V w{draft[0].at("main_proj"), draft[0].at("main_norm")}, kv;
        for (size_t i = 0; i < 3; i++) {
            for (auto key : {"qkv0", "qkv1", "kn"}) {
                w.push_back(draft[i].at(key));
            }
            kv.push_back(windows[i][0]);
        }
        run<DsparkUpdate>(features, pos, tables[0], w, accepted, kv);
    }
    template <class Body>
    void capture(Replay &g, Body body) {
        r.syncStream();
        g.workspace = reserve_dspark_workspace(r.device().index(), r.stream());
        check(rt::StreamBeginCapture(r.stream(), rt::StreamCaptureMode::kStreamCaptureModeRelaxed) == rt::kSuccess, "graph capture");
        recording = &g;
        try {
            body();
        } catch (...) {
            recording = nullptr;
            rt::StreamEndCapture(r.stream(), &g.graph);
            g.workspace->finish();
            throw;
        }
        recording = nullptr;
        auto status = rt::StreamEndCapture(r.stream(), &g.graph);
        g.workspace->finish();
        check(status == rt::kSuccess && g.graph, "graph end");
        check(rt::GraphInstantiate(&g.exec, g.graph) == rt::kSuccess, "graph instantiate");
    }
    // Keep a single prefill shape. All full microbatches replay into the
    // leading rows. Reverse order lets us copy their cache to disjoint slots
    // without ever overwriting a completed request.
    std::pair<T, T> prompt(T ids, T pos, size_t off, bool graph) {
        const auto m = ids->size(0), s = ids->size(1);
        if (!graph || s % 128 || ids->numel() < 1024) {
            return project(ids, pos, true, off);
        }
        if (!prefill_graph || prefill_graph->token->shape() != ids->shape() || compact != prefill_compact) {
            if (prefill_graph) {
                r.syncStream();
                prefill_graph.reset();
                r.trimMemory();
            }
            prefill_compact = compact;
            prefill_graph = std::make_unique<Replay>();
            auto &g = *prefill_graph;
            g.token = alloc({m, s}, i64);
            copy(g.token, ids);
            auto first = project(g.token, pos, true, 0);
            capture(g, [&] {
                auto pair = project(g.token, pos, true, 0);
                g.output = pair.first;
                g.features = pair.second;
            });
            if (!local) {
                std::cerr << "Captured prefill Graph batch=" << m << " length=" << s << std::endl;
            }
            if (!off) {
                return first;
            }
        }
        auto &g = *prefill_graph;
        copy(g.token, ids);
        check(rt::GraphLaunch(g.exec, r.stream()) == rt::kSuccess, "prefill graph replay");
        if (off) {
            for (auto &layer : caches) {
                for (auto &cache : layer) {
                    auto src = cache->narrow({{0, 0, m}});
                    copy(cache->narrow({{0, off, m}}), src);
                }
            }
        }
        auto snapshot = [&](T t) {
            T out = alloc(t->shape(), t->dtype());
            copy(out, t);
            return out;
        };
        return {snapshot(g.output), k ? snapshot(g.features) : T{}};
    }

    T prefill(const DSparkRequest &req) {
        size_t b = req.prompts.size(), s = req.prompts.at(0).size();
        check(b <= 16 && s && req.budget > 0 && s + req.budget <= 8192, "invalid batch");
        compact = s + req.budget <= 2048;
        remaining = req.budget - 1;
        active = nullptr;
        size_t step = 8192 / s, groups = (b + step - 1) / step;
        V first(groups), tails(groups);
        for (size_t group = groups; group-- > 0;) {
            size_t off = group * step;
            size_t m = std::min(b - off, step);
            std::vector<I> host;
            for (size_t j = off; j < off + m; j++) {
                check(req.prompts[j].size() == s, "unequal lengths");
                for (auto id : req.prompts[j]) {
                    check(id >= 0 && size_t(id) < vocab, "invalid token");
                    host.push_back(id);
                }
            }
            auto result = prompt(upload(host, {m, s}), positions->narrow({{0, 0, s}}), off, req.graph && (!off || m == step));
            first[group] = result.first;
            if (k) {
                tails[group] = result.second;
            }
        }
        token = join(first, 0);
        start = upload(std::vector<I>(b, s), {b});
        if (!k) {
            return token;
        }
        auto features = join(tails, 0);
        size_t n = features->size(1);
        update(features, positions->narrow({{0, s - n, n}}), {});
        return join({upload(std::vector<I>(b, 1), {b, 1}), token}, 1);
    }
    T block(T anchor, T offset) {
        if (!k) {
            return project(anchor, offset).first;
        }
        auto b = anchor->size(0);
        auto query = alloc({b, k}, i64), pos = alloc({b, k + 1}, i64), dp = alloc({b, k}, i64);
        run<DsparkAdvance>(anchor, offset, positions, noise, query, pos, dp);
        auto logits = project(query, dp->view({b * k}), false, 0, true).first;
        V seq{anchor};
        auto scores = alloc({b, vocab / 8}, fp);
        for (size_t j = 0; j < k; j++) {
            run<DsparkMarkov>(logits, seq.back(), draft.back().at("markov1"), draft.back().at("markov2"), j, scores);
            seq.push_back(greedy(scores, b));
        }
        auto candidate = join(seq, 1);
        auto [verified, features] = project(candidate, pos->view({b * (k + 1)}));
        auto count = alloc({b}, i64);
        run<DsparkAccept>(candidate, verified, count);
        update(features, pos, {count});
        return join({count->view({b, 1}), verified}, 1);
    }
    void copy(T to, T from) {
        check(to->nbytes() == from->nbytes(), "graph copy mismatch");
        r.memcpyD2D(to->data(), from->data(), to->nbytes());
    }
    void advance(T anchor, T position, T out) {
        if (k) {
            run<DsparkCommit>(out->narrow({{1, 1, k + 1}}), out->narrow({{1, 0, 1}})->view({anchor->size(0)}), anchor, position);
        } else {
            copy(anchor, out);
            run<DsparkIncrement>(one, position);
        }
    }
    T replay() {
        auto b = token->size(0);
        auto [it, fresh] = graphs.try_emplace({b, compact});
        auto &g = it->second;
        if (fresh) {
            g.token = alloc({b, 1}, i64);
            g.start = alloc({b}, i64);
            copy(g.token, token);
            copy(g.start, start);
            for (int j = 0; j < 2; j++) {
                block(g.token, g.start);
            }
            capture(g, [&] {
                g.output = block(g.token, g.start);
                advance(g.token, g.start, g.output);
            });
            if (!local) {
                std::cerr << "Captured " << (k ? "DSpark" : "decode") << " Graph batch=" << b << " short=" << (compact ? "True" : "False") << " k=" << k << " native=RankWorker" << std::endl;
            }
        }
        if (active != &g) {
            copy(g.token, token);
            copy(g.start, start);
            token = g.token;
            start = g.start;
            active = &g;
        }
        check(rt::GraphLaunch(g.exec, r.stream()) == rt::kSuccess, "graph replay");
        return g.output;
    }
    T decode(bool graph) {
        check(bool(token), "missing prefill");
        if (graph) {
            return replay();
        }
        auto out = block(token, start);
        advance(token, start, out);
        return out;
    }
    // Slots are in increasing order. A destination never overlaps a later
    // source. Move the target KV, compression state and draft windows together.
    void retain_rows(const std::vector<size_t> &keep) {
        check(token && start && keep.size() < token->size(0), "invalid DSpark selection");
        for (size_t i = 0; i < keep.size(); ++i) {
            check(keep[i] < token->size(0) && (!i || keep[i - 1] < keep[i]), "invalid DSpark row");
        }
        auto move_rows = [&](T t) {
            for (size_t i = 0; i < keep.size(); ++i) {
                if (i != keep[i]) {
                    copy(t->narrow({{0, i, 1}}), t->narrow({{0, keep[i], 1}}));
                }
            }
        };
        for (auto *group : {&caches, &windows}) {
            for (auto &layer : *group) {
                for (auto &state : layer) {
                    move_rows(state);
                }
            }
        }
        move_rows(token);
        move_rows(start);
        token = token->narrow({{0, 0, keep.size()}});
        start = start->narrow({{0, 0, keep.size()}});
        active = nullptr;
    }
    Output execute(const DSparkRequest &req) {
        if (req.shards) {
            load(req.shards->at(local));
        }
        check(!global.empty(), "weights missing");
        T t;
        if (!req.prompts.empty()) {
            t = prefill(req);
        } else if (k) {
            if (!req.keep.empty()) {
                retain_rows(req.keep);
            }
            t = decode(req.graph);
        } else {
            check(remaining > 0, "decode exceeded request budget");
            // Amortize host synchronization. Each replay consumes only the
            // previous target argmax, with no proposal or history lookup.
            const size_t steps = req.graph ? std::min<size_t>(req.streaming ? 4 : 16, remaining) : 1;
            const size_t batch = token->size(0);
            // Graph replays overwrite the same output. Pack snapshots in step
            // order on the device and transpose the small ID matrix on the CPU.
            if (local == 0) {
                t = alloc({steps, batch}, i64);
            }
            for (size_t i = 0; i < steps; ++i) {
                auto next = decode(req.graph);
                if (local == 0) {
                    copy(t->narrow({{0, i, 1}}), next);
                }
            }
            remaining -= steps;
        }
        Output result{};
        if (local == 0) {
            std::vector<I> host(t->numel());
            r.memcpyD2H(host.data(), t->data(), t->nbytes());
            size_t n = t->size(1);
            if (!k && req.prompts.empty()) {
                result.dspark_rows.resize(n);
                for (size_t j = 0; j < host.size(); ++j) {
                    result.dspark_rows[j % n].push_back(host[j]);
                }
                return result;
            }
            for (size_t i = 0; i < host.size(); i += n) {
                result.dspark_rows.emplace_back(host.begin() + i, host.begin() + i + n);
            }
        }
        return result;
    }

public:
    DsparkModel(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> cfg, const engine::distributed::RankInfo &rank, backends::AttentionBackend, const layers::moe::EPConfig &)
        : r(runtime), comm(rank.comm), local(rank.tp_rank), k(cfg->get<size_t>("dspark_steps")), noise(cfg->get<size_t>("dspark_noise_token_id")), vocab(cfg->get<size_t>("vocab_size")), ratios(cfg->get<std::vector<int>>("compress_ratios")) {
        validate_runtime_construction(cfg, r, rank);
        check(r.device().type() == runtime::Device::Type::kMars && comm && rank.tp_size == 8 && rank.pp_size == 1 && k <= 4 && ratios.size() >= 43 && vocab % 8 == 0, "unsupported DSpark configuration");
        check(vocab == 129280 && noise < vocab, "invalid DSpark vocabulary");
        for (size_t i = 0; i < 43; i++) {
            check(ratios[i] == (i < 2 ? 0 : i % 2 ? 128
                                                  : 4),
                  "invalid DSpark compression");
        }
        model_config_ = std::move(cfg);
        handle.comm = comm;
        handle.set_stream(r.stream());
    }
    Output forward(const Input &input, global_state::ForwardContext &ctx) const override {
        check(ctx.runtime == &r && input.dspark.active, "invalid DSpark forward context");
        return const_cast<DsparkModel *>(this)->execute(input.dspark);
    }
};
std::shared_ptr<config::ModelConfig> dspark_config(std::shared_ptr<config::ModelConfig> cfg) {
    auto &json = cfg->get_config_json();
    json["num_experts"] = json.at("n_routed_experts");
    json["intermediate_size"] = json.at("moe_intermediate_size");
    cfg->set_rope_algo(layers::RoPE::Algo::GPT_J);
    return cfg;
}
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(deepseek_v4, DsparkModel, dspark_config);
} // namespace
} // namespace infinilm::models::deepseek_v4
#endif
