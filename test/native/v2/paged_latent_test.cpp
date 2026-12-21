// Offline Hygon differential. dsv41_attention_reference.py emits rank-local
// weights and hidden inputs. No precomputed attention activations are used.
#include "v2/models/deepseek_v41/rank_attention.hpp"
#include "v2/models/deepseek_v41/scheduled_state.hpp"
#include <fstream>
#include <iostream>
#include <numeric>

using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;
using T = runtime::Tensor;
using D = runtime::DataType;

static void verify(runtime::Runtime &rt, nlohmann::json text, int layer, bool graph, bool compact = false, bool packed = false) {
    // A separate structural check: force pruning and reuse with a small
    // candidate budget, reusing layer 20's inputs rather than layer 24 weights.
    if (compact) {
        text["candidate_topk_blocks"] = 66;
    }
    StatePlan plan(text);
    const int ratio = plan.layers.at(layer).ratio;
    const size_t count = 576 * std::max(1, ratio) + 1, page = 64, pages = (count + page - 1) / page;
    const size_t tp = layer == 20 ? 4 : 8, heads = 64 / tp, out_rank = 8192 / tp;
    auto dir = std::to_string(layer) + "/";
    auto alloc = [&](runtime::Shape shape, D type = D::kBFloat16) { return T::empty(rt, shape, type); };
    auto load = [&](const char *name, runtime::Shape shape, D type = D::kBFloat16) {
        auto t = alloc(shape, type);
        std::vector<char> bytes(t->nbytes());
        std::ifstream in(dir + name, std::ios::binary);
        if (!in.read(bytes.data(), bytes.size()) || in.peek() != EOF) {
            throw std::runtime_error(dir + name);
        }
        rt.memcpyH2D(t->data(), bytes.data(), bytes.size(), false);
        return t;
    };
    auto save = [&](const char *name, const T &t, bool first = true) {
        std::vector<char> bytes(t->nbytes());
        rt.memcpyD2H(bytes.data(), t->data(), bytes.size());
        std::ofstream file(dir + (compact ? "compact-" : "") + (graph ? "graph-" : "") + name, std::ios::binary | (first ? std::ios::trunc : std::ios::app));
        if (!file.write(bytes.data(), bytes.size())) {
            throw std::runtime_error(name);
        }
    };
    auto upload = [&](T &t, const auto &v) {
        if (v.size() * sizeof(v.front()) != t->nbytes()) {
            throw std::runtime_error("wrong upload size");
        }
        rt.memcpyH2D(t->data(), v.data(), t->nbytes(), false);
    };
    auto ints = [&](const auto &v) {
        auto t = alloc({v.size()}, sizeof(v.front()) == 8 ? D::kInt64 : D::kInt32);
        upload(t, v);
        return t;
    };
    AttentionLayer weights;
    auto &a = weights.weights;
    a = {load("wq_a", {1280, 5120}), load("q_norm", {1280}), load("wq_b", {heads * 512, 1280}), load("wkv", {512, 5120}), load("kv_norm", {512}), load("wo_a", {out_rank, 4096}), load("wo_b", {5120, out_rank}), load("sink", {heads}, D::kFloat32), {}, {}};
    if (ratio) {
        weights.compression = {load("kw", {512, 5120}), ratio == 2 ? load("gw", {512, 5120}) : T{}, load("norm", {512}), load("iw", {128, 512}), load("knorm", {128})};
        a.index_q = load("index_q", {4096, 1280});
        a.index_weights = load("index_weights", {32, 5120});
    }
    auto x = load("x", {count, 5120});
    auto rope = load("rope_cache", {count, 64}, D::kFloat32);
    const size_t batch = packed ? 2 : 1;
    weights.carry = alloc({batch, 2, 512}, D::kFloat32);
    weights.ring = alloc({256 * batch, 1, 512});
    GlobalCache cache(rt, plan, {batch * pages * page, batch * pages * page, 512, 128});
    auto req = std::make_shared<RequestState>();
    req->block_table.resize(pages);
    std::iota(req->block_table.rbegin(), req->block_table.rend(), 0);
    req->state_tables = {{0}, req->block_table};
    auto other = std::make_shared<RequestState>();
    other->block_table.resize(pages);
    std::iota(other->block_table.begin(), other->block_table.end(), int(pages));
    other->state_tables = {{1}, other->block_table};
    size_t start = 0, chunk = 0;
    for (size_t n : std::vector<size_t>{1, 127, 1, 271, count - 401, 1}) {
        const size_t rows = n * batch;
        ScheduleBatch b;
        b.requests = {req};
        auto input = x->narrow({{0, start, n}});
        // Swap order across chunks, including an unfinished pair. The second
        // request reads different embeddings and owns a disjoint set of pages.
        const size_t offset = packed && chunk++ % 2 ? n : 0;
        if (packed) {
            b.requests.push_back(other);
            if (offset) {
                std::swap(b.requests[0], b.requests[1]);
            }
            input = alloc({rows, 5120});
            input->narrow({{0, offset, n}})->copy_from(rt, x->narrow({{0, start, n}}));
            input->narrow({{0, n - offset, n}})->copy_from(rt, x->narrow({{0, count - start - n, n}}));
        }
        std::vector<int32_t> pages_in_order;
        for (auto &r : b.requests) {
            r->num_computed_tokens = start;
            const auto &blocks = ratio == 2 ? r->state_tables.at(StatePlan::pair_group) : r->block_table;
            pages_in_order.insert(pages_in_order.end(), blocks.begin(), blocks.end());
        }
        b.ends.assign(batch, start + n);
        b.input_token_count = rows;
        WindowLayout layout{plan.window, 256, int(batch), int(batch), int(rows)};
        ScheduledState state;
        state.prepare(b, layout, page, page);
        RankAttention rank(rt, text, layout, tp, 32, count);
        auto &window = rank.window;
        auto &attn = rank.sparse;
        auto &projections = rank.projections;
        AttentionBatch meta{ints(state.full_rope), rope, {}, {}};
        auto &global = ratio == 2 ? meta.pairs : meta.full;
        global.view = {ints(pages_in_order)->view({batch, pages}), ints(state.requests), ints(ratio == 2 ? state.pair_lengths : state.full_lengths), page};
        global.writes = ints(ratio == 2 ? state.pair_writes : state.full_writes);
        global.rope_positions = ratio == 2 ? ints(state.pair_rope) : meta.positions;
        auto y = alloc({rows, heads, 512}), before_output = alloc(y->shape()), result = alloc({rows, 5120});
        auto reused = compact ? alloc(y->shape()) : T{};
        upload(window.descriptors(), state.windows);
        auto step = [&] {
            rank.begin_batch(rt);
            rank.attend(rt, layer, weights, cache, meta, input, y);
            if (compact) {
                auto q = projections.query();
                attn.forward(rt, 24, cache, global.view, window, projections.index_query(), projections.head_weights(), q, a.sink, y);
                attn.forward(rt, 25, cache, global.view, window, T{}, T{}, q, a.sink, reused);
            }
            // Test-only snapshot: finish consumes y in place.
            before_output->copy_from(rt, y);
            rank.finish(rt, weights, meta, y, result);
        };
        if (graph) {
            rt.startGraphRecording(true);
            step();
            auto g = rt.stopGraphRecording();
            auto stats = g->execution_report();
            if (stats.device_graph_segments != 1 || stats.host_segments) {
                throw std::runtime_error("not device only");
            }
            g->run();
            rt.syncStream();
        } else {
            step();
            rt.syncStream();
        }
        if (packed) {
            save("packed-out", before_output->narrow({{0, offset, n}}), start == 0);
            save("packed-ids", attn.positions()->narrow({{0, offset, n}}), start == 0);
            save("packed-iq", projections.index_query()->narrow({{0, offset, n}}), start == 0);
            save("packed-q", projections.query()->narrow({{0, offset, n}}), start == 0);
            save("packed", result->narrow({{0, offset, n}}), start == 0);
            start += n;
            continue;
        }
        if (ratio) {
            save("indices", attn.positions(), start == 0);
            save("index_query", projections.index_query(), start == 0);
            save("head_weights", projections.head_weights(), start == 0);
        }
        save("out", before_output, start == 0);
        save("projection", result, start == 0);
        if (compact) {
            save("reused", reused, start == 0);
            save("blocks", attn.candidates(), start == 0);
        }
        start += n;
    }
    std::cout << "layer=" << layer << " graph=" << graph << " batch=" << batch << " tokens=" << start << std::endl;
    if (!ratio) {
        return;
    }
    std::vector<int32_t> ids;
    for (size_t i = 0; i < count / ratio; i++) {
        ids.push_back(StatePlan::global_row(*req, ratio, (i + 1) * ratio - 1, page));
    }
    auto rows = ints(ids), kv = alloc({ids.size(), 512}), keys = alloc({ids.size(), 128});
    cache.gather_kv(rt, layer, rows, kv);
    cache.gather_keys(rt, layer, rows, keys);
    rt.syncStream();
    save(packed ? "packed-kv" : "gathered", kv);
    save(packed ? "packed-keys" : "keys", keys);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("expected config.json");
    }
    const auto text = nlohmann::json::parse(std::ifstream(argv[1])).at("text_config");
    auto rt = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    rt->activate();
    for (int layer : {0, 2, 20}) {
        verify(*rt, text, layer, false);
        verify(*rt, text, layer, true);
    }
    verify(*rt, text, 20, true, true);
    verify(*rt, text, 2, false, false, true);
    verify(*rt, text, 2, true, false, true);
}
