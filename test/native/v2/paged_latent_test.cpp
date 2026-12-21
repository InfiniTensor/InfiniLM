// Offline Hygon differential. dsv41_attention_reference.py emits rank-local
// weights and hidden inputs. No precomputed attention activations are used.
#include "v2/models/deepseek_v41/attention_projection.hpp"
#include "v2/models/deepseek_v41/latent_projection.hpp"
#include "v2/models/deepseek_v41/paged_attention.hpp"
#include "v2/models/deepseek_v41/scheduled_state.hpp"
#include <fstream>
#include <iostream>
#include <numeric>

using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;
using T = runtime::Tensor;
using D = runtime::DataType;

static void verify(runtime::Runtime &rt, nlohmann::json text, int layer, bool graph, bool compact = false) {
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
    CompressionWeights w;
    AttentionWeights a{load("wq_a", {1280, 5120}), load("q_norm", {1280}), load("wq_b", {heads * 512, 1280}), load("wkv", {512, 5120}), load("kv_norm", {512}), load("wo_a", {out_rank, 4096}), load("wo_b", {5120, out_rank}), load("sink", {heads}, D::kFloat32), {}, {}};
    if (ratio) {
        w = {load("kw", {512, 5120}), ratio == 2 ? load("gw", {512, 5120}) : T{}, load("norm", {512}), load("iw", {128, 512}), load("knorm", {128})};
        a.index_q = load("index_q", {4096, 1280});
        a.index_weights = load("index_weights", {32, 5120});
    }
    auto x = load("x", {count, 5120});
    auto rope = load("rope_cache", {count, 64}, D::kFloat32);
    auto carry = alloc({1, 2, 512}, D::kFloat32), ring = alloc({256, 1, 512});
    GlobalCache cache(rt, plan, {pages * page, pages * page, 512, 128});
    auto req = std::make_shared<RequestState>();
    req->block_table.resize(pages);
    std::iota(req->block_table.rbegin(), req->block_table.rend(), 0);
    req->state_tables = {{0}, req->block_table};
    auto table = ints(req->block_table)->view({1, pages});
    size_t start = 0;
    for (size_t n : std::vector<size_t>{1, 127, 1, 271, count - 401, 1}) {
        ScheduleBatch b;
        req->num_computed_tokens = start;
        b.requests = {req};
        b.ends = {start + n};
        b.input_token_count = n;
        WindowLayout layout{plan.window, 256, 1, 1, int(n)};
        ScheduledState state;
        state.prepare(b, layout, page, page);
        PagedAttention attn(rt, plan, text, n, 32, count);
        WindowWorkspace window(rt, layout, 512, attn.extra_rows());
        LatentProjection projection(rt, n, 512, 128, text.at("rms_norm_eps").get<float>());
        auto writes = ints(ratio == 1 ? state.full_writes : state.pair_writes);
        auto positions = ints(ratio == 1 ? state.full_rope : state.pair_rope);
        auto absolute = ints(state.full_rope);
        AttentionProjection projections(rt, text, n, tp);
        PageView view{table, ints(state.requests), ints(ratio == 1 ? state.full_lengths : state.pair_lengths), page};
        auto slice = [&](const T &t) { return t->narrow({{0, start, n}}); };
        auto y = alloc({n, heads, 512}), before_output = alloc(y->shape()), result = alloc({n, 5120});
        auto reused = compact ? alloc(y->shape()) : T{};
        upload(window.descriptors(), state.windows);
        auto step = [&] {
            window.prepare(rt);
            projections.prepare(rt, a, slice(x), absolute, rope, ratio != 0, window.current());
            if (ratio) {
                projection.publish(rt, cache, layer, w, slice(x), window.slots(), window.positions(), carry, positions, rope, writes);
            }
            window.stage(rt, ring);
            attn.begin_batch();
            auto q = projections.query(), iq = projections.index_query(), weights = projections.head_weights();
            if (ratio) {
                attn.forward(rt, layer, cache, view, window, iq, weights, q, a.sink, y);
            } else {
                sparse_attention(rt, q, window.bank(), window.indices(), a.sink, y);
            }
            if (compact) {
                attn.forward(rt, 24, cache, view, window, iq, weights, q, a.sink, y);
                attn.forward(rt, 25, cache, view, window, T{}, T{}, q, a.sink, reused);
            }
            // Test-only snapshot: finish consumes y in place.
            before_output->copy_from(rt, y);
            projections.finish(rt, a, absolute, rope, y, result);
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
    std::cout << "layer=" << layer << " graph=" << graph << " tokens=" << start << std::endl;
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
    save("gathered", kv);
    save("keys", keys);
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
}
