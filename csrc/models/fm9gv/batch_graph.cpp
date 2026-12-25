#include "batch_graph.hpp"

#if __has_include(<infini/ascend/graph.hpp>)
#include "prepare_state.hpp"
#include <algorithm>
#include <array>
#include <fstream>
#include <infini/ascend/graph.hpp>
#include <infini/ops.h>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>

namespace infinilm::models::fm9gv {
namespace {
namespace ops = infini::ops::ascend::graph;
using T = ops::Value;
using Cache = ops::KV;
using ops::Step;
constexpr int vocab = 73448, depth = 62;

// The converted checkpoint folds scale_emb, scale_depth and lm_head scaling
// into FP16 weights. Check offsets and shapes before any device transfers.
class Weights {
    T file;
    nlohmann::json header;
    int64_t start, size;

public:
    explicit Weights(const std::string &path) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        size = in.tellg();
        int64_t len = 0;
        in.seekg(0);
        if (!in.read(reinterpret_cast<char *>(&len), 8) || len <= 0 || len >= 16 * 1024 * 1024 || len > size - 8) {
            throw std::invalid_argument("Invalid safetensors header");
        }
        std::string json(len, ' ');
        if (!in.read(json.data(), len)) {
            throw std::invalid_argument("Short safetensors header");
        }
        header = nlohmann::json::parse(json);
        start = 8 + len;
        file = ops::map_bytes(path, size);
    }
    T get(const std::string &name, std::vector<int64_t> shape) {
        auto &h = header.at(name + ".weight");
        auto offset = h.at("data_offsets").get<std::vector<int64_t>>();
        int64_t bytes = 2;
        for (auto dim : shape) {
            bytes *= dim;
        }
        if (h.at("dtype") != "F16" || h.at("shape") != shape || offset.size() != 2 || offset[0] < 0
            || offset[1] > size - start || offset[1] < offset[0] || offset[1] - offset[0] != bytes
            || (start + offset[0]) % 2 != 0) {
            throw std::invalid_argument("Invalid weight " + name);
        }
        return ops::half_view(file, start + offset[0], shape);
    }
};

// The capture stream owns these buffers. The public operators see ordinary
// strided tensors, never a packed weight pretending to be a dense tensor.
template <class Op, class... Args>
void submit(const Args &...args) {
    infini::ops::Handle handle;
    handle.set_stream(ops::current_stream());
    Op::Call(handle, Op::DefaultConfig(infini::ops::Device::Type::kAscend), args...);
}

T linear(const T &x, const T &weight) {
    auto input = ops::view(x);
    auto w = ops::view(weight);
    auto y = ops::empty_matrix(input.size(0), w.size(0));
    submit<infini::ops::Linear>(input, w, std::optional<infini::ops::Tensor>{}, ops::view(y));
    return y;
}

T embedding(const T &ids, const T &weight) {
    auto flat = ops::reshape(ids, {-1});
    auto out = ops::empty_matrix(ops::view(flat).size(0), ops::view(weight).size(1));
    submit<infini::ops::Embedding>(ops::view(flat), ops::view(weight),
                                   std::optional<int64_t>{}, std::optional<double>{},
                                   2.0, false, false, ops::view(out));
    return out;
}

T swiglu(const T &x) {
    auto input = ops::view(x);
    auto out = ops::empty_matrix(input.size(0), input.size(1) / 2);
    submit<infini::ops::SiluAndMul>(input, ops::view(out));
    return out;
}

T last_hidden(const T &x, int batch, int length) {
    auto input = ops::view(x);
    auto width = input.size(1);
    auto out = ops::empty_matrix(batch, width);
    auto *start = static_cast<uint16_t *>(input.data()) + (length - 1) * width;
    infini::ops::Tensor last(start, {static_cast<size_t>(batch), width}, input.dtype(), input.device(),
                             {static_cast<ptrdiff_t>(length * width), 1});
    submit<infini::ops::Copy>(last, false, ops::view(out));
    return out;
}

T rms(const T &x, const T &weight, float epsilon) {
    auto input = ops::view(x);
    auto y = ops::empty_matrix(input.size(0), input.size(1));
    submit<infini::ops::RmsNorm>(input, ops::view(weight), epsilon, ops::view(y));
    return y;
}

T residual_rms(T x, T &res, const T &weight) {
    if (!res) {
        res = x;
        return rms(x, weight, 1.e-5f);
    }
    submit<infini::ops::FusedAddRmsNorm>(ops::view(x), ops::view(res),
                                         std::optional<infini::ops::Tensor>{ops::view(weight)}, 1.e-5f);
    return x;
}

struct Layer {
    T ln1, ln2, qa, kva, joint, qb, wkv, wk, wv, wo, gate, down;
    Layer(Weights &f, int i, const ops::Weights &owner) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        auto att = p + "self_attn.";
        ln1 = ops::upload_weight(owner, f.get(p + "input_layernorm", {2560}));
        ln2 = ops::upload_weight(owner, f.get(p + "post_attention_layernorm", {2560}));
        qa = ops::upload(f.get(att + "q_a_layernorm", {768}));
        kva = ops::upload(f.get(att + "kv_a_layernorm", {256}));
        joint = ops::upload_weight(owner, f.get(att + "joint", {1056, 2560}));
        qb = ops::upload_weight(owner, f.get(att + "q_b_proj", {3840, 768}));
        T kv = f.get(att + "kv_b_proj", {5120, 256});
        wkv = ops::upload_weight(owner, kv);
        if (i < 60) {
            wk = ops::head_projection(kv, 40, false);
            wv = ops::head_projection(kv, 40, true);
        }
        wo = ops::upload_weight(owner, f.get(att + "o_proj", {2560, 2560}));
        gate = ops::upload_weight(owner, ops::concat_rows(f.get(p + "mlp.gate_proj", {6400, 2560}), f.get(p + "mlp.up_proj", {6400, 2560})));
        down = ops::upload_weight(owner, f.get(p + "mlp.down_proj", {2560, 6400}));
    }

    T forward(T x, T &res, Cache &kv, const Step &p, bool latent_only) const {
        auto projected = linear(residual_rms(x, res, ln1), joint);
        auto q_low = rms(ops::columns(projected, 0, 768), qa, 1.e-6f);
        auto latent = rms(ops::columns(projected, 768, 256), kva, 1.e-6f);
        auto pe = ops::columns(projected, 1024, 32);
        auto q = ops::reshape(linear(q_low, qb), {-1, 40, 96});
        auto pair = latent_only ? T{} : linear(latent, wkv);
        auto value = ops::mla_attention(q, latent, pe, pair, wk, wv, kv, p);
        x = linear(value, wo);
        return linear(swiglu(linear(residual_rms(x, res, ln2), gate)), down);
    }
};
struct Pass {
    T upload, ids, ix, qlens, logits;
    std::shared_ptr<execution::graph::Graph> graph;
};
struct State {
    std::vector<Cache> caches;
    std::array<bool, depth> compressed{};
    T slots, blocks;
    Pass prefill, decode;
};
class NativeGraph final : public BatchGraph {
    static constexpr int capacity = 256;
    T emb, head, final_norm, table, causal, flash, split;
    std::vector<Layer> layers;
    ops::Weights packed_ = ops::make_weights();

    void compute(Pass &g, State &state, int b, int t) {
        const bool prefill = t == 128;
        Step s = ops::position_inputs(b, t, g.ix, table, causal, state.slots, state.blocks, g.qlens, flash, split);
        T res, x = embedding(g.ids, emb);
        for (int i = 0; i < depth; ++i) {
            x = layers[i].forward(x, res, state.caches[i], s, !prefill && state.compressed[i]);
        }
        x = residual_rms(x, res, final_norm);
        if (prefill) {
            x = last_hidden(x, b, t);
        }
        g.logits = linear(x, head);
    }

    static void initialize_inputs(Pass &g, int b, int t) {
        if (t == 1) {
            g.upload = ops::input_ids(2, b);
            g.ids = ops::input_row(g.upload, 0, true);
            g.ix = ops::input_row(g.upload, 1, false);
            ops::copy_input(g.ix, std::vector<int32_t>(b, 128).data());
        } else {
            g.upload = g.ids = ops::input_ids(b, t);
            g.ix = ops::lengths(b, 128, true);
        }
        g.qlens = ops::lengths(b, t, false);
    }

    static ops::Plan mode_for(int batch, int length) {
        if (length != 1) {
            return ops::Plan::Standard;
        }
        return batch == 16 ? ops::Plan::LargeBatch : ops::Plan::SmallBatch;
    }

    void capture(runtime::Runtime &rt, Pass &g, State &state, int b, int t) {
        initialize_inputs(g, b, t);
        auto plan = mode_for(b, t);
        auto forward = [&] { compute(g, state, b, t); };
        auto storage = ops::warmup(plan, packed_, forward);
        engine::GraphRecordingGuard recording{rt};
        using Call = execution::graph::RecordedCall;
        // Instantiate immediately while the model inputs are in scope.
        // The resulting graph retains the allocator lease, never stack references.
        rt.addGraphOperator(std::make_shared<Call>(
            [storage, emit = std::function<void()>(forward)]() mutable {
                if (!emit) {
                    throw std::runtime_error("FM9GV requires device graph execution");
                }
                auto once = std::exchange(emit, {});
                ops::record(storage, once);
            },
            true, false, ops::current_stream()));
        if (t == 1) {
            rt.addGraphOperator(std::make_shared<Call>([storage] {
                ops::InferenceScope mode;
                ops::check_slots(storage);
            },
                                                       false, true));
        }
        g.graph = recording.finish();
        ops::finish_capture(storage);
        if (g.graph->execution_report().device_graph_segments != 1) {
            throw std::runtime_error("Missing FM9GV device graph segment");
        }
    }

    static int initialize_cache(State &state, int b) {
        // Small batches favor paged attention. At BS16 use compressed caches
        // where the lower KV traffic outweighs the two extra projections.
        const int compressed = b == 16 ? 56 : 0;
        const int first_compressed = b == 16 ? 4 : 0;
        state.slots = ops::indices(b, 384);
        state.blocks = ops::indices(b, 3);
        for (int i = 0; i < depth; ++i) {
            if (i >= first_compressed && i < first_compressed + compressed) {
                state.compressed[i] = true;
                state.caches.push_back(ops::compressed_cache(b, capacity, 288));
            } else {
                state.caches.push_back(ops::paged_cache(b));
            }
        }
        return compressed;
    }

    void capture_pair(runtime::Runtime &rt, State &state, int b) {
        const int compressed = initialize_cache(state, b);
        capture(rt, state.decode, state, b, 1);
        capture(rt, state.prefill, state, b, 128);
        std::cerr << "[InfiniLM] InfiniRT FM9GV graphs captured BS=" << b << " compressed=" << compressed << " single=1\n";
    }

public:
    NativeGraph(const std::string &path, const std::vector<float> &factors) {
        ops::InferenceScope mode;
        ops::begin_rank();
        if (factors.size() != 16) {
            throw std::invalid_argument("Invalid FM9GV configuration");
        }
        Weights weights(path);
        emb = ops::upload(weights.get("model.embed_tokens", {vocab, 2560}));
        for (int i = 0; i < depth; ++i) {
            layers.emplace_back(weights, i, packed_);
        }
        final_norm = ops::upload_weight(packed_, weights.get("model.norm", {2560}));
        head = ops::upload_weight(packed_, weights.get("lm_head", {vocab, 2560}));
        // Static RoPE and mask constants are prepared on CPU, once per model.
        table = ops::rotary_table(capacity, 10000., factors);
        causal = ops::causal_mask(capacity, -65504.);
        flash = ops::make_flash_mask(ops::causal_mask(2048, -std::numeric_limits<double>::infinity()));
        split = ops::causal_mask(2048, -10000.);
        ops::sync_rank();
    }

private:
    static InfinilmModel::Output output(runtime::Runtime &rt, const Pass &pass, size_t batch) {
        return {runtime::Tensor::from_blob(ops::half_data(pass.logits, batch, vocab),
                                           {batch, 1, vocab}, runtime::DataType::kFloat16,
                                           rt.device(), pass.logits),
                {}};
    }

    struct Binding {
        size_t batch_, block_count_;
        std::array<int32_t, 32> pages_{};
        std::array<int32_t, 16 * 128> tokens_{};
        int32_t next_ = 0;

        bool update(State &state, const InfinilmModel::Input &input) {
            if (input.sample_all_positions || input.target_hidden_states || input.pixel_values) {
                throw std::invalid_argument("Unsupported FM9GVText input");
            }
            const auto count = input.input_ids.value()->numel();
            const bool prefill = count == batch_ * 128;
            const size_t width = input.block_tables.value()->size(1);
            const size_t t = prefill ? 128 : 1;
            if (count != batch_ * t || width < (prefill ? 1u : 2u)
                || (!prefill && (next_ < 128 || next_ >= 255))) {
                throw std::invalid_argument("Invalid FM9GVText phase or length");
            }
            const auto *ids = reinterpret_cast<const int64_t *>(input.input_ids.value()->data());
            const auto *offsets = reinterpret_cast<const int32_t *>(input.input_offsets.value()->data());
            const auto *past = reinterpret_cast<const int32_t *>(input.past_sequence_lengths.value()->data());
            const auto *total = reinterpret_cast<const int32_t *>(input.total_sequence_lengths.value()->data());
            const auto *blocks = reinterpret_cast<const int32_t *>(input.block_tables.value()->data());
            std::array<int32_t, 32> pages{};
            auto end = pages.begin();
            for (size_t i = 0; i < batch_; ++i) {
                if (offsets[i] != static_cast<int32_t>(i * t) || offsets[i + 1] != static_cast<int32_t>((i + 1) * t)
                    || past[i] != (prefill ? 0 : next_) || total[i] != past[i] + static_cast<int32_t>(t)) {
                    throw std::invalid_argument("Inconsistent FM9GVText sequence metadata");
                }
                // Map scheduler page leases to fixed physical rows. Packed NZ and
                // compressed caches cannot be permuted between successive steps.
                for (size_t j = 0; j < (prefill ? 1u : 2u); ++j) {
                    const auto page = blocks[i * width + j];
                    if (page < 0 || static_cast<size_t>(page) >= block_count_ || std::find(pages.begin(), end, page) != end
                        || (!prefill && (j == 0 || next_ > 128) && pages_[i * (next_ == 128 ? 1 : 2) + j] != page)) {
                        throw std::invalid_argument("Invalid or reordered FM9GVText page lease");
                    }
                    *end++ = page;
                }
            }
            for (size_t i = 0; i < count; ++i) {
                if (ids[i] < 0 || ids[i] >= vocab) {
                    throw std::invalid_argument("FM9GVText token out of range");
                }
                tokens_[i] = static_cast<int32_t>(ids[i]);
            }
            ops::InferenceScope mode;
            auto &pass = prefill ? state.prefill : state.decode;
            if (!prefill) {
                std::copy_n(past, batch_, tokens_.data() + count);
            }
            ops::copy_input(pass.upload, tokens_.data());
            pages_ = std::move(pages);
            next_ = total[0];
            return prefill;
        }
    };

    class Plan final : public engine::PagedPlan {
        using Compiled = engine::GraphCompiler::Compiled;
        std::shared_ptr<State> state_;
        Binding binding_;
        Compiled prefill_, decode_;

    public:
        Plan(runtime::Runtime &rt, std::shared_ptr<State> state, size_t batch, size_t blocks)
            : state_(std::move(state)), binding_{batch, blocks},
              prefill_{state_->prefill.graph, std::make_shared<InfinilmModel::Output>(output(rt, state_->prefill, batch))},
              decode_{state_->decode.graph, std::make_shared<InfinilmModel::Output>(output(rt, state_->decode, batch))} {}

        Compiled bind(const InfinilmModel::Input &input) override {
            return binding_.update(*state_, input) ? prefill_ : decode_;
        }
    };

    struct Eager {
        Binding binding;
        State state;

        Eager(size_t batch, size_t blocks) : binding{batch, blocks} {
            initialize_cache(state, batch);
            initialize_inputs(state.decode, batch, 1);
            initialize_inputs(state.prefill, batch, 128);
        }
    };
    std::unique_ptr<Eager> eager_;

public:
    void reset_cache() override { eager_.reset(); }

    InfinilmModel::Output forward(runtime::Runtime &rt, const InfinilmModel::Input &input, size_t blocks) override {
        // The regular RankWorker eager path supplies device tensors. Only this
        // path needs a host snapshot for the checked page leases and token IDs.
        using runtime::DataType;
        using runtime::Device;
        auto host = input;
        auto snapshot = [&](auto &field, DataType dtype) {
            if (!field || !*field || (*field)->dtype() != dtype || !(*field)->is_contiguous()) {
                throw std::invalid_argument("Invalid FM9GVText input tensor");
            }
            if ((*field)->device().type() != Device::Type::kCpu) {
                field = (*field)->to(rt, Device{Device::Type::kCpu});
            }
        };
        snapshot(host.block_tables, DataType::kInt32);
        snapshot(host.input_ids, DataType::kInt64);
        snapshot(host.input_offsets, DataType::kInt32);
        snapshot(host.past_sequence_lengths, DataType::kInt32);
        snapshot(host.total_sequence_lengths, DataType::kInt32);
        const size_t batch = engine::PagedPlan::validate_input(host, blocks);
        if (batch != 1 && batch != 4 && batch != 16) {
            throw std::invalid_argument("Invalid FM9GVText batch");
        }

        ops::InferenceScope scope;
        if (!eager_ || eager_->binding.batch_ != batch) {
            if ((*host.input_ids)->numel() != batch * 128) {
                throw std::invalid_argument("Missing matching FM9GVText prefill");
            }
            eager_ = std::make_unique<Eager>(batch, blocks);
        }
        auto &state = eager_->state;
        const bool prefill = eager_->binding.update(state, host);
        auto &pass = prefill ? state.prefill : state.decode;
        const int length = prefill ? 128 : 1;
        try {
            ops::execute(mode_for(batch, length), packed_, [&] { compute(pass, state, batch, length); });
            return output(rt, pass, batch);
        } catch (...) {
            reset_cache();
            throw;
        }
    }

    std::unique_ptr<engine::PagedPlan> prepare(runtime::Runtime &rt, int batch, size_t blocks) override {
        ops::InferenceScope mode;
        auto state = std::make_shared<State>();
        prepare_state(*state, [&](State &next) { capture_pair(rt, next, batch); });
        return std::make_unique<Plan>(rt, std::move(state), batch, blocks);
    }
};
} // namespace
std::shared_ptr<BatchGraph> make_batch_graph(const std::string &weights, const std::vector<float> &factors) {
    return std::make_shared<NativeGraph>(weights, factors);
}
} // namespace infinilm::models::fm9gv

#else
namespace infinilm::models::fm9gv {
// Without the optional graph backend, prepare_paged_plan rejects the empty plan.
std::shared_ptr<BatchGraph> make_batch_graph(const std::string &, const std::vector<float> &) {
    return nullptr;
}
} // namespace infinilm::models::fm9gv
#endif
