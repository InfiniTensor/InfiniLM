#include "deepseek_v4_decoder.hpp"
#include "global_state/forward_context.hpp"
#include "model_factory.hpp"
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
#include <map>
#include <numeric>
#include <spdlog/spdlog.h>
#include <tuple>

namespace infinilm::models::deepseek_v4 {
namespace {
namespace rt = infini::rt::runtime;
using infini::ops::Add;
using infini::ops::DsparkAccept;
using infini::ops::DsparkAdvance;
using infini::ops::DsparkAttention;
using infini::ops::DsparkCommit;
using infini::ops::DsparkConcat;
using infini::ops::DsparkEmbed;
using infini::ops::DsparkFeedForward;
using infini::ops::DsparkHead;
using infini::ops::DsparkIncrement;
using infini::ops::DsparkMarkov;
using infini::ops::DsparkPost;
using infini::ops::DsparkPre;
using infini::ops::DsparkRopeTable;
using infini::ops::DsparkTail;
using infini::ops::DsparkTpGreedy;
using infini::ops::DsparkTpHandle;
using infini::ops::DsparkUpdate;
using infini::ops::DsparkWorkspace;
using ModelTensor = runtime::Tensor;
using TensorList = std::vector<ModelTensor>;

using DataType = runtime::DataType;
constexpr auto kBFloat16 = DataType::kBFloat16, kFloat32 = DataType::kFloat32, kInt64 = DataType::kInt64;

static void check(bool ok, const char *why) {
    if (!ok) {
        throw std::runtime_error(why);
    }
}
static auto op_arg(ModelTensor t) { return t->view(); }
static auto op_arg(const TensorList &tensors) {
    std::vector<infini::ops::Tensor> views;
    views.reserve(tensors.size());
    for (const auto &t : tensors) {
        views.push_back(op_arg(t));
    }

    return views;
}
static double op_arg(double x) { return x; }
template <class A>
static int64_t op_arg(A n) { return int64_t(n); }
struct Replay {
    ModelTensor token, start, output, features;
    TensorList retained;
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

class DSparkSession {
    using Output = InfinilmModel::Output;
    std::shared_ptr<config::ModelConfig> model_config_;

    runtime::Runtime &runtime_;
    infinicclComm_t comm_;
    size_t tp_rank_, draft_steps_, noise_token_id_, vocab_size_;
    std::vector<int> compression_ratios_;
    DsparkTpHandle handle_;
    DSparkWeights global_weights_;
    std::vector<DSparkWeights> layer_weights_, draft_weights_;
    std::vector<TensorList> target_attention_, draft_attention_;
    std::vector<TensorList> layer_caches_, draft_caches_;
    ModelTensor rope_tables_[2], positions_, one_, token_, start_;
    bool compact_ = false;
    size_t remaining_ = 0;
    std::map<std::pair<size_t, bool>, Replay> graphs_;
    Replay *recording_ = nullptr;
    Replay *active_ = nullptr;
    // Reuse executable shapes only. Prompt IDs, KV and outputs are replaced
    // on every prefill. Keep a bounded number of capture workspaces.
    struct PromptGraph {
        Replay replay;
        size_t used = 0;
    };
    std::map<std::tuple<size_t, size_t, bool>, PromptGraph> prompt_graphs_;
    size_t clock_ = 0, resident_tokens_ = 0;

    template <class Op, class... A>
    void run(const A &...a) {
        Op::Call(handle_, Op::DefaultConfig(runtime_.device().type()), op_arg(a)...);
    }

    ModelTensor alloc(runtime::Shape shape, DataType dtype = kBFloat16) {
        auto t = ModelTensor::empty(runtime_, shape, dtype);
        if (recording_) {
            recording_->retained.push_back(t);
        }
        return t;
    }

    ModelTensor upload(const std::vector<int64_t> &ids, runtime::Shape shape) {
        auto dst = alloc(shape, kInt64);
        check(ids.size() == dst->numel(), "invalid host data");
        runtime_.memcpyH2D(dst->data(), ids.data(), dst->nbytes(), false);
        return dst;
    }

    ModelTensor zeros(runtime::Shape shape, DataType dtype = kBFloat16) {
        auto t = alloc(shape, dtype);
        runtime_.setDeviceMemoryAsync(t->data(), 0, t->nbytes(), runtime_.stream());
        return t;
    }

    ModelTensor join(TensorList tensors, size_t axis) {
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

    void reduce(ModelTensor t) {
        check(t->dtype() == kBFloat16 && t->is_contiguous(), "invalid TP partial");
        check(infinicclAllReduce(t->data(), t->data(), t->numel(), infinicclBFloat16, infinicclSum, comm_, runtime_.stream()) == infinicclSuccess, "TP reduction");
    }

    ModelTensor greedy(ModelTensor logits, size_t b) {
        auto n = logits->size(0);
        auto out = alloc({b, n / b}, kInt64);
        run<DsparkTpGreedy>(logits, tp_rank_, out);
        return out;
    }

    TensorList cache(int ratio) {
        size_t slack = draft_steps_ ? 8 : 0;
        TensorList state{zeros({16, 128 + slack + (ratio > 0 ? (8192 + slack) / ratio : 0), 512})};
        if (ratio > 0) {
            state.push_back(zeros({16, (ratio == 4 ? 8 : ratio) + slack, ratio == 4 ? 2048u : 1024u}, kFloat32));
        }
        if (ratio == 4) {
            state.push_back(zeros({16, 2048 + slack / 4, 128}));
            state.push_back(zeros({16, 8 + slack, 512}, kFloat32));
        }
        return state;
    }

    void validate_weights() const {
        auto expect = [](const DSparkWeights &w, const std::string &key, DataType dtype, runtime::Shape shape) {
            const auto &t = w.at(key);
            if (t->dtype() != dtype || t->shape() != shape) {
                throw std::invalid_argument("invalid DSpark tensor: " + key);
            }
        };
        auto head = [&](const DSparkWeights &w) {
            expect(w, "hc_head_fn", kFloat32, {4, 16384});
            expect(w, "hc_head_scale", kFloat32, {1});
            expect(w, "hc_head_base", kFloat32, {4});
            expect(w, "norm.weight", kBFloat16, {4096});
        };
        expect(global_weights_, "embed.weight", kBFloat16, {vocab_size_, 4096});
        expect(global_weights_, "head.weight", kBFloat16, {vocab_size_ / 8, 4096});
        head(global_weights_);
        bool packed = model_config_->get<std::string>("expert_dtype") == "int4";
        if (draft_steps_) {
            auto &first = draft_weights_.front();
            auto &last = draft_weights_.back();
            expect(first, "main_proj", kBFloat16, {4096, 12288});
            expect(first, "main_norm", kBFloat16, {4096});
            expect(last, "markov1", kBFloat16, {vocab_size_, 256});
            expect(last, "markov2", kBFloat16, {vocab_size_ / 8, 256});
            if (packed) {
                expect(first, "draft_embed", kBFloat16, {vocab_size_, 4096});
                expect(last, "draft_head", kBFloat16, {vocab_size_ / 8, 4096});
            }
            head(last);
        }
        for (size_t i = 0; i < layer_weights_.size() + draft_weights_.size(); ++i) {
            bool proposal = i >= layer_weights_.size();
            auto &w = proposal ? draft_weights_.at(i - layer_weights_.size()) : layer_weights_.at(i);
            for (std::string h : {"attn", "ffn"}) {
                expect(w, h + "0", kFloat32, {24, 16384});
                expect(w, h + "1", kFloat32, {3});
                expect(w, h + "2", kFloat32, {24});
                expect(w, h + "3", kBFloat16, {4096});
            }
            auto matrix = [&](std::string key, size_t rows, size_t cols) {
                expect(w, key + "0", DataType::kInt8, {rows, cols});
                expect(w, key + "1", kFloat32, {rows, 1});
            };
            matrix("qkv", 1536, 4096);
            matrix("qb", 4096, 1024);
            matrix("ob", 4096, 1024);
            matrix("shared", 4096, 4096);
            matrix("shared_down", 4096, 2048);
            expect(w, "qn", kBFloat16, {1024});
            expect(w, "kn", kBFloat16, {512});
            expect(w, "sink", kFloat32, {8});
            expect(w, "oa", kBFloat16, {1024, 4096});
            expect(w, "gate", kBFloat16, {256, 4096});
            if (i < 3) {
                expect(w, "route", kInt64, {vocab_size_, 6});
            } else {
                expect(w, "route", kFloat32, {256});
            }
            auto expert = [&](std::string key, size_t rows, size_t cols) {
                expect(w, key + "0", packed ? DataType::kInt32 : DataType::kInt8, {256, rows, packed ? cols / 8 : cols});
                expect(w, key + "1", kFloat32, packed ? runtime::Shape{256, 1, rows} : runtime::Shape{256, rows, 1});
            };
            expert("up", 512, 4096);
            expert("down", 4096, 256);
            if (proposal || i < 2) {
                continue;
            }
            size_t ratio = compression_ratios_.at(i);
            auto compress = [&](std::string key, size_t dim) {
                size_t depth = ratio == 4 ? 2 * dim : dim;
                expect(w, key + "0", kBFloat16, {2 * depth, 4096});
                expect(w, key + "1", kFloat32, {ratio, depth});
                expect(w, key + "2", kBFloat16, {dim});
            };
            compress("compress", 512);
            if (ratio == 4) {
                compress("index", 128);
                matrix("iq", 8192, 1024);
                expect(w, "iw", kBFloat16, {64, 4096});
            }
        }
    }

    static TensorList collect_attention_weights(const DSparkWeights &weights, int ratio) {
        TensorList attention_weights;
        for (auto key : {"qkv0", "qkv1", "qn", "kn", "qb0", "qb1", "sink", "oa", "ob0", "ob1"}) {
            attention_weights.push_back(weights.at(key));
        }
        if (ratio > 0) {
            for (auto key : {"compress0", "compress1", "compress2"}) {
                attention_weights.push_back(weights.at(key));
            }
        }
        if (ratio == 4) {
            for (auto key : {"index0", "index1", "index2", "iq0", "iq1", "iw"}) {
                attention_weights.push_back(weights.at(key));
            }
        }
        return attention_weights;
    }

    void load(const DSparkWeights &shard) {
        check(global_weights_.empty(), "DSpark weights already loaded");
        layer_weights_.resize(43);
        draft_weights_.resize(draft_steps_ ? 3 : 0);
        for (auto &[name, t] : shard) {
            check(t && t->device() == runtime_.device() && t->is_contiguous(), "invalid DSpark shard");
            auto sep = name.find('/');
            if (sep == std::string::npos) {
                global_weights_.emplace(name, t);
            } else {
                auto &group = name.front() == 'd' ? draft_weights_ : layer_weights_;
                group.at(std::stoul(name.substr(1, sep - 1))).emplace(name.substr(sep + 1), t);
            }
        }
        validate_weights();
        std::vector<int64_t> ids(8200);
        std::iota(ids.begin(), ids.end(), 0);
        positions_ = upload(ids, {8200});
        one_ = upload({1}, {1});
        for (size_t i = 0; i < 2; ++i) {
            rope_tables_[i] = alloc({8200, 32, 2}, kFloat32);
            run<DsparkRopeTable>(global_weights_.at("embed.weight"), i, rope_tables_[i]);
        }
        for (size_t i = 0; i < 43; ++i) {
            target_attention_.push_back(collect_attention_weights(layer_weights_[i], compression_ratios_[i]));
            layer_caches_.push_back(cache(compression_ratios_.at(i)));
        }
        for (size_t i = 0; i < draft_weights_.size(); ++i) {
            draft_attention_.push_back(collect_attention_weights(draft_weights_[i], -1));
            draft_caches_.push_back(cache(-1));
        }
        runtime_.syncStream();
        if (!tp_rank_) {
            spdlog::debug("DSpark TP8 draft steps={} expert={}", draft_steps_, model_config_->get<std::string>("expert_dtype"));
        }
    }

    std::pair<ModelTensor, ModelTensor> forward_hidden(ModelTensor ids, ModelTensor positions, bool is_prefill = false, size_t batch_offset = 0, bool is_draft = false) {
        size_t batch_size = ids->size(0), seq_len = ids->size(1), num_tokens = batch_size * seq_len;
        auto &blocks = is_draft ? draft_weights_ : layer_weights_;
        auto &state = is_draft ? draft_caches_ : layer_caches_;
        auto hidden = alloc({num_tokens, 4, 4096});
        run<DsparkEmbed>(ids, is_draft && blocks.front().count("draft_embed") ? blocks.front().at("draft_embed") : global_weights_.at("embed.weight"), hidden);
        TensorList tails;
        auto normalized_input = alloc({num_tokens, 4096}), alpha = alloc({num_tokens, 4}, kFloat32), beta = alloc({num_tokens, 16}, kFloat32);
        auto partial_output = alloc({num_tokens, 4096}), shared = alloc({num_tokens, 4096}), residual = alloc({num_tokens, 4, 4096});
        hidden = forward_decoder_layers(hidden, blocks.size(), [&](size_t i, const ModelTensor &input) {
            const auto &weights = blocks[i];
            int ratio = is_draft ? -1 : compression_ratios_[i];
            const auto &attention_weights = is_draft ? draft_attention_[i] : target_attention_[i];
            // Projection buffers are reused across the two sublayers. Only
            // the second post can overwrite the layer input.
            auto prepare = [&](Sublayer branch, const ModelTensor &source) {
                if (branch == Sublayer::Attention) {
                    run<DsparkPre>(source, weights.at("attn0"), weights.at("attn1"), weights.at("attn2"), weights.at("attn3"), normalized_input, alpha, beta);
                } else {
                    run<DsparkPre>(source, weights.at("ffn0"), weights.at("ffn1"), weights.at("ffn2"), weights.at("ffn3"), normalized_input, alpha, beta);
                }
                return normalized_input;
            };
            auto attention = [&](const ModelTensor &normalized) {
                run<DsparkAttention>(normalized, rope_tables_[!is_draft && i >= 2], positions, attention_weights, ratio,
                                     draft_steps_ ? 136 : 128, is_prefill, batch_offset, batch_size, seq_len, compact_, partial_output, state[i]);
                reduce(partial_output);
                return partial_output;
            };
            auto feed_forward = [&](const ModelTensor &normalized) {
                run<DsparkFeedForward>(normalized, ids, weights.at("gate"), weights.at("route"),
                                       weights.at("up0"), weights.at("up1"), weights.at("down0"), weights.at("down1"),
                                       weights.at("shared0"), weights.at("shared1"), weights.at("shared_down0"), weights.at("shared_down1"),
                                       !is_draft && i < 3, partial_output, shared);
                reduce(partial_output);
                run<Add>(partial_output, shared, 1.0, partial_output);
                return partial_output;
            };
            auto post = [&](Sublayer branch, const ModelTensor &source, const ModelTensor &, const ModelTensor &output) {
                auto destination = branch == Sublayer::Attention ? residual : input;
                run<DsparkPost>(source, alpha, beta, output, destination);
                return destination;
            };
            auto hidden_states = forward_decoder_layer(input, prepare, attention, feed_forward, post);
            if (draft_steps_ && !is_draft && i >= 40) {
                tails.push_back(alloc({batch_size, std::min<size_t>(seq_len, 128), 4096}));
                run<DsparkTail>(hidden_states, batch_size, seq_len, tails.back());
            }
            return hidden_states;
        });
        auto &head_weights = is_draft ? blocks.back() : global_weights_;
        auto logits = alloc({is_prefill ? batch_size : num_tokens, vocab_size_ / 8});
        run<DsparkHead>(hidden, head_weights.at("hc_head_fn"), head_weights.at("hc_head_scale"), head_weights.at("hc_head_base"), head_weights.at("norm.weight"), head_weights.count("draft_head") ? head_weights.at("draft_head") : global_weights_.at("head.weight"), batch_size, seq_len, is_prefill, logits);
        if (is_draft) {
            return {logits, {}};
        }
        return {greedy(logits, batch_size), draft_steps_ ? join(tails, 2) : ModelTensor{}};
    }

    void update(ModelTensor features, ModelTensor pos, TensorList accepted) {
        TensorList w{draft_weights_[0].at("main_proj"), draft_weights_[0].at("main_norm")}, kv;
        for (size_t i = 0; i < 3; i++) {
            for (auto key : {"qkv0", "qkv1", "kn"}) {
                w.push_back(draft_weights_[i].at(key));
            }
            kv.push_back(draft_caches_[i][0]);
        }
        run<DsparkUpdate>(features, pos, rope_tables_[0], w, accepted, kv);
    }

    template <class Body>
    void capture(Replay &g, Body body) {
        runtime_.syncStream();
        g.workspace = infini::ops::reserve_dspark_workspace(runtime_.device().index(), runtime_.stream());
        check(rt::StreamBeginCapture(runtime_.stream(), rt::StreamCaptureMode::kStreamCaptureModeRelaxed) == rt::kSuccess, "graph capture");
        recording_ = &g;
        try {
            body();
        } catch (...) {
            recording_ = nullptr;
            rt::StreamEndCapture(runtime_.stream(), &g.graph);
            g.workspace->finish();
            throw;
        }
        recording_ = nullptr;
        auto status = rt::StreamEndCapture(runtime_.stream(), &g.graph);
        g.workspace->finish();
        check(status == rt::kSuccess && g.graph, "graph end");
        check(rt::GraphInstantiate(&g.exec, g.graph) == rt::kSuccess, "graph instantiate");
    }
    // All full microbatches replay into the
    // leading rows. Reverse order lets us copy their cache to disjoint slots
    // without ever overwriting a completed request.
    std::pair<ModelTensor, ModelTensor> prompt(ModelTensor ids, ModelTensor pos, size_t off, bool graph) {
        const auto m = ids->size(0), s = ids->size(1);
        if (!graph || s % 128 || ids->numel() < 1024) {
            return forward_hidden(ids, pos, true, off);
        }
        // A singleton prefill has no within-batch replay to amortize
        // capture. Keep the graph cache available for batched requests.
        if (m == 1 && !off) {
            return forward_hidden(ids, pos, true, off);
        }
        auto key = std::make_tuple(m, s, compact_);
        if (!prompt_graphs_.count(key)) {
            while (prompt_graphs_.size() >= 4 || resident_tokens_ + m * s > 3 * 8192) {
                auto victim = std::min_element(prompt_graphs_.begin(), prompt_graphs_.end(),
                                               [](auto &a, auto &b) { return a.second.used < b.second.used; });
                runtime_.syncStream();
                resident_tokens_ -= victim->second.replay.token->numel();
                prompt_graphs_.erase(victim);
                runtime_.trimMemory();
            }
        }
        auto [it, fresh] = prompt_graphs_.try_emplace(key);
        it->second.used = ++clock_;
        auto &g = it->second.replay;
        if (fresh) {
            resident_tokens_ += m * s;
            g.token = alloc({m, s}, kInt64);
            copy(g.token, ids);
            auto first = forward_hidden(g.token, pos, true, 0);
            capture(g, [&] {
                auto pair = forward_hidden(g.token, pos, true, 0);
                g.output = pair.first;
                g.features = pair.second;
            });
            if (!tp_rank_) {
                spdlog::debug("Captured prefill graph batch={} length={}", m, s);
            }
            if (!off) {
                return first;
            }
        }
        copy(g.token, ids);
        check(rt::GraphLaunch(g.exec, runtime_.stream()) == rt::kSuccess, "prefill graph replay");
        if (off) {
            for (auto &layer : layer_caches_) {
                for (auto &cache : layer) {
                    auto src = cache->narrow({{0, 0, m}});
                    copy(cache->narrow({{0, off, m}}), src);
                }
            }
        }
        auto snapshot = [&](ModelTensor t) {
            ModelTensor out = alloc(t->shape(), t->dtype());
            copy(out, t);
            return out;
        };
        return {snapshot(g.output), draft_steps_ ? snapshot(g.features) : ModelTensor{}};
    }

    ModelTensor prefill(const DSparkRequest &req) {
        size_t b = req.prompts.size(), s = req.prompts.at(0).size();
        check(b <= 16 && s && req.budget > 0 && s + req.budget <= 8192, "invalid batch");
        compact_ = s + req.budget <= 2048;
        remaining_ = req.budget - 1;
        active_ = nullptr;
        size_t step = 8192 / s, groups = (b + step - 1) / step;
        TensorList first(groups), tails(groups);
        for (size_t group = groups; group-- > 0;) {
            size_t off = group * step;
            size_t m = std::min(b - off, step);
            std::vector<int64_t> host;
            for (size_t j = off; j < off + m; j++) {
                check(req.prompts[j].size() == s, "unequal lengths");
                for (auto id : req.prompts[j]) {
                    check(id >= 0 && size_t(id) < vocab_size_, "invalid token");
                    host.push_back(id);
                }
            }
            auto result = prompt(upload(host, {m, s}), positions_->narrow({{0, 0, s}}), off, req.graph && (!off || m == step));
            first[group] = result.first;
            if (draft_steps_) {
                tails[group] = result.second;
            }
        }
        token_ = join(first, 0);
        start_ = upload(std::vector<int64_t>(b, s), {b});
        if (!draft_steps_) {
            return token_;
        }
        auto features = join(tails, 0);
        size_t n = features->size(1);
        update(features, positions_->narrow({{0, s - n, n}}), {});
        return join({upload(std::vector<int64_t>(b, 1), {b, 1}), token_}, 1);
    }

    ModelTensor decode_block(ModelTensor anchor, ModelTensor offset) {
        if (!draft_steps_) {
            return forward_hidden(anchor, offset).first;
        }
        auto b = anchor->size(0);
        auto query = alloc({b, draft_steps_}, kInt64), pos = alloc({b, draft_steps_ + 1}, kInt64), dp = alloc({b, draft_steps_}, kInt64);
        run<DsparkAdvance>(anchor, offset, positions_, noise_token_id_, query, pos, dp);
        auto logits = forward_hidden(query, dp->view({b * draft_steps_}), false, 0, true).first;
        TensorList seq{anchor};
        auto scores = alloc({b, vocab_size_ / 8}, kFloat32);
        for (size_t j = 0; j < draft_steps_; j++) {
            run<DsparkMarkov>(logits, seq.back(), draft_weights_.back().at("markov1"), draft_weights_.back().at("markov2"), j, scores);
            seq.push_back(greedy(scores, b));
        }
        auto candidate = join(seq, 1);
        auto [verified, features] = forward_hidden(candidate, pos->view({b * (draft_steps_ + 1)}));
        auto count = alloc({b}, kInt64);
        run<DsparkAccept>(candidate, verified, count);
        update(features, pos, {count});
        return join({count->view({b, 1}), verified}, 1);
    }

    void copy(ModelTensor to, ModelTensor from) {
        check(to->nbytes() == from->nbytes(), "graph copy mismatch");
        runtime_.memcpyD2D(to->data(), from->data(), to->nbytes());
    }

    void advance(ModelTensor anchor, ModelTensor position, ModelTensor out) {
        if (draft_steps_) {
            run<DsparkCommit>(out->narrow({{1, 1, draft_steps_ + 1}}), out->narrow({{1, 0, 1}})->view({anchor->size(0)}), anchor, position);
        } else {
            copy(anchor, out);
            run<DsparkIncrement>(one_, position);
        }
    }

    ModelTensor replay() {
        auto b = token_->size(0);
        auto [it, fresh] = graphs_.try_emplace({b, compact_});
        auto &g = it->second;
        if (fresh) {
            g.token = alloc({b, 1}, kInt64);
            g.start = alloc({b}, kInt64);
            copy(g.token, token_);
            copy(g.start, start_);
            for (int j = 0; j < 2; j++) {
                decode_block(g.token, g.start);
            }
            capture(g, [&] {
                g.output = decode_block(g.token, g.start);
                advance(g.token, g.start, g.output);
            });
            if (!tp_rank_) {
                spdlog::debug("Captured decode graph batch={} compact={} draft steps={}", b, compact_, draft_steps_);
            }
        }
        if (active_ != &g) {
            copy(g.token, token_);
            copy(g.start, start_);
            token_ = g.token;
            start_ = g.start;
            active_ = &g;
        }
        check(rt::GraphLaunch(g.exec, runtime_.stream()) == rt::kSuccess, "graph replay");
        if (fresh && !tp_rank_) {
            spdlog::info("DSpark decode graph replay batch={} compact={} draft steps={}", b, compact_, draft_steps_);
        }
        return g.output;
    }

    ModelTensor decode(bool graph) {
        check(bool(token_), "missing prefill");
        if (graph) {
            return replay();
        }
        auto out = decode_block(token_, start_);
        advance(token_, start_, out);
        return out;
    }
    // Slots are in increasing order. A destination never overlaps a later
    // source. Move the target KV, compression state and draft windows together.
    void retain_rows(const std::vector<size_t> &keep) {
        check(token_ && start_ && keep.size() < token_->size(0), "invalid DSpark selection");
        for (size_t i = 0; i < keep.size(); ++i) {
            check(keep[i] < token_->size(0) && (!i || keep[i - 1] < keep[i]), "invalid DSpark row");
        }
        auto move_rows = [&](ModelTensor t) {
            for (size_t i = 0; i < keep.size(); ++i) {
                if (i != keep[i]) {
                    copy(t->narrow({{0, i, 1}}), t->narrow({{0, keep[i], 1}}));
                }
            }
        };
        for (auto *group : {&layer_caches_, &draft_caches_}) {
            for (auto &layer : *group) {
                for (auto &state : layer) {
                    move_rows(state);
                }
            }
        }
        move_rows(token_);
        move_rows(start_);
        token_ = token_->narrow({{0, 0, keep.size()}});
        start_ = start_->narrow({{0, 0, keep.size()}});
        active_ = nullptr;
    }

public:
    Output execute(const DSparkRequest &req) {
        if (req.shards) {
            load(req.shards->at(tp_rank_));
        }
        check(!global_weights_.empty(), "weights missing");
        ModelTensor t;
        if (!req.prompts.empty()) {
            t = prefill(req);
        } else if (draft_steps_) {
            if (!req.keep.empty()) {
                retain_rows(req.keep);
            }
            t = decode(req.graph);
        } else {
            check(remaining_ > 0, "decode exceeded request budget");
            // Amortize host synchronization. Each replay consumes only the
            // previous target argmax, with no proposal or history lookup.
            const size_t steps = req.graph ? std::min<size_t>(req.streaming ? 12 : 16, remaining_) : 1;
            const size_t batch = token_->size(0);
            // Graph replays overwrite the same output. Pack snapshots in step
            // order on the device and transpose the small ID matrix on the CPU.
            if (tp_rank_ == 0) {
                t = alloc({steps, batch}, kInt64);
            }
            for (size_t i = 0; i < steps; ++i) {
                auto next = decode(req.graph);
                if (tp_rank_ == 0) {
                    copy(t->narrow({{0, i, 1}}), next);
                }
            }
            remaining_ -= steps;
        }
        Output result{};
        if (tp_rank_ == 0) {
            std::vector<int64_t> host(t->numel());
            runtime_.memcpyD2H(host.data(), t->data(), t->nbytes());
            size_t n = t->size(1);
            if (!draft_steps_ && req.prompts.empty()) {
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

    DSparkSession(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> cfg, const engine::distributed::RankInfo &rank)
        : runtime_(runtime), comm_(rank.comm), tp_rank_(rank.tp_rank), draft_steps_(cfg->get<size_t>("dspark_steps")), noise_token_id_(cfg->get<size_t>("dspark_noise_token_id")), vocab_size_(cfg->get<size_t>("vocab_size")), compression_ratios_(cfg->get<std::vector<int>>("compress_ratios")) {

        check(comm_ && rank.tp_size == 8 && rank.pp_size == 1 && draft_steps_ <= 4 && compression_ratios_.size() >= 43 && vocab_size_ % 8 == 0, "unsupported DSpark configuration");
        check(vocab_size_ == 129280 && noise_token_id_ < vocab_size_, "invalid DSpark vocabulary");
        for (size_t i = 0; i < 43; i++) {
            check(compression_ratios_[i] == (i < 2 ? 0 : i % 2 ? 128
                                                               : 4),
                  "invalid DSpark compression");
        }
        model_config_ = std::move(cfg);
        handle_.comm = comm_;
        handle_.set_stream(runtime_.stream());
    }
};

class DeepseekV4ForCausalLM final : public InfinilmModel {
public:
    DeepseekV4ForCausalLM(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                          const engine::distributed::RankInfo &rank, backends::AttentionBackend,
                          const layers::moe::EPConfig &) : runtime_(runtime) {
        validate_runtime_construction(config, runtime, rank);
        model_config_ = std::move(config);
        session_ = std::make_unique<DSparkSession>(runtime, model_config_, rank);
    }

    Output forward(const Input &input, global_state::ForwardContext &context) const override {
        check(context.runtime == &runtime_ && input.dspark.active, "invalid DSpark forward context");
        return session_->execute(input.dspark);
    }

private:
    runtime::Runtime &runtime_;
    std::unique_ptr<DSparkSession> session_;
};

std::shared_ptr<config::ModelConfig> dspark_config(std::shared_ptr<config::ModelConfig> cfg) {
    auto &json = cfg->get_config_json();
    json["num_experts"] = json.at("n_routed_experts");
    json["intermediate_size"] = json.at("moe_intermediate_size");
    cfg->set_rope_algo(layers::RoPE::Algo::GPT_J);
    return cfg;
}
} // namespace

std::shared_ptr<config::ModelConfig> configure_dspark(std::shared_ptr<config::ModelConfig> config) {
    return dspark_config(std::move(config));
}

std::shared_ptr<InfinilmModel> create_dspark(std::shared_ptr<config::ModelConfig> config, runtime::Runtime &runtime,
                                             engine::distributed::RankInfo rank, backends::AttentionBackend backend,
                                             layers::moe::EPConfig ep, bool /*use_mla*/) {
    return std::make_shared<DeepseekV4ForCausalLM>(runtime, std::move(config), rank, backend, ep);
}

} // namespace infinilm::models::deepseek_v4
