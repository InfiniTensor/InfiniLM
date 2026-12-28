#pragma once
#include "../../sampling/sampler.hpp"

#include "../../engine/completion_worker.hpp"
#include "../../scheduler/event_loop.hpp"
#include "text_model.hpp"

namespace infinilm::v2::deepseek_v41 {

struct RankWeights {
    TextWeights text;
    EngramState engram;
    runtime::Tensor local_rope, compressed_rope;
    std::vector<DecoderLayer> blocks;
};

struct ServingConfig {
    nlohmann::json text;
    int slots, pages, page, context;
    size_t pairs() const {
        // Each request uses at most as many pair pages as primary pages.
        // Rounding separately matters for short, concurrent requests.
        return std::min(size_t(pages), size_t(slots) * ((context / 2 + page - 1) / page));
    }
    WindowLayout layout() const {
        int window = text.at("sliding_window");
        return {window, window, slots, 1, 1};
    }
};

struct PackedBatch {
    const ScheduleBatch &batch;
    std::vector<int64_t> tokens, tails;
    std::vector<SamplingRow> sampling_rows;
    explicit PackedBatch(const ScheduleBatch &b) : batch(b) {
        tokens.reserve(b.input_token_count);
        for (size_t row = 0; row < b.requests.size(); ++row) {
            const auto &r = *b.requests[row];
            sampling_rows.push_back(r.sampling_row(b.ends.at(row)));
            size_t prompt = r.prompt_token_ids.size();
            for (auto j = r.num_computed_tokens; j < b.ends.at(row); ++j) {
                tokens.push_back(j < prompt ? r.prompt_token_ids[j] : r.generated_token_ids.at(j - prompt));
            }
            tails.push_back(int64_t(tokens.size()) - 1);
        }
        if (tokens.size() != b.input_token_count || b.provisional || b.empty()) {
            throw std::logic_error("invalid DeepSeek packed batch");
        }
    }
};

// The scheduler owns physical placement. Each TP rank keeps its own backing
// tensors across changes of batch shape; only the scratch bucket is replaced.
class ServingRank {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    const ServingConfig &cfg_;
    std::shared_ptr<runtime::Runtime> rt_;
    ::infinilm::engine::distributed::RankInfo rank_;
    RankWeights weights_;
    DecoderCache cache_;
    std::unique_ptr<TextModelBucket> model_;
    T tokens_, tails_;

public:
    ServingRank(const ServingConfig &cfg, int index, int world, RankWeights weights)
        : cfg_(cfg), rt_(runtime::Runtime::create({runtime::Device::Type::kHygon, index})),
          rank_(rt_->device()), weights_(std::move(weights)),
          cache_(*rt_, cfg.text, cfg.layout(), cfg.page, cfg.page,
                 {size_t(cfg.pages) * cfg.page, cfg.pairs() * cfg.page, cfg.text.at("head_dim"), cfg.text.at("index_head_dim")},
                 std::move(weights_.blocks), weights_.engram) {
        rt_->activate();
        rt_->enableOwnerDrainFailStop();
        rank_.tp_rank = index;
        rank_.tp_size = world;
    }

    void connect(infinicclUniqueId id) {
        if (infinicclCommInitRank(&rank_.comm, rank_.tp_size, id, rank_.tp_rank) != infinicclSuccess) {
            throw std::runtime_error("DeepSeek TP initialization failed");
        }
    }

    ~ServingRank() {
        if (rank_.comm) {
            infinicclCommDestroy(rank_.comm);
        }
    }

    SampleBatch run(const PackedBatch &packed) {
        auto &rt = *rt_;
        size_t rows = packed.tokens.size(), outputs = packed.tails.size();
        auto provider = rows > outputs ? SparsePrefill::enabled() : nullptr;
        if (!model_ || tokens_->numel() != rows || tails_->numel() != outputs) {
            model_.reset();
            auto layout = cfg_.layout();
            layout.rows = int(rows);
            layout.groups = int(outputs);
            // Bound the extra gathered KV bank to 128 MiB for 512x512 BF16.
            size_t tile = provider ? 256 : 32;
            model_ = std::make_unique<TextModelBucket>(rt, cfg_.text, rank_, cache_, layout, tile,
                                                       cfg_.context, weights_.local_rope, weights_.compressed_rope, weights_.text, outputs);
            tokens_ = T::empty(rt, {rows}, D::kInt64);
            tails_ = T::empty(rt, {outputs}, D::kInt64);
        }
        model_->step.stage(rt, packed.batch);
        model_->step.bucket.mhc = rows > outputs ? HcuMhc::enabled() : nullptr;
        if (provider) {
            model_->step.bucket.attention.sparse.bind_prefill(provider, *std::max_element(packed.batch.ends.begin(), packed.batch.ends.end()));
        }
        rt.memcpyH2D(tokens_->data(), packed.tokens.data(), tokens_->nbytes(), false);
        rt.memcpyH2D(tails_->data(), packed.tails.data(), tails_->nbytes(), false);
        model_->forward(rt, tokens_, tails_);
        SampleBatch result;
        if (sampling::required(packed.sampling_rows)) {
            // All ranks consume the next scheduler batch, so only rank zero
            // needs to sample the reduced logits. Fence peers before reuse.
            if (rank_.tp_rank == 0) {
                auto ids = T::empty(rt, {outputs}, D::kInt64);
                result.scores = sampling::sample(rt, model_->logits(), ids, packed.sampling_rows);
                result.ids.resize(outputs);
                rt.memcpyD2H(result.ids.data(), ids->data(), ids->nbytes());
            } else {
                rt.syncStream();
            }
        } else {
            const auto &ids = model_->greedy(rt);
            result.ids.resize(outputs);
            rt.memcpyD2H(result.ids.data(), ids->data(), ids->nbytes());
        }
        model_->step.submitted(packed.batch);
        return result;
    }
};

class ServingEngine {
    struct Worker {
        SerialWorker<void> thread;
        std::unique_ptr<ServingRank> rank;
        SampleBatch result;
        ~Worker() {
            thread.submit([this] { rank.reset(); }).wait();
        }
    };
    ServingConfig cfg_;
    std::vector<std::unique_ptr<Worker>> workers_;

    // Do not return the batch or release its leases until all ranks retire,
    // even if one worker reports an error.
    template <typename F>
    void dispatch(F fn) {
        std::vector<std::future<void>> done;
        done.reserve(workers_.size());
        try {
            for (size_t i = 0; i < workers_.size(); ++i) {
                done.push_back(workers_[i]->thread.submit([&, i] { fn(*workers_[i], i); }));
            }
        } catch (...) {
            for (auto &f : done) {
                f.wait();
            }
            throw;
        }
        for (auto &f : done) {
            f.wait();
        }
        for (auto &f : done) {
            f.get();
        }
    }

    SampleBatch forward(const ScheduleBatch &batch) {
        PackedBatch packed(batch);
        dispatch([&](Worker &worker, size_t) { worker.result = worker.rank->run(packed); });
        auto &result = workers_.front()->result;
        for (auto &worker : workers_) {
            if (!sampling::required(packed.sampling_rows) && worker->result.ids != result.ids) {
                throw std::runtime_error("DeepSeek TP token disagreement");
            }
        }
        return std::move(result);
    }

public:
    Scheduler scheduler;
    EventLoop loop;
    void validate_request(const std::vector<int64_t> &tokens, size_t limit, float temperature, float top_p, int top_k, int top_logprobs = -1, bool sampling_mask = false) const {
        const auto vocab = cfg_.text.at("vocab_size").get<int64_t>();
        if (std::any_of(tokens.begin(), tokens.end(), [vocab](auto id) { return id < 0 || id >= vocab; })) {
            throw std::invalid_argument("invalid DeepSeek input token");
        }
        if (tokens.size() > size_t(cfg_.context) || limit > size_t(cfg_.context) - tokens.size() + 1) {
            throw std::invalid_argument("request exceeds DeepSeek cache capacity");
        }
        if (top_logprobs > vocab || (sampling_mask && top_k > vocab) || ((top_logprobs >= 0 || (temperature > 0 && top_p > 0 && top_k != 1)) && !sampling::available(runtime::Device::Type::kHygon))) {
            throw std::invalid_argument("invalid candidate count or unavailable sampling provider");
        }
    }

    ServingEngine(ServingConfig cfg, std::vector<RankWeights> weights, int budget, int chunk, const std::string &policy)
        : cfg_(std::move(cfg)), scheduler(cfg_.pages, cfg_.page, cfg_.slots, budget, false, policy, chunk,
                                          StatePlan(cfg_.text).groups(cfg_.slots, cfg_.pairs(), cfg_.page)),
          loop(scheduler, [this](const ScheduleBatch &b) { return forward(b); }) {
        infinicclUniqueId id{};
        if (weights.empty() || infinicclGetUniqueId(&id) != infinicclSuccess) {
            throw std::runtime_error("cannot initialize DeepSeek TP ranks");
        }
        for (size_t i = 0; i < weights.size(); ++i) {
            workers_.push_back(std::make_unique<Worker>());
        }
        dispatch([&](Worker &worker, size_t i) {
            worker.rank = std::make_unique<ServingRank>(cfg_, int(i), int(weights.size()), std::move(weights[i]));
        });
        // Don't strand peers in collective initialization if allocation failed.
        dispatch([&](Worker &worker, size_t) { worker.rank->connect(id); });
    }
};

} // namespace infinilm::v2::deepseek_v41
