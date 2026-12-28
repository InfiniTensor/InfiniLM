#include "process_rank_group.hpp"
#include "../../config/config_factory.hpp"
#include "../../engine/distributed/tcp_rendezvous.hpp"
#include "completion_worker.hpp"
#include "execution_ticket.hpp"
#include "rank_inputs.hpp"
#include "rank_protocol.hpp"
#include <algorithm>
#include <cerrno>
#include <spdlog/spdlog.h>
#include <system_error>
#ifdef __linux__
#include <sys/socket.h>
#endif

namespace infinilm::v2::engine {
namespace {
using ipc::Packet;
enum class Capture : uint8_t { No,
                               Yes,
                               Ready };

#ifdef __linux__
void transfer(int fd, void *data, size_t size, bool send) {
    char *p = static_cast<char *>(data);
    while (size) {
        const auto n = send ? ::send(fd, p, size, MSG_NOSIGNAL) : ::recv(fd, p, size, 0);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            throw std::system_error(errno, std::generic_category(), "V2 rank transport");
        }
        if (!n) {
            throw std::runtime_error("V2 rank peer disconnected");
        }
        p += n;
        size -= n;
    }
}
#else
void transfer(int, void *, size_t, bool) { throw std::runtime_error("process ranks require Linux"); }
#endif
template <class T>
void write_value(int fd, const T &value) {
    static_assert(std::is_trivially_copyable_v<T>);
    transfer(fd, const_cast<T *>(&value), sizeof(T), true);
}
template <class T>
T read_value(int fd) {
    static_assert(std::is_trivially_copyable_v<T>);
    T value{};
    transfer(fd, &value, sizeof(T), false);
    return value;
}

// Only startup has CPU barriers. Every participant must agree on capture
// limits and finish recording before any participant starts replay.
void coordinate_capture(const std::vector<std::pair<int, int>> &peers) {
    for (;;) {
        size_t ready = 0;
        bool all = true;
        for (auto [fd, _] : peers) {
            const auto vote = read_value<Capture>(fd);
            ready += vote == Capture::Ready;
            all &= vote == Capture::Yes;
        }
        if (ready == peers.size()) {
            return;
        }
        if (ready) {
            throw std::runtime_error("inconsistent graph coverage across process ranks");
        }
        for (auto [fd, _] : peers) {
            write_value(fd, all);
        }
    }
}

struct Bootstrap {
    size_t rank, world, replicas, pages, block_size, max_batch;
    int device;
    runtime::Device::Type type;
    backends::AttentionBackend attention;
    double fraction;
    infinicclUniqueId world_id;
    bool capture, padded_full;
    size_t decode_limit;
    infinicclUniqueId attention_id;
    size_t ep;
    bool graph_world;
    infinicclUniqueId graph_id;
};
struct Communicator {
    infinicclComm_t comm{};
    void init(const infinicclUniqueId &id, size_t size, size_t rank) {
        if (size > 1 && infinicclCommInitRank(&comm, static_cast<int>(size), id, static_cast<int>(rank)) != infinicclSuccess) {
            throw std::runtime_error("cannot initialize V2 process communicator");
        }
    }
    ~Communicator() {
        if (comm) {
            infinicclCommDestroy(comm);
        }
    }
};
infinicclUniqueId unique_id() {
    infinicclUniqueId id{};
    if (infinicclGetUniqueId(&id) != infinicclSuccess) {
        throw std::runtime_error("V2 process group ID creation failed");
    }
    return id;
}
} // namespace

void ipc::Packet::send(int fd) const {
    write_value(fd, data_.size());
    transfer(fd, const_cast<char *>(data_.data()), data_.size(), true);
}
ipc::Packet ipc::Packet::receive(int fd) {
    Packet p;
    auto bytes = read_value<size_t>(fd);
    if (bytes > (size_t{1} << 30)) {
        throw std::runtime_error("invalid V2 packet length");
    }
    p.data_.resize(bytes);
    transfer(fd, p.data_.data(), bytes, false);
    return p;
}

ProcessRankGroup::ProcessRankGroup(const ProcessOptions &process, const std::string &config,
                                   const distributed::DistConfig &dist, runtime::Device::Type type, const cache::PagedKVCacheConfig &cache,
                                   bool capture, backends::AttentionBackend attention, const GraphCaptureOptions &graphs, size_t dp, const NodeConfig &nodes)
    : peers_(process.sockets), dp_(dp), tp_(dp ? peers_.size() / dp : 0), pages_(cache.num_blocks()) {
    if (!tp_ || peers_.size() != dist.tp_device_ids.size() || peers_.size() % dp) {
        throw std::invalid_argument("invalid process rank count");
    }
    infini::rt::set_runtime_device_type(type);
    // Only the node coordinators rendezvous. A worker receives both group
    // IDs over its private socket and creates communicators on its own device.
    const auto world = peers_.size() * nodes.count;
    const auto replicas = dp_ * nodes.count;
    const bool graph_world = nodes.count > 1 && capture;
    struct {
        infinicclUniqueId eager, graph;
    } ids{};
    if (nodes.rank == 0) {
        ids.eager = unique_id();
        if (graph_world) {
            ids.graph = unique_id();
        }
    }
    if (nodes.count > 1) {
        distributed::broadcast_rendezvous_payload({nodes.address, nodes.port, static_cast<int>(nodes.count), static_cast<int>(nodes.rank)}, &ids, sizeof(ids));
    }
    std::vector<infinicclUniqueId> attention_ids(dp_);
    if (replicas > 1 && tp_ > 1) {
        for (auto &group : attention_ids) {
            group = unique_id();
        }
    }
    Packet config_message;
    config_message.put(std::vector<char>(config.begin(), config.end()));
    config_message.put(graphs.decode_sizes);
    config_message.put(graphs.prefill_tokens);
    for (size_t i = 0; i < peers_.size(); ++i) {
        int fd = peers_[i].first;
        write_value(fd, Bootstrap{nodes.rank * peers_.size() + i, world, replicas, pages_, cache.block_size(), cache.max_batch_size(),
                                  dist.tp_device_ids[i], type, attention, process.fraction, ids.eager, capture, graphs.padded_full, graphs.max_decode_bs.value_or(0), attention_ids[i / tp_], static_cast<size_t>(dist.moe_ep_size), graph_world, ids.graph});
        config_message.send(fd);
    }
    pages_ = process.fraction ? process.max_pages : cache.num_blocks();
    for (auto [fd, _] : peers_) {
        pages_ = std::min(pages_, read_value<size_t>(fd));
    }
    if (!pages_) {
        throw std::runtime_error("no KV pages available on V2 process ranks");
    }
    for (auto [fd, _] : peers_) {
        write_value(fd, pages_);
    }
    for (auto [fd, _] : peers_) {
        if (read_value<size_t>(fd) != pages_) {
            throw std::runtime_error("rank cache size mismatch");
        }
    }
    if (capture) {
        coordinate_capture(peers_);
        // Use actual capture results, not the requested shapes, when padding
        // the cross-node decode wave (including otherwise idle replicas).
        for (auto [fd, _] : peers_) {
            auto packet = Packet::receive(fd);
            auto sizes = packet.vector<size_t>();
            packet.finish();
            if (fd == peers_.front().first) {
                buckets_ = std::move(sizes);
            } else if (buckets_ != sizes) {
                throw std::runtime_error("inconsistent V2 process graph buckets");
            }
        }
    }
    spdlog::info("V2 process ranks ready: ranks={} attention_tp={} dp={} KV pages={}", peers_.size(), tp_, dp_, pages_);
}

size_t ProcessRankGroup::decode_bucket(size_t rows) const {
    auto it = std::lower_bound(buckets_.begin(), buckets_.end(), rows);
    return it == buckets_.end() ? 0 : *it;
}

// Fan out a complete step before waiting for a single acknowledgement:
// every rank must enter the same collectives, even on an idle replica.
Submission ProcessRankGroup::dispatch(const StepPlan *plans) {
    const uint64_t seq = ++sequence_;
    for (size_t i = 0; i < dp_; ++i) {
        auto packet = ipc::encode(seq, plans[i]);
        for (size_t j = 0; j < tp_; ++j) {
            packet.send(peers_[i * tp_ + j].first);
        }
    }
    Submission out{};
    for (size_t i = 0; i < peers_.size(); ++i) {
        auto ack = read_value<Submission>(peers_[i].first);
        if (ack.handle.sequence != seq) {
            throw std::runtime_error("out of order V2 process acknowledgement");
        }
        if (i == 0) {
            out = ack;
        } else {
            out.upload_bytes += ack.upload_bytes;
            out.table_hits += ack.table_hits;
        }
    }
    return out;
}

Submission ProcessRankGroup::submit(StepPlan plan) {
    Submission out;
    auto handle = ring_.submit(plan, [&](size_t &rows) {
        rows = plan.total_lengths.size();
        out = dispatch(&plan);
    });
    if (handle.sequence != out.handle.sequence) {
        throw std::logic_error("process sequence mismatch");
    }
    return out;
}
ReplicaResults ProcessRankGroup::retire(uint64_t seq, const std::vector<size_t> &rows) {
    ReplicaResults result;
    result.samples.resize(dp_);
    for (size_t i = 0; i < peers_.size(); ++i) {
        auto reply = Packet::receive(peers_[i].second);
        if (reply.get<uint64_t>() != seq) {
            throw std::runtime_error("stale V2 rank completion");
        }
        if (i % tp_ == 0) {
            auto &batch = result.samples[i / tp_];
            auto &ids = batch.ids;
            ids = reply.vector<int64_t>();
            if (ids.size() != rows.at(i / tp_)) {
                throw std::runtime_error("invalid V2 process result length");
            }
            if (reply.get<uint8_t>()) {
                batch.scores.resize(ids.size());
                for (auto &score : batch.scores) {
                    score.logprob = reply.get<float>();
                    score.sampling_logprob = reply.get<float>();
                    score.support = reply.get<int>();
                    score.ids = reply.vector<int32_t>();
                    score.logprobs = reply.vector<float>();
                }
            }
        }
        reply.finish();
    }
    return result;
}
SampleBatch ProcessRankGroup::collect(ExecutionHandle handle) {
    return ring_.collect(handle, [&](size_t rows) {auto result=retire(handle.sequence,{rows});return std::move(result.samples.front()); });
}
ReplicaResults ProcessRankGroup::run_replicas(std::vector<StepPlan> plans) {
    if (plans.size() != dp_) {
        throw std::logic_error("incorrect V2 replica count");
    }
    auto out = dispatch(plans.data());
    std::vector<size_t> rows;
    for (const auto &p : plans) {
        rows.push_back(p.total_lengths.size());
    }
    auto result = retire(out.handle.sequence, rows);
    result.full_graph = out.full_graph;
    return result;
}

namespace {
void serve_steps(RankExecutor &executor, int command, int completion) {
    const auto &rank = executor.rank();
    RankInputs inputs;
    std::array<std::shared_ptr<ExecutionTicket>, 2> tickets;
    for (auto &ticket : tickets) {
        ticket = std::make_shared<ExecutionTicket>(rank.tp_size);
    }
    CompletionWorker completions;
    std::future<std::chrono::steady_clock::time_point> drained;
    for (uint64_t seq = 1;; ++seq) {
        auto packet = Packet::receive(command);
        const auto id = packet.get<uint64_t>();
        if (!id) {
            break;
        }
        if (id != seq) {
            throw std::runtime_error("V2 rank command sequence mismatch");
        }
        auto plan = ipc::decode(packet, id);
        const auto rows = plan.total_lengths.size();
        auto ticket = tickets[(seq - 1) % tickets.size()];
        ticket->source_rows = std::move(plan.source_rows);
        auto input = inputs.materialize(std::move(plan));
        input.v2_ticket = ticket;
        ticket->source_table = input.block_tables.value_or(runtime::Tensor{});
        executor.run(input);
        auto &local = ticket->ranks.at(rank.tp_rank);
        write_value(command, Submission{{seq}, local.full_graph, local.piecewise_graph, local.padded_prefill_graph, local.reused_table, local.upload_bytes});
        if (drained.valid()) {
            drained.get();
        }
        drained = completions.submit([=, ids = executor.output().output_ids, scores = executor.output().scores, root = rank.tp_rank == 0]() mutable {
            try {
                ticket->wait();
                Packet result;
                result.put(seq);
                if (root) {
                    std::vector<int64_t> tokens(rows);
                    if (rows) {
                        if (!ids || ids->numel() != rows || ids->dtype() != runtime::DataType::kInt64 || ids->device().type() != runtime::Device::Type::kCpu) {
                            throw std::runtime_error("invalid V2 rank IDs");
                        }
                        std::memcpy(tokens.data(), ids->data(), rows * sizeof(int64_t));
                    }
                    ticket->ranks.front().score_buffer.collect(scores);
                    result.put(tokens);
                    result.put<uint8_t>(rows && !scores.empty());
                    if (rows) {
                        for (auto &score : scores) {
                            result.put(score.logprob);
                            result.put(score.sampling_logprob);
                            result.put(score.support);
                            result.put(score.ids);
                            result.put(score.logprobs);
                        }
                    }
                }
                result.send(completion);
            } catch (...) {
#ifdef __linux__
                ::shutdown(completion, SHUT_RDWR);
                ::shutdown(command, SHUT_RDWR);
#endif
                throw;
            }
            return std::chrono::steady_clock::now();
        });
    }
    if (drained.valid()) {
        drained.get();
    }
}
} // namespace

void serve_rank(int command, int completion, const LoadRank &load) {
    auto b = read_value<Bootstrap>(command);
    auto config_packet = Packet::receive(command);
    auto bytes = config_packet.vector<char>();
    const std::string config_text(bytes.begin(), bytes.end());
    GraphCaptureOptions graphs;
    if (b.decode_limit) {
        graphs.max_decode_bs = b.decode_limit;
    }
    graphs.decode_sizes = config_packet.vector<size_t>();
    graphs.prefill_tokens = config_packet.vector<size_t>();
    graphs.padded_full = b.padded_full;
    config_packet.finish();
    auto model = config::ConfigFactory::createConfig(config_text);
    infini::rt::set_runtime_device_type(b.type);
    INFINILM_CHECK_ERROR(infini::rt::runtime::SetDevice(b.device));
    Communicator world;
    world.init(b.world_id, b.world, b.rank);
    distributed::RankInfo rank(runtime::Device{b.type, b.device});
    rank.tp_size = rank.world_size = static_cast<int>(b.world);
    rank.tp_rank = rank.world_rank = static_cast<int>(b.rank);
    rank.comm = world.comm;

    // Preserve the global communicator for routed experts before narrowing
    // the model's rank and collective domain to one attention replica.
    const size_t tp = b.world / b.replicas;
    Communicator graph_world;
    std::optional<ExpertParallel> experts;
    if (b.ep > 1) {
        auto placement = layers::moe::make_ep_config("local_allreduce", b.ep, rank.tp_size, rank.tp_rank);
        experts.emplace(ExpertParallel{rank, placement, b.rank / tp, tp, model->get<size_t>("hidden_size"), model->get_dtype(), {}, {}, {}});
        if (b.graph_world) {
            graph_world.init(b.graph_id, b.world, b.rank);
            experts->graph_comm = graph_world.comm;
        }
        if (model->get_or<std::string>("v2_dp_comm_strategy", "gather") == "sum-len") {
            experts->exchange = ExpertParallel::Exchange::SumLen;
        }
    }
    Communicator attention;
    if (b.replicas > 1) {
        attention.init(b.attention_id, tp, b.rank % tp);
        rank.comm = attention.comm;
        rank.tp_size = rank.world_size = static_cast<int>(tp);
        rank.tp_rank = rank.world_rank = static_cast<int>(b.rank % tp);
    }
    auto ctx = std::make_shared<global_state::InfinilmConfig>(b.attention, model, false, "disabled", 1, false);
    cache::PagedKVCacheConfig cache(b.pages, b.block_size, b.max_batch);
    RankBarrier barrier(1);
    RankExecutor executor(ctx, rank, &cache, &barrier, b.capture, b.attention, 0, graphs, std::move(experts));
    try {
        executor.initialize();
        load(executor, config_text, b.rank, b.ep);
        write_value(command, b.fraction ? executor.kv_page_budget(b.fraction) : b.pages);
        const auto pages = read_value<size_t>(command);
        if (b.fraction) {
            cache::PagedKVCacheConfig sized(pages, b.block_size, b.max_batch);
            executor.reset_cache(&sized, 0);
        }
        write_value(command, pages);
        if (b.capture) {
            executor.compile([command](bool vote) {
                write_value(command, vote ? Capture::Yes : Capture::No);
                return read_value<bool>(command);
            });
            write_value(command, Capture::Ready);
            std::vector<size_t> sizes;
            while (auto bucket = executor.decode_bucket(sizes.empty() ? 1 : sizes.back() + 1)) {
                sizes.push_back(bucket);
            }
            Packet report;
            report.put(sizes);
            report.send(command);
        }
        serve_steps(executor, command, completion);
    } catch (...) {
        executor.on_failure(std::current_exception());
        throw;
    }
    executor.shutdown();
}
} // namespace infinilm::v2::engine
