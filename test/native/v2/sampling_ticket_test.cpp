// Link against infinilm_runtime, infiniops and infinirt. Run with "nvidia" or "hygon".
#include "v2/engine/execution_ticket.hpp"
#include "v2/sampling/sampler.hpp"

#include <cassert>
#include <cmath>
#include <string_view>

using namespace infinilm;

int main(int argc, char **argv) {
    using Type = runtime::Device::Type;
    if (argc != 2 || (std::string_view(argv[1]) != "hygon" && std::string_view(argv[1]) != "nvidia")) {
        return 2;
    }
    const auto type = std::string_view(argv[1]) == "hygon" ? Type::kHygon : Type::kNvidia;
    auto rt = runtime::Runtime::create(runtime::Device{type, 0});
    rt->activate();
    assert(v2::sampling::available(type));

    // Two packed prompts, each with two positions. The first row is greedy.
    // The second draws from four equiprobable tokens after truncation.
    auto x = runtime::Tensor::empty(*rt, {1, 4, 8}, runtime::DataType::kFloat32);
    auto ids = runtime::Tensor::empty(*rt, {2}, runtime::DataType::kInt64);
    float data[32]{};
    data[8 + 4] = 8;
    rt->memcpyH2D(x->data(), data, sizeof(data), false);
    std::vector<v2::SamplingRow> rows{{0, 1, 1, 0, 2, true}, {1, 1, 4, 0.55f, 3, true}};
    const int32_t offsets[] = {0, 2, 4};
    const auto sync = v2::sampling::sample(*rt, x, ids, rows, offsets);
    assert(sync.size() == 2 && sync[0].sampling_logprob == 0 && sync[1].support == 4);
    assert(std::abs(sync[1].sampling_logprob + std::log(4.0)) < 1e-5);

    v2::RankTicket ticket;
    auto deferred = [&]() {
        ticket.prepare_event(*rt);
        auto scores = v2::sampling::sample(*rt, x, ids, rows, offsets, &ticket.score_buffer);
        assert(scores.empty());
        auto host = ticket.publish(*rt, ids);
        ticket.wait();
        ticket.score_buffer.collect(scores);
        auto *tokens = reinterpret_cast<const int64_t *>(host->data());
        assert(tokens[0] == 4 && tokens[1] == 2);
        return scores;
    };
    auto scores = deferred();
    assert(scores.size() == 2 && sync[0].ids == scores[0].ids && sync[1].logprobs == scores[1].logprobs);
    // Reuse the same ticket without top candidates or masks.
    for (auto &row : rows) {
        row.top_logprobs = 0;
        row.sampling_mask = false;
    }
    scores = deferred();
    assert(scores.size() == 2 && scores[0].ids.empty() && scores[1].logprob == sync[1].logprob);
    for (auto &row : rows) {
        row.top_logprobs = -1;
    }
    scores = deferred();
    assert(scores.empty());
}
