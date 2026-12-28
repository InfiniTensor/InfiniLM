#pragma once
#include <cstdint>
#include <optional>
#include <vector>

namespace infinilm::v2 {

struct SamplingRow {
    float temperature{};
    float top_p{1};
    int top_k{1};
    float uniform{};
    int top_logprobs{-1}; // -1: no scores, 0: selected token only
    bool sampling_mask{};

    bool greedy() const { return temperature == 0 || top_p == 0 || top_k == 1; }
    bool operator==(const SamplingRow &other) const {
        return temperature == other.temperature && top_p == other.top_p && top_k == other.top_k && uniform == other.uniform && top_logprobs == other.top_logprobs && sampling_mask == other.sampling_mask;
    }
};

// Counter-based SplitMix64: batch reordering, speculative lookahead and
// discarded intermediate prefill chunks must not advance a request's RNG.
inline float sampling_uniform(uint64_t seed, uint64_t position) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL * (position + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return static_cast<float>((z ^ (z >> 31)) >> 40) * (1.0f / 16777216);
}

struct TokenScore {
    float logprob{};
    float sampling_logprob{};
    int support{};
    std::vector<int32_t> ids;
    std::vector<float> logprobs;
};

struct SampleBatch {
    std::vector<int64_t> ids;
    std::vector<TokenScore> scores; // empty or indexed like ids
};
} // namespace infinilm::v2
