#include "../../../csrc/models/deepseek_v4/deepseek_v4_indexer.hpp"

#include <cassert>
#include <limits>
#include <random>

using namespace infinilm::models::deepseek_v4;

int main() {
    assert(visible_index_blocks(2) == 0);
    assert(visible_index_blocks(3) == 1);
    assert(visible_index_blocks(2050) == 512);
    assert(visible_index_blocks(2051) == 513);

    // Identical caches but different queries must not select the same tail.
    std::vector<int32_t> ids(2);
    const float a[] = {-1, -5, -1, -1, 7};
    const float b[] = {-6, -3, -2, -8, 7};
    select_index_blocks(ids.data(), a, 4, 2, 11);
    assert((ids == std::vector<int32_t>{11, 13}));
    select_index_blocks(ids.data(), b, 4, 2, 11);
    assert((ids == std::vector<int32_t>{12, 13}));
    select_index_blocks(ids.data(), b, 5, 2, 11);
    assert((ids == std::vector<int32_t>{13, 15}));

    // Compare against stable dense ranking on the 512-block transition,
    // ragged continuations and a 16K context with another slot's base.
    std::mt19937 rng(42);
    for (size_t visible : {0, 1, 511, 512, 513, 514, 621, 4096, 4352}) {
        constexpr size_t topk = 512;
        constexpr size_t base = 4416;
        const size_t take = std::min(visible, topk);
        std::vector<float> scores(visible + 1);
        for (auto &v : scores) {
            v = static_cast<float>(static_cast<int>(rng() % 11) - 8);
        }
        scores.back() = std::numeric_limits<float>::infinity(); // future block
        std::vector<int32_t> expected(visible);
        std::iota(expected.begin(), expected.end(), 0);
        std::stable_sort(expected.begin(), expected.end(), [&](int32_t i, int32_t j) {
            return scores[i] > scores[j];
        });
        expected.resize(take);
        std::sort(expected.begin(), expected.end());
        ids.assign(topk + 1, -1);
        select_index_blocks(ids.data(), visible <= topk ? nullptr : scores.data(), visible, topk, base);
        assert(ids[take] == -1);
        for (size_t i = 0; i < take; ++i) {
            assert(ids[i] == static_cast<int32_t>(base) + expected[i]);
        }
    }
}
