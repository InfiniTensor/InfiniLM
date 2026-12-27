#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace infinilm::models::deepseek_v4 {

// The last token of a group can attend its own completed block. Ranking is
// local to one request, even when logits contain later keys from this chunk.
inline size_t visible_index_blocks(int64_t position) {
    return (static_cast<size_t>(position) + 1) / 4;
}

inline void select_index_blocks(int32_t *out, const float *scores, size_t visible,
                                size_t topk, size_t slot_base) {
    if (visible <= topk) {
        std::iota(out, out + visible, static_cast<int32_t>(slot_base));
        return;
    }
    if (!std::all_of(scores, scores + visible, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("deepseek_v4: non-finite index score");
    }

    // Break BF16 ties in favor of earlier blocks and preserve chronological
    // order for the attention reduction, as in the dense masked reference.
    std::vector<int32_t> order(visible);
    std::iota(order.begin(), order.end(), 0);
    std::nth_element(order.begin(), order.begin() + topk, order.end(), [&](int32_t i, int32_t j) {
        return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
    });
    std::sort(order.begin(), order.begin() + topk);
    for (size_t i = 0; i < topk; ++i) {
        out[i] = static_cast<int32_t>(slot_base) + order[i];
    }
}

} // namespace infinilm::models::deepseek_v4
