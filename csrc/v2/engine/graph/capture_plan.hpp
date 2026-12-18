#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infinilm::v2 {
using GraphShape = std::pair<size_t, size_t>; // physical rows, query tokens

inline size_t graph_page_table_width(size_t context_tokens, size_t page_size, size_t pool_pages) {
    if (!context_tokens || !page_size || !pool_pages) {
        throw std::invalid_argument("invalid V2 graph KV capacity");
    }
    return std::min(pool_pages, 1 + (context_tokens - 1) / page_size);
}

struct GraphCaptureOptions {
    std::optional<size_t> max_decode_bs;
    std::vector<size_t> decode_sizes;
    std::vector<size_t> prefill_tokens;
    bool padded_full{};

    std::optional<size_t> decode_limit() const {
        if (decode_sizes.empty()) {
            return max_decode_bs;
        }
        const auto largest = *std::max_element(decode_sizes.begin(), decode_sizes.end());
        if (max_decode_bs && largest > *max_decode_bs) {
            throw std::invalid_argument("decode graph batch size exceeds configured maximum");
        }
        return largest;
    }
};

// SGLang's decode capture ceiling uses total device memory, not remaining KV space.
inline size_t auto_decode_graph_limit(size_t total_mib, size_t tp_size) {
    if (!total_mib) {
        return 160;
    }
    if (total_mib < 20 * 1024) {
        return 8;
    }
    if (total_mib < 35 * 1024) {
        return tp_size < 4 ? 48 : 160;
    }
    if (total_mib < 60 * 1024) {
        return tp_size < 4 ? 32 : 160;
    }
    if (total_mib < 160 * 1024) {
        return tp_size < 4 ? 256 : 512;
    }
    return 512;
}

// Budget pinned workspaces for automatic MoE capture. Each EP rank sees
// routes from every attention group. Explicit shapes bypass this estimate;
// warmup and recording determine whether the actual operators can capture.
inline size_t auto_moe_decode_graph_limit(size_t local_experts, size_t topk, size_t groups) {
    constexpr size_t route_budget = 65535;
    const size_t routes = local_experts > route_budget / 4 ? route_budget : 4 * local_experts;
    if (!groups || !topk || routes / groups < topk) {
        throw std::invalid_argument("MoE automatic graph budget cannot cover a decode row; specify explicit decode sizes");
    }
    return routes / groups / topk;
}

inline size_t positive_graph_parameter(std::string_view s) {
    size_t n{};
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size() || !n) {
        throw std::invalid_argument("expected a positive V2 graph parameter");
    }
    return n;
}

inline std::vector<size_t> normalized_prefill_tokens(std::vector<size_t> result) {
    for (const auto n : result) {
        if (n < 2 || n > INT32_MAX) {
            throw std::invalid_argument("invalid V2 prefill token bucket");
        }
    }
    std::sort(result.rbegin(), result.rend());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

inline std::vector<GraphShape> graph_capture_plan(size_t max_rows, const char *override_shapes = nullptr, const std::vector<size_t> &decode_sizes = {}) {
    if (!max_rows || max_rows > INT32_MAX) {
        throw std::invalid_argument("invalid V2 graph row capacity");
    }
    std::vector<GraphShape> plan;
    if (!decode_sizes.empty()) {
        if (override_shapes) {
            throw std::invalid_argument("cannot combine explicit decode sizes with INFINILM_V2_GRAPH_SHAPES");
        }
        for (auto rows : decode_sizes) {
            if (!rows || rows > max_rows) {
                throw std::invalid_argument("V2 decode graph batch size outside configured capacity");
            }
            plan.emplace_back(rows, rows);
        }
    } else if (!override_shapes) {
        // As in SGLang's no-padding mode: exact decode coverage, largest first.
        for (size_t r = max_rows; r > 0; --r) {
            plan.emplace_back(r, r);
        }
        return plan;
    } else {
        std::istringstream list(override_shapes);
        std::string item;
        while (std::getline(list, item, ',')) {
            const auto colon = item.find(':');
            if (colon == std::string::npos) {
                throw std::invalid_argument("V2 graph shape requires rows:tokens");
            }
            const auto r = positive_graph_parameter(std::string_view(item).substr(0, colon));
            const auto t = positive_graph_parameter(std::string_view(item).substr(colon + 1));
            if (r > max_rows || t < r || t > INT32_MAX) {
                throw std::invalid_argument("V2 graph shape outside configured capacity");
            }
            plan.emplace_back(r, t);
        }
    }
    if (plan.empty()) {
        throw std::invalid_argument("no eligible V2 graph shapes");
    }
    std::sort(plan.begin(), plan.end(), [](GraphShape a, GraphShape b) {
        return a.second != b.second ? a.second > b.second : a.first > b.first;
    });
    plan.erase(std::unique(plan.begin(), plan.end()), plan.end());
    return plan;
}
} // namespace infinilm::v2
