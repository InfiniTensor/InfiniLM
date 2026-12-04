#pragma once

#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace infinilm::v2 {
using GraphShape = std::pair<size_t, size_t>; // physical rows, query tokens

inline size_t positive_graph_parameter(std::string_view s) {
    size_t n{};
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size() || !n) {
        throw std::invalid_argument("expected a positive V2 graph parameter");
    }
    return n;
}

inline std::vector<GraphShape> graph_capture_plan(size_t max_rows, const char *override_shapes = nullptr) {
    if (!max_rows || max_rows > INT32_MAX) {
        throw std::invalid_argument("invalid V2 graph row capacity");
    }
    std::vector<GraphShape> plan;
    if (!override_shapes) {
        // As in SGLang's no-padding mode: exact decode coverage, largest first.
        for (size_t r = max_rows; r > 0; --r) {
            plan.emplace_back(r, r);
        }
        return plan;
    }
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
