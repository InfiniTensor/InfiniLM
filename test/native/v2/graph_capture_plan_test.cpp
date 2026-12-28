#include "v2/engine/graph/capture_plan.hpp"

#include <stdexcept>
#include <tuple>

int main() {
    using namespace infinilm::v2;
    for (auto [context, page, pool, expected] : std::vector<std::tuple<size_t, size_t, size_t, size_t>>{
             {4096, 256, 2304, 16}, {4096, 64, 2304, 64}, {4097, 64, 2304, 65}, {65536, 64, 2304, 1024}, {65536, 64, 12, 12}, {1, 256, 1, 1}}) {
        if (graph_page_table_width(context, page, pool) != expected) {
            throw std::logic_error("incorrect graph page-table coverage");
        }
    }
    if (!normalized_prefill_tokens({}).empty() || normalized_prefill_tokens({16, 256, 16}) != std::vector<size_t>{256, 16}) {
        throw std::logic_error("invalid prefill bucket order or opt-in");
    }
    for (size_t invalid : {0U, 1U, 2147483648U}) {
        try {
            (void)normalized_prefill_tokens({invalid});
        } catch (const std::invalid_argument &) { continue; }
        throw std::logic_error("accepted invalid prefill bucket");
    }
    for (auto [mib, small_tp, large_tp] : std::vector<std::tuple<size_t, size_t, size_t>>{
             {0, 160, 160}, {20479, 8, 8}, {20480, 48, 160}, {35840, 32, 160}, {61440, 256, 512}, {81920, 256, 512}, {163840, 512, 512}}) {
        if (auto_decode_graph_limit(mib, 3) != small_tp || auto_decode_graph_limit(mib, 4) != large_tp) {
            throw std::logic_error("incorrect automatic decode coverage");
        }
    }
    if (auto_moe_decode_graph_limit(128, 8, 1) != 64 || auto_moe_decode_graph_limit(8, 8, 2) != 2 || auto_moe_decode_graph_limit(65536, 8, 2) != 4095) {
        throw std::logic_error("incorrect MoE graph workspace budget");
    }
    for (size_t cap : {1, 7, 32}) {
        const auto plan = graph_capture_plan(cap);
        if (plan.size() != cap) {
            throw std::logic_error("missing decode shapes");
        }
        for (size_t i = 0; i < cap; ++i) {
            if (plan[i] != GraphShape{cap - i, cap - i}) {
                throw std::logic_error("decode capture must be exact and largest first");
            }
        }
    }
    GraphCaptureOptions options{std::nullopt, {8, 12, 1, 12}, {}, false};
    if (options.decode_limit() != 12 || graph_capture_plan(32, nullptr, options.decode_sizes) != std::vector<GraphShape>{{12, 12}, {8, 8}, {1, 1}}) {
        throw std::logic_error("explicit decode coverage must be exact, unique and largest first");
    }
    for (auto invalid : {std::vector<size_t>{0}, std::vector<size_t>{1, 5}}) {
        try {
            (void)graph_capture_plan(4, nullptr, invalid);
        } catch (const std::invalid_argument &) { continue; }
        throw std::logic_error("accepted decode size outside capacity");
    }
    try {
        (void)graph_capture_plan(4, "2:2", {2});
        throw std::logic_error("accepted conflicting graph overrides");
    } catch (const std::invalid_argument &) {}
    if (graph_capture_plan(4, "2:2,1:16,2:16,1:16") != std::vector<GraphShape>{{2, 16}, {1, 16}, {2, 2}}) {
        throw std::logic_error("incorrect explicit capture plan");
    }
    for (auto invalid : {"", "0:1", "1", "5:5", "2:1"}) {
        try {
            (void)graph_capture_plan(4, invalid);
        } catch (const std::invalid_argument &) { continue; }
        throw std::logic_error("accepted invalid graph shape");
    }
}
