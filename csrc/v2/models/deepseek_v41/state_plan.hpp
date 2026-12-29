#pragma once

#include "../../scheduler/state_groups.hpp"
#include <algorithm>
#include <nlohmann/json.hpp>

namespace infinilm::v2::deepseek_v41 {

// Each layer has private window state. Persistent global KV and index keys
// belong to kv_source; top-k choices are per-step scratch from index_source.
struct LayerState {
    int ratio;
    int kv_source;
    int index_source;
};

struct StatePlan {
    static constexpr std::size_t slot_group = 0;
    static constexpr std::size_t pair_group = 1;
    int window;
    int candidate_source;
    std::vector<LayerState> layers;

    static std::size_t pair_pages(std::size_t pages, std::size_t slots, std::size_t page, std::size_t context) {
        // A request with p primary pages needs at most ceil(p/2) pair pages.
        // Sum before rounding: each active slot can add at most half a page.
        const auto shared = (pages + std::min(pages, slots)) / 2;
        const auto per_slot = (context / 2 + page - 1) / page;
        return std::min(shared, slots * per_slot);
    }

    explicit StatePlan(const nlohmann::json &text) {
        int count = text.at("num_hidden_layers").get<int>();
        window = text.at("sliding_window").get<int>();
        candidate_source = text.value("candidate_source_layer_id", -1);
        auto ratios = text.at("compress_ratios").get<std::vector<int>>();
        auto kv = text.at("kv_source_layer_ids").get<std::vector<int>>();
        auto index = text.at("index_source_layer_ids").get<std::vector<int>>();
        auto valid = [count](const std::vector<int> &v) {
            return v.empty() || (v.front() >= 0 && v.back() < count && std::is_sorted(v.begin(), v.end()) && std::adjacent_find(v.begin(), v.end()) == v.end());
        };
        // Checkpoint ratios can include extra MTP layers after the decoder.
        if (window <= 0 || count <= 0 || ratios.size() < std::size_t(count) || !valid(kv) || !valid(index) || !std::includes(index.begin(), index.end(), kv.begin(), kv.end()) || (candidate_source != -1 && !std::binary_search(index.begin(), index.end(), candidate_source))) {
            throw std::invalid_argument("invalid DeepSeek V4.1 state sources");
        }
        int owner = -1, selector = -1;
        for (int i = 0; i < count; ++i) {
            const int ratio = ratios[i];
            if (!i || ratio != ratios[i - 1]) {
                owner = selector = -1;
            }
            if (std::binary_search(kv.begin(), kv.end(), i)) {
                owner = i;
            }
            if (std::binary_search(index.begin(), index.end(), i)) {
                selector = i;
            }
            if (ratio < 0 || ratio > 2 || (ratio == 0 ? selector >= 0 : owner < 0) || (candidate_source >= 0 && i > candidate_source && owner != layers[candidate_source].kv_source)) {
                throw std::invalid_argument("unsupported DeepSeek V4.1 global state mapping");
            }
            layers.push_back({ratio, owner, selector});
        }
    }

    // The primary block table addresses 1:1 storage. Pairs share a separate
    // page map and mature only on odd positions. A dangling token's KV and
    // gate, n-gram history and all window buffers use the same request slot.
    std::vector<StateGroup> groups(std::size_t slots, std::size_t pair_pages, std::size_t page_rows) const {
        std::vector<StateGroup> specs{{StateGroup::Kind::RequestSlot, slots}};
        if (std::any_of(layers.begin(), layers.end(), [](auto l) { return l.ratio == 2; })) {
            specs.push_back({StateGroup::Kind::CompletedGroups, pair_pages, page_rows, 2});
        }
        return specs;
    }

    static int32_t global_row(const RequestState &r, int ratio, std::size_t position, std::size_t page_rows) {
        if (!page_rows || (ratio != 1 && ratio != 2) || position > INT32_MAX) {
            throw std::invalid_argument("invalid DeepSeek V4.1 global address");
        }
        if (ratio == 2 && position % 2 == 0) {
            return -1;
        }
        const auto &table = ratio == 1 ? r.block_table : r.state_tables.at(pair_group);
        const auto row = position / ratio;
        const auto page = table.at(row / page_rows);
        const auto offset = row % page_rows;
        if (page < 0 || std::size_t(page) > (INT32_MAX - offset) / page_rows) {
            throw std::overflow_error("DeepSeek V4.1 global row overflow");
        }
        return int32_t(page * page_rows + offset);
    }
};
} // namespace infinilm::v2::deepseek_v41
