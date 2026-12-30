#pragma once
#include "decoder_block.hpp"
#include "scheduled_state.hpp"

namespace infinilm::v2::deepseek_v41 {

// One owner per TP rank, independent of graph shapes. Physical pages and
// slot IDs come from the scheduler. A checkpoint uses another ordinary lease
// so that its memory is bounded by those same pools, not a second allocator.
class DecoderCache {
    using T = runtime::Tensor;
    struct Cursor {
        uint64_t admission, epoch;
        size_t length;
    };
    std::vector<Cursor> cursors_;

    size_t slot(const RequestState &r) const {
        const auto &ids = r.state_tables.at(StatePlan::slot_group);
        if (ids.size() != 1 || size_t(ids.front()) >= cursors_.size()) {
            throw std::invalid_argument("missing DeepSeek window lease");
        }
        return ids.front();
    }
    static int64_t token(const RequestState &r, size_t i) {
        const auto p = r.prompt_token_ids.size();
        return i < p ? r.prompt_token_ids[i] : r.generated_token_ids.at(i - p);
    }
    static void copy(runtime::Runtime &rt, T t, size_t src, size_t dst, size_t rows) {
        if (!rows) {
            return;
        }
        const size_t n = t->size(0);
        if (rows > n || src > n - rows || dst > n - rows || src == dst) {
            throw std::invalid_argument("invalid DeepSeek state copy");
        }
        auto *base = t->data();
        size_t stride = t->nbytes() / n;
        rt.memcpyD2D(base + dst * stride, base + src * stride, rows * stride);
    }

    void check_pages(const std::vector<int32_t> &ids, size_t count, size_t total) const {
        if (ids.size() < count || std::any_of(ids.begin(), ids.begin() + count, [total](int32_t id) { return size_t(id) >= total; })) {
            throw std::invalid_argument("invalid DeepSeek page lease");
        }
    }

public:
    const StatePlan plan;
    const size_t page, pair_page, capacity;
    const GlobalCache::Shape shape;
    GlobalCache global;
    // Eager buckets on one rank run serially. Keep the large score buffer
    // outside shape-specific scratch so variations cannot strand old slabs.
    T score_workspace;
    std::vector<DecoderLayer> layers;
    std::optional<EngramState> engram;

    DecoderCache(runtime::Runtime &rt, const nlohmann::json &c, WindowLayout layout,
                 size_t full_page_size, size_t pair_page_size, GlobalCache::Shape storage,
                 std::vector<DecoderLayer> blocks, std::optional<EngramState> state)
        : cursors_(layout.slots), plan(c), page(full_page_size), pair_page(pair_page_size),
          capacity(layout.capacity), shape(storage), global(rt, plan, shape), layers(std::move(blocks)), engram(std::move(state)) {
        layout.validate();
        if (!page || !pair_page || layout.window != plan.window || shape.full_rows % page || shape.pair_rows % pair_page || layers.empty() || (engram && engram->history->size(0) != cursors_.size())) {
            throw std::invalid_argument("invalid DeepSeek decoder storage");
        }
        for (auto &l : layers) {
            const auto &spec = plan.layers.at(l.index);
            auto &a = l.attention;
            a.ring = T::empty(rt, {cursors_.size() * capacity, 1, shape.head_dim}, runtime::DataType::kBFloat16);
            if (spec.ratio == 2 && spec.kv_source == l.index) {
                a.carry = T::empty(rt, {cursors_.size(), 2, shape.head_dim}, runtime::DataType::kFloat32);
            }
            if (l.engram && !engram) {
                throw std::invalid_argument("missing Engram state");
            }
        }
    }

    size_t slots() const { return cursors_.size(); }
    void validate(const RequestState &r, size_t end) const {
        const auto &cur = cursors_.at(slot(r));
        if (r.num_computed_tokens && (cur.admission != r.admission_id || cur.epoch != r.kv_epoch || cur.length != r.num_computed_tokens)) {
            throw std::logic_error("stale or incomplete DeepSeek decoder state");
        }
        check_pages(r.block_table, (end + page - 1) / page, shape.full_rows / page);
        if (r.state_tables.size() > StatePlan::pair_group) {
            check_pages(r.state_tables[StatePlan::pair_group], (end / 2 + pair_page - 1) / pair_page, shape.pair_rows / pair_page);
        } else if (shape.pair_rows) {
            throw std::invalid_argument("missing DeepSeek pair table");
        }
    }

    // Mark stream-ordered writes, not host-visible completion. The scheduler
    // still owns num_committed_tokens and releases leases only on retirement.
    void submitted(const RequestState &r, size_t end) {
        cursors_[slot(r)] = {r.admission_id, r.kv_epoch, end};
    }

    // Use for both publishing an immutable snapshot and restoring into a
    // fresh lease. Never rewind a live ring to an arbitrary earlier prefix.
    // All ranks must submit the copy before scheduling a continuation.
    void copy_prefix(runtime::Runtime &rt, const RequestState &src, const RequestState &dst) {
        const auto n = src.num_committed_tokens;
        if (!n || n != src.num_computed_tokens || n > src.total_length() || n > dst.total_length() || dst.num_computed_tokens || dst.num_committed_tokens || src.cache_salt != dst.cache_salt || slot(src) == slot(dst)) {
            throw std::invalid_argument("invalid DeepSeek prefix boundary");
        }
        for (size_t i = 0; i < n; ++i) {
            if (token(src, i) != token(dst, i)) {
                throw std::invalid_argument("DeepSeek prefix mismatch");
            }
        }
        validate(src, n);
        validate(dst, n);
        const size_t a = slot(src), b = slot(dst);
        if (engram) {
            copy(rt, engram->history, a, b, 1);
        }
        const size_t live = std::min(n, size_t(plan.window)), start = (n - live) % capacity;
        const size_t first = std::min(live, capacity - start);
        for (const auto &l : layers) {
            const auto &attn = l.attention;
            copy(rt, attn.ring, a * capacity + start, b * capacity + start, first);
            copy(rt, attn.ring, a * capacity, b * capacity, live - first);
            const auto &spec = plan.layers[l.index];
            if (spec.kv_source != l.index) {
                continue;
            }
            const bool paired = spec.ratio == 2;
            if (paired && n % 2) {
                copy(rt, attn.carry, a, b, 1);
            }
            const auto &from = paired ? src.state_tables.at(StatePlan::pair_group) : src.block_table;
            const auto &to = paired ? dst.state_tables.at(StatePlan::pair_group) : dst.block_table;
            const size_t width = paired ? pair_page : page, rows = n / spec.ratio;
            for (size_t off = 0; off < rows; off += width) {
                size_t i = off / width, count = std::min(rows - off, width);
                copy(rt, global.packed_kv(l.index), from[i] * width, to[i] * width, count);
                copy(rt, global.packed_keys(l.index), from[i] * width, to[i] * width, count);
            }
        }
        submitted(dst, n);
    }
};
} // namespace infinilm::v2::deepseek_v41
