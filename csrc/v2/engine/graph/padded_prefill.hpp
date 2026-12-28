#pragma once
#include "../execution_ticket.hpp"

namespace infinilm::v2 {
// Pack live rows first. At most one private row owns trailing query tokens;
// the other inactive rows have zero Q and KV lengths. No padding slot writes KV.
class PaddedPrefillInputs {
    std::vector<int64_t> ids_, positions_, slots_;
    std::vector<int32_t> past_, lengths_, offsets_, cumulative_, table_;
    std::array<std::optional<runtime::Tensor>, 8> views_;

public:
    RankTicket::Fields pack(const RankTicket::Fields &live, size_t tokens, size_t rows, size_t width, int32_t scratch_page) {
        const size_t n = live[0]->value()->numel(), r = live[3]->value()->numel();
        if (n > tokens || r > rows || (n < tokens && r == rows) || live[6]->value()->size(1) > width) {
            throw std::logic_error("ineligible padded prefill shape");
        }
        auto copy = [&](auto &dst, size_t i, size_t count, auto fill) {
            dst.assign(count, fill);
            std::memcpy(dst.data(), live[i]->value()->data(), live[i]->value()->nbytes());
        };
        copy(ids_, 0, tokens, 0);
        copy(positions_, 1, tokens, 0);
        copy(slots_, 7, tokens, -1);
        copy(past_, 2, rows, 0);
        copy(lengths_, 3, rows, 0);
        copy(offsets_, 4, rows + 1, 0);
        copy(cumulative_, 5, rows + 1, 0);
        if (r < rows) {
            const auto pad = static_cast<int32_t>(tokens - n);
            if (cumulative_[r] > INT32_MAX - pad) {
                throw std::overflow_error("padded cumulative KV length overflow");
            }
            lengths_[r] = pad;
            std::fill(offsets_.begin() + r + 1, offsets_.end(), static_cast<int32_t>(tokens));
            std::fill(cumulative_.begin() + r + 1, cumulative_.end(), cumulative_[r] + pad);
        }
        table_.assign(rows * width, scratch_page);
        auto w = live[6]->value()->size(1);
        const auto *src = reinterpret_cast<const int32_t *>(live[6]->value()->data());
        for (size_t i = 0; i < r; ++i) {
            std::copy_n(src + i * w, w, table_.begin() + i * width);
        }
        auto view = [](auto &v, runtime::Shape shape) {
            return runtime::Tensor::from_blob(v.data(), shape, sizeof(v[0]) == 8 ? runtime::DataType::kInt64 : runtime::DataType::kInt32, {runtime::Device::Type::kCpu});
        };
        views_ = {view(ids_, {1, tokens}), view(positions_, {tokens}), view(past_, {rows}), view(lengths_, {rows}), view(offsets_, {rows + 1}), view(cumulative_, {rows + 1}), view(table_, {rows, width}), view(slots_, {tokens})};
        RankTicket::Fields out{};
        for (size_t i = 0; i < 8; ++i) {
            out[i] = &views_[i];
        }
        return out;
    }
};
} // namespace infinilm::v2
