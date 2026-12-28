#pragma once
#include "rank_group.hpp"
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace infinilm::v2::engine::ipc {

// Private, same-host protocol between identical builds. Never serialize STL
// object representations, device addresses, or handles owned by another rank.
class Packet {
    std::vector<char> data_;
    size_t cursor_{};

public:
    template <class T>
    void put(T value) {
        static_assert(std::is_arithmetic_v<T>);
        const auto *p = reinterpret_cast<const char *>(&value);
        data_.insert(data_.end(), p, p + sizeof(T));
    }
    template <class T>
    T get() {
        static_assert(std::is_arithmetic_v<T>);
        if (data_.size() - cursor_ < sizeof(T)) {
            throw std::runtime_error("short V2 rank packet");
        }
        T v;
        std::memcpy(&v, data_.data() + cursor_, sizeof(T));
        cursor_ += sizeof(T);
        return v;
    }
    template <class T>
    void put(const std::vector<T> &v) {
        static_assert(std::is_arithmetic_v<T>);
        put(v.size());
        if (!v.empty()) {
            const auto *p = reinterpret_cast<const char *>(v.data());
            data_.insert(data_.end(), p, p + v.size() * sizeof(T));
        }
    }
    template <class T>
    std::vector<T> vector() {
        static_assert(std::is_arithmetic_v<T>);
        auto n = get<size_t>();
        if (n > (data_.size() - cursor_) / sizeof(T)) {
            throw std::runtime_error("invalid V2 rank vector size");
        }
        std::vector<T> v(n);
        if (n) {
            std::memcpy(v.data(), data_.data() + cursor_, sizeof(T) * n);
        }
        cursor_ += sizeof(T) * n;
        return v;
    }
    void finish() const {
        if (cursor_ != data_.size()) {
            throw std::runtime_error("trailing bytes in V2 rank packet");
        }
    }
    void send(int fd) const;
    static Packet receive(int fd);
};

inline Packet encode(uint64_t sequence, const StepPlan &p) {
    Packet out;
    out.put(sequence);
    out.put(p.previous.sequence);
    out.put(p.table_version);
    out.put(p.table_width);
    out.put(p.input_ids);
    out.put(p.position_ids);
    out.put(p.slot_mapping);
    out.put(p.initial_states);
    out.put(p.final_states);
    out.put(p.past_lengths);
    out.put(p.total_lengths);
    out.put(p.input_offsets);
    out.put(p.cu_seqlens);
    out.put(p.pages);
    out.put(p.source_rows);
    out.put(p.replica_tokens);
    out.put<uint8_t>(p.global_has_prefill);
    for (const auto &r : p.sampling_rows) {
        out.put(r.temperature);
        out.put(r.top_p);
        out.put(r.top_k);
        out.put(r.uniform);
        out.put(r.top_logprobs);
        out.put<uint8_t>(r.sampling_mask);
    }
    return out;
}

inline StepPlan decode(Packet &in, uint64_t sequence) {
    StepPlan p;
    p.asynchronous = true;
    p.previous.sequence = in.get<uint64_t>();
    p.table_version = in.get<uint64_t>();
    p.table_width = in.get<size_t>();
    p.input_ids = in.vector<int64_t>();
    p.position_ids = in.vector<int64_t>();
    p.slot_mapping = in.vector<int64_t>();
    p.initial_states = in.vector<int32_t>();
    p.final_states = in.vector<int32_t>();
    p.past_lengths = in.vector<int32_t>();
    p.total_lengths = in.vector<int32_t>();
    p.input_offsets = in.vector<int32_t>();
    p.cu_seqlens = in.vector<int32_t>();
    p.pages = in.vector<int32_t>();
    p.source_rows = in.vector<size_t>();
    p.replica_tokens = in.vector<size_t>();
    p.global_has_prefill = in.get<uint8_t>() != 0;
    const size_t rows = p.total_lengths.size(), tokens = p.input_ids.size();
    if (p.previous.sequence != (p.source_rows.empty() ? 0 : sequence - 1) || (!p.source_rows.empty() && sequence == 1)
        || p.source_rows.size() > rows || rows > tokens || p.position_ids.size() != tokens || p.slot_mapping.size() != tokens
        || p.past_lengths.size() != rows || (rows && (p.input_offsets.size() != rows + 1 || p.cu_seqlens.size() != rows + 1 || p.input_offsets.front() != 0 || static_cast<size_t>(p.input_offsets.back()) != tokens))) {
        throw std::logic_error("invalid V2 rank step");
    }
    p.sampling_rows.reserve(rows);
    for (size_t i = 0; i < rows; ++i) {
        auto temperature = in.get<float>();
        auto top_p = in.get<float>();
        auto top_k = in.get<int>();
        p.sampling_rows.push_back({temperature, top_p, top_k, in.get<float>(), in.get<int>(), bool(in.get<uint8_t>())});
    }
    in.finish();
    return p;
}
} // namespace infinilm::v2::engine::ipc
