#pragma once
#include <cstdlib>
#include <string_view>
namespace infinilm::moore {
inline bool private_paged_cache() {
    static const bool enabled = [] {
        const char *v = std::getenv("INFINILM_MOORE_PRIVATE_PAGED_KV");
        return v && std::string_view(v) == "1";
    }();
    return enabled;
}
inline bool fuse_qkv() {
    static const bool enabled = [] {
        const char *v = std::getenv("INFINILM_MOORE_FUSE_QKV");
        return v && std::string_view(v) == "1";
    }();
    return enabled;
}
inline bool fuse_gate_input() {
    static const bool enabled = [] {
        const char *v = std::getenv("INFINILM_MOORE_FUSE_GATE_INPUT");
        return v && std::string_view(v) == "1";
    }();
    return enabled;
}
// The direct engine reserves a fixed page table for the entire generation.
// Use ordinary BF16 pages up to this capacity, and an append-only encoding
// for longer reservations. Never change the cache format during decode.
inline constexpr size_t kPlainPages = 16;
} // namespace infinilm::moore
