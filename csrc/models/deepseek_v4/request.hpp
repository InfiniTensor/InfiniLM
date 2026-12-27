#pragma once

#include <cstddef>
#include <cstdint>

// The SDK and the installed Iluvatar LibTorch may use different libstdc++
// ABIs. Only borrowed POD views cross this boundary, on the worker's stream.
namespace infinilm::models::deepseek_v4 {
enum class Storage { BF16,
                     F32,
                     I8,
                     I64 };

struct WeightView {
    void *data;
    int64_t shape[4];
    int ndim;
    Storage dtype;
};

// Opaque per-rank state allocated and freed by the same backend.
struct CacheState;
extern "C" void infinilm_dsv4_release(CacheState *state) noexcept;

using Projection = bool (*)(void *owner, void *out, void *x, void *weight,
                            void *scale, size_t rows, size_t n, size_t k) noexcept;
using Activation = bool (*)(void *owner, void *out, void *gate, void *up,
                            size_t rows, size_t cols, float limit) noexcept;
// The input is row softmax plus epsilon, not logits.
using Normalize = bool (*)(void *owner, void *out, void *input, size_t rows,
                           float eps, int64_t iterations) noexcept;
struct Request {
    const char *config;
    int device;
    int rank;
    int size;
    void *stream;
    const int64_t *tokens;
    int64_t length;
    int64_t past;
    const CacheState *previous;
    void *logits; // Only the final prompt chunk needs the vocabulary projection.
    void *partial;
    void *owner;
    bool (*lookup)(void *, const char *, WeightView *) noexcept;
    bool (*reduce)(void *) noexcept;
    Projection i4_projection;
    Projection i8_projection;
    Activation clipped_swiglu;
    Normalize sinkhorn_iterations;
};
extern "C" bool infinilm_dsv4_forward_v8(const Request *request, CacheState **next, char *error, size_t capacity) noexcept;
} // namespace infinilm::models::deepseek_v4
