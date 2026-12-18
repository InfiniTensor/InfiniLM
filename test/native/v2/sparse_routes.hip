// Single-device route oracle. Multi-rank communication is exercised by dp_ep_parity.py.
#include "v2/engine/sparse/provider.hpp"
#ifdef NDEBUG
#error "This routing test must be compiled with assertions enabled"
#endif
#include <cassert>
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <iostream>
#include <vector>

extern "C" const infinilm::v2::SparseProvider *infinilm_sparse_v1();

template <class T>
struct Buffer {
    T *ptr{};
    std::vector<T> data;
    explicit Buffer(int n) : data(n) { assert(hipMalloc(&ptr, n * sizeof(T)) == hipSuccess); }
    ~Buffer() { assert(hipFree(ptr) == hipSuccess); }
    void put() { assert(hipMemcpy(ptr, data.data(), data.size() * sizeof(T), hipMemcpyHostToDevice) == hipSuccess); }
    void get() { assert(hipMemcpy(data.data(), ptr, data.size() * sizeof(T), hipMemcpyDeviceToHost) == hipSuccess); }
};

int main() {
    using BF = hip_bfloat16;
    auto &ops = *infinilm_sparse_v1();
    // Three rows, four peers, local expert IDs 0..3. Peer 3 has no work.
    constexpr int h = 520;
    infinilm::v2::SparseLayout shape{3, h, 4, 4, 4};
    Buffer<int> ids(12), counts(9), slots(12), packets(12 * (h / 2 + 8)), unpacked(48);
    Buffer<float> weights(12), scores(48);
    Buffer<BF> x(3 * h), received(12 * h), out(4 * h);
    ids.data = {0, 5, 2, 9, 7, 6, 5, 4, 8, 11, 2, 3};
    for (int i = 0; i < 12; ++i) {
        weights.data[i] = 0.0625f * (1 + i);
    }
    for (int i = 0; i < 3 * h; ++i) {
        x.data[i] = BF(float(1 + i / h + i % 23));
    }
    ids.put();
    weights.put();
    x.put();
    assert(!ops.plan(shape, ids.ptr, counts.ptr, slots.ptr, nullptr));
    counts.get();
    assert((counts.data == std::vector<int>{2, 2, 2, 0, 2, 4, 2, 0, 0}));
    assert(!ops.pack(shape, x.ptr, ids.ptr, weights.ptr, counts.ptr, slots.ptr, packets.ptr, nullptr));
    assert(!ops.unpack(shape, 6, 4, packets.ptr, received.ptr, unpacked.ptr, scores.ptr, nullptr));
    slots.get();
    received.get();
    unpacked.get();
    scores.get();
    std::vector<int> seen(6);
    for (int r = 0; r < 3; ++r) {
        for (int j = 0; j < 4; ++j) {
            int row = slots.data[4 * r + j];
            if (row < 0) {
                continue;
            }
            assert(row < 6 && ++seen[row] == 1);
            int owner = ids.data[4 * r + j] / 4;
            assert(row / 2 == owner);
            int slot = 0;
            for (int t = 4 * r; t < 4 * r + 4; ++t) {
                if (ids.data[t] / 4 != owner) {
                    continue;
                }
                assert(unpacked.data[4 * row + slot] == ids.data[t] % 4);
                assert(scores.data[4 * row + slot] == weights.data[t]);
                ++slot;
            }
            for (; slot < 4; ++slot) {
                assert(unpacked.data[4 * row + slot] == -1 && scores.data[4 * row + slot] == 0);
            }
            for (int c = 0; c < h; ++c) {
                assert(float(received.data[row * h + c]) == float(x.data[r * h + c]));
            }
        }
    }
    for (int count : seen) {
        assert(count == 1);
    }
    // Identity expert per destination tests deduplication and inverse indices.
    assert(!ops.combine(shape, 4, slots.ptr, received.ptr, out.ptr, nullptr));
    out.get();
    for (int i = 0; i < 4 * h; ++i) {
        float expected = i < 3 * h ? float(x.data[i]) * (i < h ? 3 : i < 2 * h ? 1
                                                                               : 2)
                                   : 0;
        assert(float(out.data[i]) == expected);
    }
    ids.data[4] = 16;
    ids.put();
    assert(!ops.plan(shape, ids.ptr, counts.ptr, slots.ptr, nullptr));
    counts.get();
    assert(counts.data.back());
    shape.rows = 0;
    assert(!ops.plan(shape, nullptr, counts.ptr, slots.ptr, nullptr));
    counts.get();
    for (auto value : counts.data) {
        assert(!value);
    }
    std::cout << "SPARSE_ROUTES_OK\n";
}
