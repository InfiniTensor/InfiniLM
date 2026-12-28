#include "provider.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <infiniccl/infiniccl.h>
#include <rccl/rccl.h>

namespace infinilm::v2 {
namespace {
using BF = hip_bfloat16;

// Only the first slot for a (token, owner) emits a packet. Later slots
// for the same owner will be compacted into that packet on arrival.
__global__ void plan_kernel(SparseLayout p, const int *ids, int *counts, int *slots) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.rows * p.topk) {
        return;
    }
    const int owner = ids[i] / p.local_experts;
    const int begin = i / p.topk * p.topk;
    slots[i] = -1;
    if (ids[i] < 0 || owner >= p.world) {
        atomicExch(counts + 2 * p.world, 1);
        return;
    }
    int k = 0;
    for (int j = begin; j < begin + p.topk; ++j) {
        if (ids[j] / p.local_experts == owner) {
            if (j < i) {
                return;
            }
            ++k;
        }
    }
    atomicMax(counts + p.world + owner, k);
    slots[i] = atomicAdd(counts + owner, 1);
}

__global__ void pack_kernel(SparseLayout p, const BF *x, const int *ids, const float *scores,
                            const int *counts, int *slots, int *buf) {
    const int row = blockIdx.x;
    const int i = row * p.topk + blockIdx.y;
    __shared__ int dst;
    if (!threadIdx.x) {
        int s = slots[i];
        if (s >= 0) {
            const int owner = ids[i] / p.local_experts;
            for (int peer = 0; peer < owner; ++peer) {
                s += counts[peer];
            }
            slots[i] = s;
        }
        dst = s;
    }
    __syncthreads();
    if (dst < 0) {
        return;
    }
    int *packet = buf + size_t(dst) * (p.width / 2 + 2 * p.topk);
    if (threadIdx.x == 0) {
        int n = 0;
        for (int j = row * p.topk; j < (row + 1) * p.topk; ++j) {
            if (ids[j] / p.local_experts != ids[i] / p.local_experts) {
                continue;
            }
            packet[n] = ids[j] % p.local_experts;
            packet[p.topk + n++] = __float_as_int(scores[j]);
        }
        for (; n < p.topk; ++n) {
            packet[n] = -1;
            packet[p.topk + n] = 0;
        }
    }
    for (int c = threadIdx.x; c < p.width / 2; c += blockDim.x) {
        packet[2 * p.topk + c] = reinterpret_cast<const int *>(x)[size_t(row) * (p.width / 2) + c];
    }
}

__global__ void unpack_kernel(SparseLayout p, int k, const int *buf, int *x, int *ids, float *weights) {
    int r = blockIdx.x;
    const int *packet = buf + size_t(r) * (p.width / 2 + 2 * p.topk);
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        ids[r * k + c] = packet[c];
        weights[r * k + c] = __int_as_float(packet[p.topk + c]);
    }
    for (int c = threadIdx.x; c < p.width / 2; c += blockDim.x) {
        x[size_t(r) * (p.width / 2) + c] = packet[2 * p.topk + c];
    }
}

__global__ void combine_kernel(SparseLayout p, const int *slots, const BF *ret, BF *out) {
    int r = blockIdx.x;
    for (int c = threadIdx.x; c < p.width; c += blockDim.x) {
        float value = 0;
        if (r < p.rows) {
            for (int j = 0; j < p.topk; ++j) {
                int s = slots[r * p.topk + j];
                if (s >= 0) {
                    value += float(ret[size_t(s) * p.width + c]);
                }
            }
        }
        out[size_t(r) * p.width + c] = BF(value);
    }
}

// The Hygon InfiniCCL build forwards Send/Recv to the same RCCL library.
// Group the variable splits to avoid cyclic waits. Always close the group.
int exchange(const void *src, const int *send, void *dst, const int *recv,
             size_t bytes, int world, void *comm, void *stream) {
    if (ncclGroupStart() != ncclSuccess) {
        return -1;
    }
    auto *s = static_cast<const char *>(src);
    auto *r = static_cast<char *>(dst);
    bool ok = true;
    for (int i = 0; i < world; ++i) {
        if (send[i]) {
            ok &= infinicclSend(s, bytes * send[i], infinicclUInt8, i, comm, stream) == infinicclSuccess;
            s += bytes * send[i];
        }
        if (recv[i]) {
            ok &= infinicclRecv(r, bytes * recv[i], infinicclUInt8, i, comm, stream) == infinicclSuccess;
            r += bytes * recv[i];
        }
    }
    return ncclGroupEnd() == ncclSuccess && ok ? 0 : -1;
}

const SparseProvider provider{
    [](SparseLayout p, const int *ids, int *counts, int *slots, void *s) -> int {
        auto stream = static_cast<hipStream_t>(s);
        if (hipMemsetAsync(counts, 0, (2 * p.world + 1) * sizeof(int), stream) != hipSuccess) {
            return -1;
        }
        if (p.rows) {
            plan_kernel<<<(p.rows * p.topk + 255) / 256, 256, 0, stream>>>(p, ids, counts, slots);
        }
        return hipGetLastError();
    },
    [](SparseLayout p, const void *x, const int *ids, const float *scores, const int *counts, int *slots, void *out, void *s) -> int {
        if (p.rows) {
            pack_kernel<<<dim3(p.rows, p.topk), 256, 0, static_cast<hipStream_t>(s)>>>(p, static_cast<const BF *>(x), ids, scores, counts, slots, static_cast<int *>(out));
        }
        return hipGetLastError();
    },
    exchange,
    [](SparseLayout p, int n, int k, const void *buf, void *x, int *ids, float *scores, void *s) -> int {
        unpack_kernel<<<n, 256, 0, static_cast<hipStream_t>(s)>>>(p, k, static_cast<const int *>(buf), static_cast<int *>(x), ids, scores);
        return hipGetLastError();
    },
    [](SparseLayout p, int padded, const int *slots, const void *ret, void *out, void *s) -> int {
        combine_kernel<<<padded, 256, 0, static_cast<hipStream_t>(s)>>>(p, slots, static_cast<const BF *>(ret), static_cast<BF *>(out));
        return hipGetLastError();
    }};
} // namespace
extern "C" const SparseProvider *infinilm_sparse_v1() { return &provider; }
} // namespace infinilm::v2
