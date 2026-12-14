#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace {

constexpr int kMaxElems = 16384;
constexpr int kSlots = 4;

struct P2pPair {
    int dev[2];
    __nv_bfloat16 *buf[2][kSlots];
    uint32_t *flag[2][kSlots];
    uint32_t *step[2];
};

struct P2pEntry {
    P2pPair *pair;
    int rank;
};

std::mutex g_mu;
std::unordered_map<const void *, P2pEntry> g_comm_map;

__global__ void p2p_allreduce_bf16_kernel(
    const __nv_bfloat16 *__restrict__ src,
    __nv_bfloat16 *__restrict__ dst,
    int n,
    __nv_bfloat16 *const *__restrict__ peer_bufs,
    uint32_t *const *__restrict__ peer_flags,
    __nv_bfloat16 *const *__restrict__ local_bufs,
    uint32_t *const *__restrict__ local_flags,
    uint32_t *__restrict__ step_ptr) {
    __shared__ uint32_t s_step;
    if (threadIdx.x == 0) {
        s_step = *step_ptr + 1;
        *step_ptr = s_step;
    }
    __syncthreads();
    const uint32_t step = s_step;
    const uint32_t slot = step & (kSlots - 1);

    __nv_bfloat16 *p_buf = peer_bufs[slot];
    uint32_t *p_flag = peer_flags[slot];
    const __nv_bfloat16 *l_buf = local_bufs[slot];
    volatile uint32_t *l_flag = local_flags[slot];

    const int n_vec = n >> 3;
    const uint4 *src_v = reinterpret_cast<const uint4 *>(src);
    uint4 *pbuf_v = reinterpret_cast<uint4 *>(p_buf);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        pbuf_v[i] = src_v[i];
    }
    for (int i = (n_vec << 3) + threadIdx.x; i < n; i += blockDim.x) {
        p_buf[i] = src[i];
    }

    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p_flag), "r"(step) : "memory");
        uint32_t seen = 0;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(seen) : "l"(l_flag) : "memory");
        } while (seen < step);
    }
    __syncthreads();

    const uint4 *lbuf_v = reinterpret_cast<const uint4 *>(l_buf);
    uint4 *dst_v = reinterpret_cast<uint4 *>(dst);
    for (int i = threadIdx.x; i < n_vec; i += blockDim.x) {
        uint4 a = src_v[i];
        uint4 b = lbuf_v[i];
        __nv_bfloat162 *a2 = reinterpret_cast<__nv_bfloat162 *>(&a);
        __nv_bfloat162 *b2 = reinterpret_cast<__nv_bfloat162 *>(&b);
        a2[0] = __hadd2(a2[0], b2[0]);
        a2[1] = __hadd2(a2[1], b2[1]);
        a2[2] = __hadd2(a2[2], b2[2]);
        a2[3] = __hadd2(a2[3], b2[3]);
        dst_v[i] = a;
    }
    for (int i = (n_vec << 3) + threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = __hadd(src[i], l_buf[i]);
    }
}

struct P2pDevicePtrs {
    __nv_bfloat16 **peer_bufs;
    uint32_t **peer_flags;
    __nv_bfloat16 **local_bufs;
    uint32_t **local_flags;
    uint32_t *step_ptr;
};

struct P2pPairFull {
    int dev[2];
    __nv_bfloat16 *buf[2][kSlots];
    uint32_t *flag[2][kSlots];
    uint32_t *step[2];
    P2pDevicePtrs dptrs[2];
    int refcount;
};

std::unordered_map<const void *, std::pair<P2pPairFull *, int>> g_map;

} // namespace

extern "C" {

int infinilm_p2p_ar_register_pair(const void *comm0, int dev0,
                                  const void *comm1, int dev1) {
    if (dev0 == dev1 || !comm0 || !comm1) {
        return 0;
    }
    int can01 = 0, can10 = 0;
    if (cudaDeviceCanAccessPeer(&can01, dev0, dev1) != cudaSuccess || !can01) {
        return 0;
    }
    if (cudaDeviceCanAccessPeer(&can10, dev1, dev0) != cudaSuccess || !can10) {
        return 0;
    }

    int prev_dev = 0;
    cudaGetDevice(&prev_dev);

    auto *pair = new P2pPairFull{};
    pair->dev[0] = dev0;
    pair->dev[1] = dev1;
    pair->refcount = 2;

    for (int r = 0; r < 2; ++r) {
        cudaSetDevice(pair->dev[r]);
        cudaError_t e = cudaDeviceEnablePeerAccess(pair->dev[1 - r], 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
            cudaSetDevice(prev_dev);
            delete pair;
            return 0;
        }
        cudaGetLastError();
        cudaMalloc(&pair->step[r], sizeof(uint32_t));
        cudaMemset(pair->step[r], 0, sizeof(uint32_t));
        for (int s = 0; s < kSlots; ++s) {
            cudaMalloc(&pair->buf[r][s], kMaxElems * sizeof(__nv_bfloat16));
            cudaMalloc(&pair->flag[r][s], sizeof(uint32_t));
            cudaMemset(pair->flag[r][s], 0, sizeof(uint32_t));
        }
    }

    for (int r = 0; r < 2; ++r) {
        int p = 1 - r;
        cudaSetDevice(pair->dev[r]);
        cudaMalloc(&pair->dptrs[r].peer_bufs, kSlots * sizeof(__nv_bfloat16 *));
        cudaMalloc(&pair->dptrs[r].peer_flags, kSlots * sizeof(uint32_t *));
        cudaMalloc(&pair->dptrs[r].local_bufs, kSlots * sizeof(__nv_bfloat16 *));
        cudaMalloc(&pair->dptrs[r].local_flags, kSlots * sizeof(uint32_t *));
        cudaMemcpy(pair->dptrs[r].peer_bufs, pair->buf[p], kSlots * sizeof(__nv_bfloat16 *), cudaMemcpyHostToDevice);
        cudaMemcpy(pair->dptrs[r].peer_flags, pair->flag[p], kSlots * sizeof(uint32_t *), cudaMemcpyHostToDevice);
        cudaMemcpy(pair->dptrs[r].local_bufs, pair->buf[r], kSlots * sizeof(__nv_bfloat16 *), cudaMemcpyHostToDevice);
        cudaMemcpy(pair->dptrs[r].local_flags, pair->flag[r], kSlots * sizeof(uint32_t *), cudaMemcpyHostToDevice);
        pair->dptrs[r].step_ptr = pair->step[r];
    }

    cudaSetDevice(prev_dev);

    std::lock_guard<std::mutex> lock(g_mu);
    g_map[comm0] = {pair, 0};
    g_map[comm1] = {pair, 1};
    return 1;
}

void infinilm_p2p_ar_unregister(const void *comm) {
    P2pPairFull *to_free = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        auto it = g_map.find(comm);
        if (it == g_map.end()) {
            return;
        }
        P2pPairFull *pair = it->second.first;
        g_map.erase(it);
        if (--pair->refcount == 0) {
            to_free = pair;
        }
    }
    if (to_free) {
        int prev_dev = 0;
        cudaGetDevice(&prev_dev);
        for (int r = 0; r < 2; ++r) {
            cudaSetDevice(to_free->dev[r]);
            cudaFree(to_free->dptrs[r].peer_bufs);
            cudaFree(to_free->dptrs[r].peer_flags);
            cudaFree(to_free->dptrs[r].local_bufs);
            cudaFree(to_free->dptrs[r].local_flags);
            cudaFree(to_free->step[r]);
            for (int s = 0; s < kSlots; ++s) {
                cudaFree(to_free->buf[r][s]);
                cudaFree(to_free->flag[r][s]);
            }
        }
        cudaSetDevice(prev_dev);
        delete to_free;
    }
}

int infinilm_p2p_ar_lookup(const void *comm, void **out_pair, int *out_rank) {
    std::lock_guard<std::mutex> lock(g_mu);
    auto it = g_map.find(comm);
    if (it == g_map.end()) {
        return 0;
    }
    *out_pair = it->second.first;
    *out_rank = it->second.second;
    return 1;
}

int infinilm_p2p_ar_launch_bf16(void *pair_ptr, int rank,
                                const void *src, void *dst,
                                size_t count, void *stream) {
    if (count == 0 || count > static_cast<size_t>(kMaxElems)) {
        return -1;
    }
    auto *pair = static_cast<P2pPairFull *>(pair_ptr);
    const auto &dp = pair->dptrs[rank];
    p2p_allreduce_bf16_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(src),
        static_cast<__nv_bfloat16 *>(dst),
        static_cast<int>(count),
        dp.peer_bufs, dp.peer_flags,
        dp.local_bufs, dp.local_flags,
        dp.step_ptr);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

} // extern "C"
