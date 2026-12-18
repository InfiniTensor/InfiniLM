#include "grouped.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

// DTK 26.04.1 gfx936 grouped W16A16 assembly. The vendor Python wrapper
// caches a single process-wide HIP function. V2 has a worker per device,
// so resolve the same code object independently in each device context.
#include <cstdlib>
#include <hip/hip_ext.h>
#include <stdexcept>
#include <string>
namespace infinilm::v2 {
namespace {
constexpr char kernel_name[] = "DeepGemm_W16A16_BF16_PERCHANNEL_ASM_TN_MT256X256X64_BF16";
hipFunction_t vendor_kernel() {
    static thread_local hipFunction_t kernel = [] {
        auto dir = std::getenv("DEEPGEMM_ASM_DIR");
        if (!dir) {
            throw std::runtime_error("missing DEEPGEMM_ASM_DIR");
        }
        hipModule_t module;
        hipFunction_t f;
        auto path = std::string(dir) + "/" + kernel_name + ".co";
        if (hipModuleLoad(&module, path.c_str()) != hipSuccess || hipModuleGetFunction(&f, module, kernel_name) != hipSuccess) {
            throw std::runtime_error("cannot load grouped BF16 assembly: " + path);
        }
        return f;
    }();
    return kernel;
}

// Mode 1000 uses an indirect, device-resident matrix descriptor and a
// packed launch record. These layouts are versioned with the code object.
struct Problem {
    unsigned n, m, batches, k;
    void *out;
    const void *bias, *w, *x;
    unsigned ldd, sd, ldc, sc, ldw, sw, ldx, sx;
    float alpha, beta;
    unsigned reserved[6];
    const float *w_scale, *x_scale;
};
static_assert(2 * sizeof(Problem) == grouped_meta_floats * sizeof(float));
struct __attribute__((packed)) Launch {
    unsigned count;
    const Problem *problem;
    unsigned long long reserved;
    unsigned split, mapping;
    const int *experts;
    unsigned long long padding;
};
static_assert(sizeof(Launch) == 44);

Problem problem(void *x, const void *w, void *out, const float *ones, unsigned m, unsigned n, unsigned k) {
    return {n, m, 1, k, out, nullptr, w, x, n, m * n, n, m * n, k, n * k, k, m * k, 1.0f, 0.0f, {}, ones, ones};
}

int grouped_nt(hipFunction_t f, Problem *meta, int *indices, unsigned m, unsigned n, hipStream_t stream) {
    Launch launch{1, meta, 0, 1, 1, indices, 0};
    size_t bytes = sizeof(launch);
    void *extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &launch, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
    unsigned groups = (m / grouped_tile) * (n / grouped_tile);
    return hipExtModuleLaunchKernel(f, groups * 768, 1, 1, 768, 1, 1, 0, stream, nullptr, extra);
}
using BF = hip_bfloat16;

__global__ void histogram_kernel(const int *ids, int count, int experts, int *hist) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count && unsigned(ids[i]) < unsigned(experts)) {
        atomicAdd(hist + ids[i], 1);
    }
    return;
}

// The gathered split table already contains exact expert counts. Build both
// the block labels and scatter cursors without another host-device transfer.
__global__ void segments(SparseLayout p, const int *counts, int rank, int *cursor, int *labels) {
    const int e = blockIdx.x;
    const int header = 2 * p.world + 1;
    const int step = header + p.world * p.local_experts;
    __shared__ int first, end;
    if (threadIdx.x == 0) {
        int pos = 0;
        for (int j = 0; j <= e; ++j) {
            int n = 0;
            for (int peer = 0; peer < p.world; ++peer) {
                n += counts[peer * step + header + rank * p.local_experts + j];
            }
            if (j == e) {
                first = pos;
                cursor[e] = pos;
            }
            pos += ((n + grouped_tile - 1) / grouped_tile) * grouped_tile;
        }
        end = pos;
    }
    __syncthreads();
    for (int i = first + threadIdx.x; i < end; i += blockDim.x) {
        labels[i] = e;
    }
    return;
}

__global__ void scatter(SparseLayout p, const int *packets, int *cursor, int *inverse, int *input) {
    int row = blockIdx.x;
    const int *packet = packets + size_t(row) * (p.width / 2 + 2 * p.topk);
    extern __shared__ int offsets[];
    for (int j = threadIdx.x; j < p.topk; j += blockDim.x) {
        int e = packet[j];
        int dst = e < 0 ? -1 : atomicAdd(cursor + e, 1);
        offsets[j] = dst;
        inverse[row * p.topk + j] = dst;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < p.width / 2; i += blockDim.x) {
        int x = packet[2 * p.topk + i];
        for (int j = 0; j < p.topk && offsets[j] >= 0; ++j) {
            input[size_t(offsets[j]) * (p.width / 2) + i] = x;
        }
    }
    return;
}

__global__ void unit_scale(float *scale, int count, Problem *meta, Problem up, Problem down) {
    if (!blockIdx.x && !threadIdx.x) {
        meta[0] = up;
        meta[1] = down;
    }
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        scale[i] = 1.0f;
    }
    return;
}

__global__ void silu_mul(const BF *pairs, BF *activated, int d) {
    const size_t row = blockIdx.x;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float x = float(pairs[row * 2 * d + i]);
        float y = float(pairs[row * 2 * d + d + i]);
        activated[row * d + i] = BF(x / (1.f + expf(-x)) * y);
    }
    return;
}

__global__ void gather(SparseLayout p, const int *packets, const int *inverse, const BF *down, BF *result) {
    int row = blockIdx.x;
    const int *weight = packets + size_t(row) * (p.width / 2 + 2 * p.topk) + p.topk;
    for (int i = threadIdx.x; i < p.width; i += blockDim.x) {
        float value = 0;
        for (int j = 0; j < p.topk; ++j) {
            int src = inverse[row * p.topk + j];
            if (src < 0) {
                break;
            }
            value += float(down[size_t(src) * p.width + i]) * __int_as_float(weight[j]);
        }
        result[size_t(row) * p.width + i] = BF(value);
    }
    return;
}

int histogram(SparseLayout p, const int *ids, int *hist, void *s) {
    auto stream = static_cast<hipStream_t>(s);
    int experts = p.world * p.local_experts;
    if (hipMemsetAsync(hist, 0, experts * sizeof(int), stream) != hipSuccess) {
        return -1;
    }
    int count = p.rows * p.topk;
    if (count) {
        histogram_kernel<<<(count - 1) / 256 + 1, 256, 0, stream>>>(ids, count, experts, hist);
    }
    return hipGetLastError();
}

int forward(SparseLayout p, int rank, int received, int m, int d, const int *counts,
            const int *packets, const void *w13, const void *w2, GroupedBuffers b,
            void *result, void *s) {
    auto stream = static_cast<hipStream_t>(s);
    int h = p.width, e = p.local_experts;
    int n = max(m, e * max(2 * d, h));
    if (hipMemsetAsync(b.input, 0, size_t(m) * h * sizeof(BF), stream) != hipSuccess) {
        return -1;
    }
    auto f = vendor_kernel();
    auto meta = reinterpret_cast<Problem *>(b.ones + n);
    unit_scale<<<(n - 1) / 256 + 1, 256, 0, stream>>>(b.ones, n, meta, problem(b.input, w13, b.gate_up, b.ones, m, 2 * d, h), problem(b.activated, w2, b.input, b.ones, m, h, d));
    segments<<<e, 256, 0, stream>>>(p, counts, rank, b.cursor, b.row_expert);
    scatter<<<received, 256, p.topk * sizeof(int), stream>>>(p, packets, b.cursor, b.inverse, static_cast<int *>(b.input));
    if (hipGetLastError() != hipSuccess) {
        return -1;
    }
    if (grouped_nt(f, meta, b.row_expert, m, 2 * d, stream) != hipSuccess) {
        return -1;
    }
    silu_mul<<<m, 256, 0, stream>>>(static_cast<const BF *>(b.gate_up), static_cast<BF *>(b.activated), d);
    // The first projection has consumed the scattered rows. Reuse their space.
    if (grouped_nt(f, meta + 1, b.row_expert, m, h, stream) != hipSuccess) {
        return -1;
    }
    gather<<<received, 256, 0, stream>>>(p, packets, b.inverse, static_cast<const BF *>(b.input), static_cast<BF *>(result));
    return hipGetLastError();
}
const GroupedProvider provider{histogram, forward};
} // namespace
extern "C" const GroupedProvider *infinilm_grouped_v1() { return &provider; }
} // namespace infinilm::v2
