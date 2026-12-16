#include "native/cuda/nvidia/ops/add/kernel.h"
#include "native/cuda/nvidia/ops/rms_norm/kernel.h"
#include "native/cuda/nvidia/ops/reshape_and_cache_flash/kernel.h"
#include "native/cuda/nvidia/ops/silu_and_mul/kernel.h"

using namespace infini::ops;
using T = __nv_bfloat16;
constexpr auto dev = infini::rt::Device::Type::kNvidia;
extern "C" int check(T *x, T *w, T *y, T *a, T *out, T *k, T *v,
                     T *kc, T *vc, int64_t *map, int rows, int width) {
  if (width <= 0 || width % 256 || rows <= 0) return -1;
  AsrRms128<T><<<dim3(1, rows), dim3(32, 8)>>>(y, x, w, 128, 128, 1, 1.e-6f);
  SiluContiguousRows<dev, T><<<rows * width / 256, 256>>>(
      out, a, width, width / 256);
  ReshapeAndCacheFlashKernel<T, 128><<<dim3(4, rows), 128>>>(
      kc, vc, k, v, map, 128, 128, 256, 512, 512, 128, 128,
      256 * 512, 256 * 512, 128, 128, 512, 512);
  return cudaDeviceSynchronize();
}

extern "C" int bias(T *x, T *b, int rows, int width) {
  if (width <= 0 || width % 256 || rows <= 0) return -1;
  AddRowBias<dev, T><<<rows * width / 256, 256>>>(x, b, x, width / 256);
  return cudaDeviceSynchronize();
}
