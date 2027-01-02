#pragma once

#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

namespace infinilm::layers::attention::backends {

// Transformers' SDPA path is not plain `at::scaled_dot_product_attention` on
// MetaX: the vendor PyTorch build overrides
// `torch.nn.functional.scaled_dot_product_attention` in Python and routes 4-D
// BF16 calls with `head_dim <= 256` and `enable_gqa == False` to
// `flash_attn_func`, i.e. the FlashAttention 2 kernel in `libmcFlashAttn`.
// Every other shape falls back to the math implementation inside ATen.
//
// Reproducing the greedy reference bit-for-bit therefore requires the same
// split: attention that the reference sends to FlashAttention must be computed
// by that kernel too.  This wrapper mirrors the predicate and the call the
// reference makes; when it is unavailable or not applicable the caller keeps
// using `ScaledDotProductAttention`, which matches ATen's math path.
class MetaXFlashAttention {
public:
    // True when the reference SDPA wrapper would select `flash_attn_func` for
    // this call and the vendor kernel can be loaded.
    static bool applicable(const infinilm::runtime::Runtime &runtime,
                           const infinilm::runtime::Tensor &query,      // [B, H, S, D]
                           const infinilm::runtime::Tensor &key,        // [B, H, T, D]
                           const infinilm::runtime::Tensor &value,      // [B, H, T, D]
                           const infinilm::runtime::Tensor &attn_mask); // [S, T] additive

    // Runs the vendor kernel.  Returns false, leaving `out` untouched, when the
    // kernel is unavailable or reports a failure so callers can fall back.
    static bool forward(infinilm::runtime::Runtime &runtime,
                        const infinilm::runtime::Tensor &query,
                        const infinilm::runtime::Tensor &key,
                        const infinilm::runtime::Tensor &value,
                        const infinilm::runtime::Tensor &attn_mask,
                        const infinilm::runtime::Tensor &out,
                        float scale);
};

} // namespace infinilm::layers::attention::backends
