#include "static_attn.hpp"
#include "../../../execution/paged_cache_checks.hpp"
#include "../../../execution/submit.hpp"
#include "../../../utils.hpp"
#include "../attention_checks.hpp"
#include "attention_layer.hpp"
#include "metax_flash_attn.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <base/flash_attn_varlen_func.h>
#include <base/gemm.h>
#include <base/reshape_and_cache_flash.h>
#include <base/scaled_dot_product_attention.h>
#include <cstring>
#include <dlfcn.h>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::layers::attention::backends {
namespace {

size_t sequence_length_from_metadata(
    infinilm::runtime::Runtime &runtime,
    const std::optional<size_t> &snapshot,
    const std::optional<infinilm::runtime::Tensor> &lengths) {
    if (snapshot.has_value()) {
        return snapshot.value();
    }

    ASSERT(lengths.has_value());
    const auto &tensor = lengths.value();
    if (tensor->dtype() != infinilm::runtime::DataType::kInt32 || tensor->numel() == 0) {
        throw std::invalid_argument("Static Attention requires nonempty int32 sequence lengths");
    }
    int32_t length = 0;
    if (tensor->device().type() == infinilm::runtime::Device::Type::kCpu) {
        std::memcpy(&length, tensor->data(), sizeof(length));
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(&length, tensor->data(), sizeof(length));
    } else {
        throw std::invalid_argument("Static Attention sequence lengths belong to another device");
    }
    if (length < 0) {
        throw std::invalid_argument("Static Attention sequence lengths must be nonnegative");
    }
    return static_cast<size_t>(length);
}

using CudaMemcpy2DAsyncFn = int (*)(void *, size_t, const void *, size_t, size_t, size_t, int, void *);

CudaMemcpy2DAsyncFn cuda_memcpy2d_async() {
    static CudaMemcpy2DAsyncFn fn = []() {
        void *symbol = dlsym(RTLD_DEFAULT, "cudaMemcpy2DAsync");
        if (symbol == nullptr) {
            void *handle = dlopen("libcudart.so.12", RTLD_LAZY | RTLD_GLOBAL);
            if (handle != nullptr) {
                symbol = dlsym(handle, "cudaMemcpy2DAsync");
            }
        }
        return reinterpret_cast<CudaMemcpy2DAsyncFn>(symbol);
    }();
    return fn;
}

CudaMemcpy2DAsyncFn mars_memcpy2d_async() {
    static CudaMemcpy2DAsyncFn fn = []() {
        void *symbol = dlsym(RTLD_DEFAULT, "hcMemcpy2DAsync");
        if (symbol == nullptr) {
            void *handle = dlopen("libhcruntime.so", RTLD_LAZY | RTLD_GLOBAL);
            if (handle != nullptr) {
                symbol = dlsym(handle, "hcMemcpy2DAsync");
            }
        }
        return reinterpret_cast<CudaMemcpy2DAsyncFn>(symbol);
    }();
    return fn;
}

} // namespace

StaticAttentionImpl::StaticAttentionImpl(size_t num_heads,
                                         size_t head_size,
                                         float scale,
                                         size_t num_kv_heads,
                                         size_t layer_idx,
                                         infinilm::quantization::KVQuantAlgo kv_quant_scheme)
    : num_heads_(num_heads),
      head_size_(head_size),
      scale_(scale),
      num_kv_heads_(num_kv_heads),
      layer_idx_(layer_idx),
      head_dim_(head_size), kv_quant_scheme_(kv_quant_scheme) {}

infinilm::runtime::Tensor StaticAttentionImpl::forward(const AttentionLayer &layer,
                                                       infinilm::runtime::Tensor &q_rope,
                                                       infinilm::runtime::Tensor &k_reshaped,
                                                       infinilm::runtime::Tensor &v_reshaped,
                                                       infinilm::runtime::Tensor &kv_cache,
                                                       const infinilm::global_state::AttentionMetadata &attn_metadata,
                                                       infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (runtime.device() != q_rope->device() || runtime.device() != kv_cache->device()) {
        throw std::invalid_argument("Static Attention Runtime and tensor devices differ");
    }

    auto k_scale = layer.get_k_scale();
    auto v_scale = layer.get_v_scale();
    if (infinilm::quantization::KVQuantAlgo::NONE != this->kv_quant_scheme_) {
        infinilm::KVQuantUtils::quantize(
            runtime, k_reshaped, v_reshaped,
            this->kv_quant_scheme_,
            k_scale,
            v_scale);
    }

    auto q_reshaped = q_rope->permute({0, 2, 1, 3});     // [bs, n_q_head, seq_len, head_dim]
    auto k_permuted = k_reshaped->permute({0, 2, 1, 3}); // [bs, n_kv_head, seq_len, head_dim]
    auto v_permuted = v_reshaped->permute({0, 2, 1, 3}); // [bs, n_kv_head, seq_len, head_dim]

    //  Prepare Attn
    auto shape = q_reshaped->shape();
    size_t batch_size = shape[0];
    size_t seq_len = shape[2];
    size_t value_head_dim = v_reshaped->size(3);

    const auto &prefill = attn_metadata.static_prefill_host;
    const auto &window_size = layer.window_size();
    const bool finite_window = window_size[0] >= 0;
    bool varlen_candidate = finite_window;
    varlen_candidate = varlen_candidate || (prefill && seq_len > 1 && kv_quant_scheme_ == infinilm::quantization::KVQuantAlgo::NONE && (q_rope->dtype() == infinilm::runtime::DataType::kFloat16 || q_rope->dtype() == infinilm::runtime::DataType::kBFloat16));
    varlen_candidate = varlen_candidate && !attn_metadata.diffusion_preview;
    const bool visual_bidir = attn_metadata.bidirectional_visual_ranges
                           && !attn_metadata.bidirectional_visual_ranges->empty();
    if (visual_bidir || !layer.fuse_static_prefill() || layer.use_reference_sdpa()) {
        varlen_candidate = false;
    }
    if (finite_window && seq_len > 1 && !prefill) {
        throw std::invalid_argument("Static finite window requires validated prefill row/past/total metadata");
    }
    if (prefill) {
        if (seq_len <= 1 || batch_size != prefill->batch_size
            || seq_len != prefill->query_length
            || kv_cache->ndim() != 5 || kv_cache->size(1) != prefill->cache_capacity
            || kv_cache->size(3) != prefill->page_size
            || prefill->physical_row >= prefill->cache_capacity
            || (batch_size != 1 && batch_size != prefill->cache_capacity)
            || prefill->past > prefill->page_size
            || seq_len > prefill->page_size - prefill->past
            || prefill->total != prefill->past + seq_len
            || (batch_size != 1 && prefill->physical_row != 0)
            || !attn_metadata.first_past_sequence_length
            || !attn_metadata.first_total_sequence_length
            || *attn_metadata.first_past_sequence_length != prefill->past
            || *attn_metadata.first_total_sequence_length != prefill->total) {
            throw std::invalid_argument("Static prefill host description does not match query or cache");
        }
    } else if (seq_len > 1 && batch_size == 1 && kv_cache->size(1) > 1) {
        throw std::invalid_argument("Static prefill into a larger cache requires a validated physical row");
    }

    if (seq_len == 1) {
        if ((!layer.use_reference_sdpa()
             || runtime.device().type() == infinilm::runtime::Device::Type::kNvidia)
            && kv_quant_scheme_ == infinilm::quantization::KVQuantAlgo::NONE
            && use_cache_decode_(q_reshaped, k_permuted, v_permuted, kv_cache, attn_metadata, runtime, window_size)) {
            return forward_decode_(q_reshaped, k_permuted, v_permuted, kv_cache, attn_metadata, runtime, window_size);
        }
        if (attn_metadata.static_decode_recordable) {
            *attn_metadata.static_decode_recordable = false;
        }
        const auto &host = attn_metadata.static_decode_host;
        if (batch_size != kv_cache->size(1)
            || (host && (!host->identity_rows || !host->uniform_lengths))) {
            throw std::invalid_argument(
                "Static generic decode cannot ignore physical rows or nonuniform lengths");
        }
    }
    if (runtime.isGraphRecording()) {
        throw std::runtime_error("Static Attention has no prepared cache decode path for recording");
    }

    const size_t cache_pos = sequence_length_from_metadata(
        runtime,
        attn_metadata.first_past_sequence_length,
        attn_metadata.past_sequence_lengths);
    const size_t total_seq_len = sequence_length_from_metadata(
        runtime,
        attn_metadata.first_total_sequence_length,
        attn_metadata.total_sequence_lengths);
    if (varlen_candidate && (batch_size == 0 || total_seq_len == 0 || seq_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / batch_size || total_seq_len > static_cast<size_t>(std::numeric_limits<int32_t>::max()) / batch_size)) {
        throw std::invalid_argument("Static finite window cumulative lengths exceed int32");
    }

    // update static kv cache
    // k_total:  [bs, n_kv_head, max_seq_len, head_dim]
    // v_total : [bs, n_kv_head, max_seq_len, head_dim]
    auto cache_for_update = prefill && batch_size == 1
                              ? kv_cache->narrow({{1, prefill->physical_row, 1}})
                              : kv_cache;
    auto [k_total, v_total] = do_kv_cache_update(
        layer, k_permuted, v_permuted, cache_for_update, cache_pos, runtime);

    if (infinilm::quantization::KVQuantAlgo::NONE != this->kv_quant_scheme_) {
        infinilm::KVQuantUtils::dequantize(
            runtime, k_total, v_total,
            this->kv_quant_scheme_,
            k_scale,
            v_scale,
            q_reshaped);
    }

    k_total = k_total->narrow({{2, 0, total_seq_len}}); // [bs, n_kv_head, total_seq_len, head_dim]
    v_total = v_total->narrow({{2, 0, total_seq_len}}); // [bs, n_kv_head, total_seq_len, head_dim]

    if (layer.use_reference_sdpa()) {
        // HF uses an explicit mask and expands KV heads for Gemma4 Unified.
        // The text-only mask is also explicit when vision attention is enabled.
        std::optional<infinilm::runtime::Tensor> mask;
        const auto device_type = runtime.device().type();
        const bool fast_decode_mask = (device_type == infinilm::runtime::Device::Type::kNvidia
                                       || device_type == infinilm::runtime::Device::Type::kMars
                                       || device_type == infinilm::runtime::Device::Type::kMetax)
                                   && seq_len == 1 && batch_size == 1 && cache_pos + 1 == total_seq_len
                                   && !visual_bidir;
        size_t attn_total_seq_len = total_seq_len;
        if (fast_decode_mask && finite_window) {
            // A single decode query at the end of the prefix can only attend
            // to the last `window_left + 1` cached keys; drop the masked-out
            // prefix instead of carrying it through expansion and attention.
            const size_t window_span = static_cast<size_t>(window_size[0]) + 1;
            if (attn_total_seq_len > window_span) {
                const size_t start = attn_total_seq_len - window_span;
                k_total = k_total->narrow({{2, start, window_span}});
                v_total = v_total->narrow({{2, start, window_span}});
                attn_total_seq_len = window_span;
            }
        }
        if (fast_decode_mask && device_type == infinilm::runtime::Device::Type::kMars) {
            // Native GQA single-token decode on Mars: every remaining cached
            // key in [0, attn_total_seq_len) is unmasked, so compute
            // Gemm(Q, K^T) -> Softmax -> Gemm(P, V) directly on the strided
            // KV cache without mask fill, KV-head expansion, or ATen dispatch.
            const size_t ngroup = num_heads_ / num_kv_heads_;
            auto Q = (q_rope->is_contiguous() ? q_rope : q_rope->contiguous(runtime))
                         ->view({num_kv_heads_, ngroup, head_dim_});
            auto K_T = k_total->squeeze(0)->permute({0, 2, 1});
            auto V = v_total->squeeze(0);
            auto scores = infinilm::runtime::Tensor::empty(
                runtime, {num_kv_heads_, ngroup, attn_total_seq_len}, q_rope->dtype());
            const auto selected = infini::ops::Gemm::DefaultConfig(device_type);
            infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
            gemm_config.set_implementation_index(selected.implementation_index());
            constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
            infinilm::execution::submit<infini::ops::Gemm>(
                runtime, policy, gemm_config, Q, K_T,
                std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{scale_},
                std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, scores);
            INFINILM_TRACE_OP(Gemm, scores);
            infinilm::execution::submit<infini::ops::Softmax>(
                runtime, policy, infini::ops::Softmax::DefaultConfig(device_type),
                scores, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores);
            INFINILM_TRACE_OP(CausalSoftmax, scores);
            auto out = infinilm::runtime::Tensor::empty(
                runtime, {num_kv_heads_, ngroup, value_head_dim}, q_rope->dtype());
            infinilm::execution::submit<infini::ops::Gemm>(
                runtime, policy, gemm_config, scores, V,
                std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
                std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
            INFINILM_TRACE_OP(Gemm, out);
            return out->view({batch_size, seq_len, num_heads_ * value_head_dim});
        }
        if (fast_decode_mask) {
            // Same values as the general Fill/Triu/(Fill/Tril/Add) sequence,
            // but with at most two kernels for single-token decode.
            auto additive = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, attn_total_seq_len}, q_reshaped->dtype());
            const auto device = runtime.device().type();
            constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, policy, infini::ops::Fill::DefaultConfig(device),
                additive, 0.0, additive);
            if (finite_window) {
                const size_t window_span = static_cast<size_t>(window_size[0]) + 1;
                if (attn_total_seq_len > window_span) {
                    auto old_columns = additive->narrow({{1, 0, attn_total_seq_len - window_span}});
                    infinilm::execution::submit<infini::ops::Fill>(
                        runtime, policy, infini::ops::Fill::DefaultConfig(device),
                        old_columns, -std::numeric_limits<double>::infinity(), old_columns);
                }
            }
            mask = additive;
        } else {
            {
                auto additive = infinilm::runtime::Tensor::empty(
                    runtime, {seq_len, attn_total_seq_len}, q_reshaped->dtype());
                const auto device = runtime.device().type();
                constexpr auto policy = infinilm::execution::RecordingPolicy::DeviceOnly;
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, policy, infini::ops::Fill::DefaultConfig(device),
                    additive, -std::numeric_limits<double>::infinity(), additive);
                infinilm::execution::submit<infini::ops::Triu>(
                    runtime, policy, infini::ops::Triu::DefaultConfig(device),
                    additive, static_cast<int64_t>(cache_pos) + 1, additive);
                if (finite_window) {
                    auto band = infinilm::runtime::Tensor::empty(
                        runtime, {seq_len, attn_total_seq_len}, q_reshaped->dtype());
                    infinilm::execution::submit<infini::ops::Fill>(
                        runtime, policy, infini::ops::Fill::DefaultConfig(device),
                        band, -std::numeric_limits<double>::infinity(), band);
                    infinilm::execution::submit<infini::ops::Tril>(
                        runtime, policy, infini::ops::Tril::DefaultConfig(device),
                        band, static_cast<int64_t>(cache_pos) - window_size[0] - 1, band);
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, policy, infini::ops::Add::DefaultConfig(device),
                        additive, band, additive);
                }
                if (visual_bidir) {
                    const auto &ranges = *attn_metadata.bidirectional_visual_ranges;
                    if (batch_size != 1 || cache_pos != 0 || ranges.size() % 2 != 0) {
                        throw std::invalid_argument("visual bidirectional attention requires an uncached single prefill");
                    }
                    for (size_t i = 0; i < ranges.size(); i += 2) {
                        const size_t start = ranges[i], end = ranges[i + 1];
                        if (start > end || end > seq_len) {
                            throw std::invalid_argument("invalid visual attention range");
                        }
                        auto block = additive->narrow({{0, start, end - start}, {1, start, end - start}});
                        infinilm::execution::submit<infini::ops::Fill>(
                            runtime, policy, infini::ops::Fill::DefaultConfig(device),
                            block, 0.0, block);
                    }
                }
                mask = additive;
            }
        }
        auto expand_kv = [&](const infinilm::runtime::Tensor &tensor) {
            const size_t groups = num_heads_ / num_kv_heads_;
            if (groups == 1) {
                return tensor;
            }
            const auto &strides = tensor->strides();
            const size_t head_dim = tensor->size(3);
            const bool fast_kv_d2d = (device_type == infinilm::runtime::Device::Type::kNvidia
                                      || device_type == infinilm::runtime::Device::Type::kMars
                                      || device_type == infinilm::runtime::Device::Type::kMetax)
                                  && strides[2] == static_cast<infinilm::runtime::Stride>(head_dim)
                                  && strides[3] == 1;
            if (fast_kv_d2d) {
                // Fast exact KV-head expansion: replicate each contiguous
                // cache-head slice into the repeated contiguous layout with
                // async D2D copies instead of the scalar strided CopyKernel.
                // The resulting buffer is bit-identical to
                // expanded->contiguous(runtime).
                auto expanded = infinilm::runtime::Tensor::empty(
                    runtime, {batch_size, num_heads_, attn_total_seq_len, head_dim}, tensor->dtype());
                const size_t elem_bytes = tensor->element_size();
                const size_t head_bytes = attn_total_seq_len * head_dim * elem_bytes;
                const auto *src = static_cast<const std::byte *>(tensor->data());
                auto *dst = static_cast<std::byte *>(expanded->data());
                const size_t src_head_pitch = static_cast<size_t>(strides[1]) * elem_bytes;
                const size_t src_batch_pitch = static_cast<size_t>(strides[0]) * elem_bytes;
                const auto memcpy2d = device_type == infinilm::runtime::Device::Type::kNvidia
                                        ? cuda_memcpy2d_async()
                                        : (device_type == infinilm::runtime::Device::Type::kMars
                                               ? mars_memcpy2d_async()
                                               : nullptr);
                if (num_kv_heads_ == 1 && groups > 1) {
                    // One source head repeated `groups` times: fill the first
                    // slot then double the filled region in log2(groups) copies.
                    for (size_t b = 0; b < batch_size; ++b) {
                        const auto *src_b = src + b * src_batch_pitch;
                        auto *dst_b = dst + b * num_heads_ * head_bytes;
                        runtime.memcpyD2D(dst_b, src_b, head_bytes, true);
                        size_t filled = 1;
                        while (filled < groups) {
                            const size_t copy_groups = std::min(filled, groups - filled);
                            runtime.memcpyD2D(
                                dst_b + filled * head_bytes, dst_b, copy_groups * head_bytes, true);
                            filled += copy_groups;
                        }
                    }
                } else if (memcpy2d != nullptr) {
                    // Copy every kv head to one group slot across all kv heads
                    // in a single 2D copy per group (instead of one per head).
                    const size_t dst_head_pitch = groups * head_bytes;
                    constexpr int kCudaMemcpyDeviceToDevice = 3;
                    auto *stream = reinterpret_cast<void *>(runtime.stream());
                    for (size_t b = 0; b < batch_size; ++b) {
                        const auto *src_b = src + b * src_batch_pitch;
                        auto *dst_b = dst + b * num_heads_ * head_bytes;
                        for (size_t g = 0; g < groups; ++g) {
                            const int status = memcpy2d(
                                dst_b + g * head_bytes, dst_head_pitch,
                                src_b, src_head_pitch, head_bytes, num_kv_heads_,
                                kCudaMemcpyDeviceToDevice, stream);
                            if (status != 0) {
                                throw std::runtime_error(
                                    "cudaMemcpy2DAsync failed during KV-head expansion: "
                                    + std::to_string(status));
                            }
                        }
                    }
                } else {
                    for (size_t b = 0; b < batch_size; ++b) {
                        for (size_t h = 0; h < num_heads_; ++h) {
                            const size_t kv_head = h / groups;
                            const auto offset_elems = static_cast<infinilm::runtime::Stride>(b) * strides[0]
                                                    + static_cast<infinilm::runtime::Stride>(kv_head) * strides[1];
                            const auto *src_head = src + static_cast<size_t>(offset_elems) * elem_bytes;
                            auto *dst_head = dst + (b * num_heads_ + h) * head_bytes;
                            runtime.memcpyD2D(dst_head, src_head, head_bytes, true);
                        }
                    }
                }
                return expanded;
            }
            auto expanded = tensor->as_strided(
                {batch_size, num_kv_heads_, groups, attn_total_seq_len, tensor->size(3)},
                {strides[0], strides[1], 0, strides[2], strides[3]});
            return expanded->contiguous(runtime)->view(
                {batch_size, num_heads_, attn_total_seq_len, tensor->size(3)});
        };
        auto key = expand_kv(k_total);
        auto value = expand_kv(v_total);
        auto out_shape = q_reshaped->shape();
        out_shape.back() = value_head_dim;
        auto output = infinilm::runtime::Tensor::empty(runtime, out_shape, q_reshaped->dtype());
        if (MetaXFlashAttention::applicable(runtime, q_reshaped, key, value, mask.value())
            && MetaXFlashAttention::forward(runtime, q_reshaped, key, value, mask.value(), output, scale_)) {
            INFINILM_TRACE_OP(ScaledDotProductAttention, output);
            return output->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch_size, seq_len, num_heads_ * value_head_dim});
        }
        infinilm::execution::submit<infini::ops::ScaledDotProductAttention>(
            runtime, infini::ops::Config::Automatic(), q_reshaped, key, value,
            mask, 0.0, false, std::optional<double>{scale_}, false, output);
        INFINILM_TRACE_OP(ScaledDotProductAttention, output);
        if (seq_len == 1) {
            // [bs, heads, 1, dim] and [bs, 1, heads, dim] share the same
            // contiguous element order; skip the redundant transpose copy.
            return output->view({batch_size, seq_len, num_heads_ * value_head_dim});
        }
        return output->permute({0, 2, 1, 3})->contiguous(runtime)->view({batch_size, seq_len, num_heads_ * value_head_dim});
    }

    if (varlen_candidate && seq_len > 1) {
        // Flat, nonpaged Varlen: complete prefixes remain stored; only visibility changes.
        // GPU temporaries use the Runtime's existing same-stream allocator contract.
        // Only missing CPU offsets require synchronous H2D before host owner release.
        infinilm::runtime::Tensor Q, K, V, out;
        auto cu_q = attn_metadata.input_offsets;
        auto cu_k = attn_metadata.cu_seqlens;
        std::vector<int32_t> q_offsets, k_offsets;
        Q = q_rope->contiguous(runtime);
        Q = Q->view({batch_size * seq_len, num_heads_, head_dim_});
        K = k_total->permute({0, 2, 1, 3})->contiguous(runtime);
        K = K->view({batch_size * total_seq_len, num_kv_heads_, head_dim_});
        V = v_total->permute({0, 2, 1, 3})->contiguous(runtime);
        V = V->view({batch_size * total_seq_len, num_kv_heads_, value_head_dim});
        if (!cu_q) {
            q_offsets.resize(batch_size + 1);
            for (size_t i = 0; i <= batch_size; ++i) {
                q_offsets[i] = static_cast<int32_t>(i * seq_len);
            }
            cu_q = infinilm::runtime::Tensor::empty(runtime, {batch_size + 1}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D((*cu_q)->data(), q_offsets.data(), q_offsets.size() * sizeof(int32_t), false);
        }
        if (!cu_k) {
            k_offsets.resize(batch_size + 1);
            for (size_t i = 0; i <= batch_size; ++i) {
                k_offsets[i] = static_cast<int32_t>(i * total_seq_len);
            }
            cu_k = infinilm::runtime::Tensor::empty(runtime, {batch_size + 1}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D((*cu_k)->data(), k_offsets.data(), k_offsets.size() * sizeof(int32_t), false);
        }
        auto out_shape = Q->shape();
        out_shape.back() = value_head_dim;
        out = infinilm::runtime::Tensor::empty(runtime, out_shape, Q->dtype());
        const auto config = infini::ops::Config::Automatic();
        auto arguments = std::make_tuple(
            Q, K, V, *cu_q, *cu_k,
            std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(seq_len), static_cast<int64_t>(total_seq_len),
            0.0, std::optional<double>{scale_}, true, window_size, 0.0, false, false,
            out, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
        const bool supported = std::apply([&](const auto &...args) {
            return infini::ops::FlashAttnVarlenFunc::CanMake(
                config, infinilm::execution::detail::view(args)...);
        },
                                          arguments);
        if (supported) {
            std::apply([&](const auto &...args) {
                infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly, config, args...);
            },
                       arguments);
            INFINILM_TRACE_OP(MultiheadAttentionVarlen, out);
            return out->view({batch_size, seq_len, num_heads_ * value_head_dim});
        }
    }

    // Compute attention.
    size_t ngroup = num_heads_ / num_kv_heads_;
    auto Q = q_reshaped->contiguous(runtime)->view({batch_size * num_kv_heads_, ngroup * seq_len, head_dim_});
    auto K = k_total->view({batch_size * num_kv_heads_, total_seq_len, head_dim_});
    auto V = v_total->view({batch_size * num_kv_heads_, total_seq_len, value_head_dim});

    auto K_transposed = K->permute({0, 2, 1}); // [bs * n_kv_head, head_dim, total_seq_len]

    auto attn_weight_shape = Q->shape();
    attn_weight_shape[Q->ndim() - 1] = K_transposed->size(Q->ndim() - 1);
    auto attn_weight = infinilm::runtime::Tensor::empty(runtime, attn_weight_shape, Q->dtype());

    // Prefer full-FP32 accumulation when the selected GEMM provider supports it.
    const auto gemm_device = runtime.device().type();
    const auto selected = infini::ops::Gemm::DefaultConfig(gemm_device);
    infini::ops::GemmConfig full_fp32_config{infini::ops::GemmConfig::Fp32Precision::FullFp32};
    full_fp32_config.set_implementation_index(selected.implementation_index());
    const bool full_fp32 = q_reshaped->dtype() == infinilm::runtime::DataType::kFloat32
                        && infini::ops::Gemm::CanMake(full_fp32_config,
                                                      infinilm::execution::detail::view(Q),
                                                      infinilm::execution::detail::view(K_transposed),
                                                      infinilm::execution::detail::view(attn_weight));
    infini::ops::GemmConfig gemm_config{full_fp32
                                            ? infini::ops::GemmConfig::Fp32Precision::FullFp32
                                            : infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, Q, K_transposed,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{scale_},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weight);
    INFINILM_TRACE_OP(Gemm, attn_weight); // [bs * n_kv_head, ng * seq_len, total_seq_len]

    auto attn_weight_softmax = attn_weight->view({batch_size * num_heads_, seq_len, total_seq_len});
    {
        if (seq_len > total_seq_len) {
            throw std::invalid_argument("causal_softmax has unsupported shape or dtype");
        }
        std::optional<infinilm::runtime::Tensor> causal_mask;
        if ((seq_len != 1 || finite_window) && !attn_metadata.diffusion_preview) {
            causal_mask = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, total_seq_len}, attn_weight_softmax->dtype());
        }
        const auto causal_device = runtime.device().type();
        constexpr auto causal_policy = infinilm::execution::RecordingPolicy::DeviceOnly;
        if (causal_mask) {
            const auto &mask = *causal_mask;
            const auto rows = static_cast<int64_t>(seq_len);
            const auto columns = static_cast<int64_t>(total_seq_len);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, causal_policy, infini::ops::Fill::DefaultConfig(causal_device),
                mask, -std::numeric_limits<double>::infinity(), mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, causal_policy, infini::ops::Triu::DefaultConfig(causal_device),
                mask, columns - rows + 1, mask);
            if (finite_window) {
                // Build the sliding band before the visual overlay: HF uses
                // (causal AND window) OR same-image-block for both layer types.
                auto band = infinilm::runtime::Tensor::empty(
                    runtime, {seq_len, total_seq_len}, attn_weight_softmax->dtype());
                infinilm::execution::submit<infini::ops::Fill>(
                    runtime, causal_policy, infini::ops::Fill::DefaultConfig(causal_device),
                    band, -std::numeric_limits<double>::infinity(), band);
                infinilm::execution::submit<infini::ops::Tril>(
                    runtime, causal_policy, infini::ops::Tril::DefaultConfig(causal_device),
                    band, columns - rows - static_cast<int64_t>(window_size[0]) - 1, band);
                infinilm::execution::submit<infini::ops::Add>(
                    runtime, causal_policy, infini::ops::Add::DefaultConfig(causal_device),
                    mask, band, mask);
            }
            if (visual_bidir) {
                const auto &ranges = *attn_metadata.bidirectional_visual_ranges;
                if (batch_size != 1 || cache_pos != 0 || ranges.size() % 2 != 0) {
                    throw std::invalid_argument("visual bidirectional attention requires an uncached single prefill");
                }
                for (size_t i = 0; i < ranges.size(); i += 2) {
                    const size_t start = ranges[i], end = ranges[i + 1];
                    if (start > end || end > seq_len) {
                        throw std::invalid_argument("invalid visual attention range");
                    }
                    auto block = mask->narrow({{0, start, end - start}, {1, start, end - start}});
                    infinilm::execution::submit<infini::ops::Fill>(
                        runtime, causal_policy, infini::ops::Fill::DefaultConfig(causal_device),
                        block, 0.0, block);
                }
            }
            infinilm::execution::submit<infini::ops::Add>(
                runtime, causal_policy, infini::ops::Add::DefaultConfig(causal_device),
                attn_weight_softmax, mask, attn_weight_softmax);
        }
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, causal_policy, infini::ops::Softmax::DefaultConfig(causal_device),
            attn_weight_softmax, int64_t{-1}, std::optional<infini::ops::DataType>{},
            attn_weight_softmax);
        INFINILM_TRACE_OP(CausalSoftmax, attn_weight_softmax);
    }

    auto out_shape_1 = attn_weight->shape();
    out_shape_1[attn_weight->ndim() - 1] = V->size(attn_weight->ndim() - 1);
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape_1, attn_weight->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, attn_weight, V,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out); // [bs * n_kv_head, ng * seq_len, value_head_dim]

    return out->view({batch_size, num_heads_, seq_len, value_head_dim})
        ->permute({0, 2, 1, 3})
        ->contiguous(runtime)
        ->view({batch_size, seq_len, num_heads_ * value_head_dim}); // [bs, seq_len, n_q_head * value_head_dim]
}

bool StaticAttentionImpl::use_cache_decode_(
    const infinilm::runtime::Tensor &query, const infinilm::runtime::Tensor &key,
    const infinilm::runtime::Tensor &value, const infinilm::runtime::Tensor &kv_cache,
    const infinilm::global_state::AttentionMetadata &metadata,
    infinilm::runtime::Runtime &runtime, const std::vector<int64_t> &window_size) const {
    if (!metadata.block_tables || !metadata.slot_mapping || !metadata.total_sequence_lengths) {
        return false;
    }
    const std::array<const infinilm::runtime::Tensor *, 7> tensors{
        &query, &key, &value, &kv_cache, &*metadata.total_sequence_lengths,
        &*metadata.block_tables, &*metadata.slot_mapping};
    for (const auto *tensor : tensors) {
        if (!*tensor || (*tensor)->device() != runtime.device()) {
            throw std::invalid_argument("Static decode inputs and metadata must belong to its Runtime");
        }
    }
    const auto &lengths = *metadata.total_sequence_lengths;
    const auto &blocks = *metadata.block_tables;
    const auto &slots = *metadata.slot_mapping;
    if (lengths->dtype() != infinilm::runtime::DataType::kInt32 || lengths->ndim() != 1
        || lengths->size(0) != query->size(0) || !lengths->is_contiguous()
        || blocks->dtype() != infinilm::runtime::DataType::kInt32 || blocks->ndim() != 2
        || blocks->size(0) != query->size(0) || blocks->size(1) != 1 || !blocks->is_contiguous()
        || slots->dtype() != infinilm::runtime::DataType::kInt64 || slots->ndim() != 1
        || slots->size(0) != query->size(0) || !slots->is_contiguous()) {
        throw std::invalid_argument("Invalid static decode metadata layout");
    }
    bool matches = decode_choice_ && decode_choice_->runtime == &runtime
                && decode_choice_->window_size == window_size;
    for (size_t i = 0; matches && i < tensors.size(); ++i) {
        const auto &tensor = *tensors[i];
        const auto &layout = decode_choice_->layouts[i];
        matches = layout.shape == tensor->shape() && layout.strides == tensor->strides()
               && layout.dtype == tensor->dtype();
    }
    if (matches) {
        return decode_choice_->fused;
    }
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Static Attention decode layout must be prepared before recording");
    }
    const auto layout = [](const infinilm::runtime::Tensor &t) {
        return infinilm::runtime::TensorMetaData{t->shape(), t->strides(), t->dtype()};
    };
    auto k_cache = kv_cache->narrow({{0, 0, 1}})->squeeze(0)->permute({0, 2, 1, 3});
    auto v_cache = kv_cache->narrow({{0, 1, 1}})->squeeze(0)->permute({0, 2, 1, 3});
    // A single-row static cache on Ascend is a dense BSND view with HND
    // physical strides. The CANN paged IncreFlash path caps the page size at
    // 512 (and has no sliding-window support), while FusedInferAttention V4
    // accepts the dense strided cache and the window directly.
    const bool dense_cache = runtime.device().type() == infinilm::runtime::Device::Type::kAscend
                          && query->size(0) == 1 && k_cache->size(0) == 1;
    DecodeChoice choice{{layout(query), layout(key), layout(value), layout(kv_cache),
                         layout(lengths), layout(blocks), layout(slots)},
                        &runtime,
                        window_size,
                        false,
                        dense_cache};
    auto k = key->permute({0, 2, 1, 3})->squeeze(1);
    auto v = value->permute({0, 2, 1, 3})->squeeze(1);
    infinilm::runtime::Tensor q, out;
    // Query both halves before writing cache. A constructor, allocation or
    // execution failure is never retried with another algorithm.
    q = query->contiguous(runtime);
    q = q->view({query->size(0), 1, num_heads_, head_dim_});
    out = infinilm::runtime::Tensor::empty(runtime, q->shape(), q->dtype());
    bool attention_supported = false;
    const auto kv_bound = window_size[0] >= 0 ? metadata.logical_kv_upper_bound : 0;
    if (kv_bound <= static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
        infini::ops::FlashAttnWithKvcacheConfig kv_config(static_cast<int64_t>(kv_bound));
        kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
        const std::optional<infini::ops::Tensor> kv_none;
        const std::optional<infini::ops::Tensor> blocks_arg = dense_cache ? kv_none
                                                                          : std::optional<infini::ops::Tensor>{infinilm::execution::detail::view(blocks)};
        attention_supported = infini::ops::FlashAttnWithKvcache::CanMake(
            kv_config, infinilm::execution::detail::view(q),
            infinilm::execution::detail::view(k_cache), infinilm::execution::detail::view(v_cache),
            kv_none, kv_none, kv_none, kv_none,
            std::optional<infini::ops::Tensor>{infinilm::execution::detail::view(lengths)},
            kv_none, kv_none, blocks_arg,
            kv_none, std::optional<double>{scale_}, true, window_size, double{0.0}, true,
            int64_t{0}, false, infinilm::execution::detail::view(out), kv_none);
    }
    choice.fused = attention_supported
                && [&]() {
                       if (infini::ops::ReshapeAndCacheFlash::active_implementation_indices(runtime.device().type()).empty()) {
                           return false;
                       }
                       const auto config = infini::ops::ReshapeAndCacheFlash::DefaultConfig(runtime.device().type());
                       const infini::ops::Tensor unused{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
                       const std::string mode{"auto"};
                       return infini::ops::ReshapeAndCacheFlash::CanMake(
                           config, infinilm::execution::detail::view(k), infinilm::execution::detail::view(v),
                           infinilm::execution::detail::view(*metadata.slot_mapping), unused, unused, mode,
                           infinilm::execution::detail::view(k_cache), infinilm::execution::detail::view(v_cache));
                   }();
    decode_choice_ = std::move(choice);
    return decode_choice_->fused;
}

infinilm::runtime::Tensor StaticAttentionImpl::forward_decode_(
    const infinilm::runtime::Tensor &query,
    const infinilm::runtime::Tensor &key,
    const infinilm::runtime::Tensor &value,
    infinilm::runtime::Tensor &kv_cache,
    const infinilm::global_state::AttentionMetadata &attn_metadata,
    infinilm::runtime::Runtime &runtime, const std::vector<int64_t> &window_size) const {
    ASSERT_EQ(query->size(2), 1);
    ASSERT(attn_metadata.block_tables.has_value());
    ASSERT(attn_metadata.past_sequence_lengths.has_value());
    ASSERT(attn_metadata.total_sequence_lengths.has_value());
    ASSERT(attn_metadata.slot_mapping.has_value());

    auto k_cache = kv_cache->narrow({{0, 0, 1}})->squeeze(0)->permute({0, 2, 1, 3});
    auto v_cache = kv_cache->narrow({{0, 1, 1}})->squeeze(0)->permute({0, 2, 1, 3});
    auto key_decode = key->permute({0, 2, 1, 3})->squeeze(1);
    auto value_decode = value->permute({0, 2, 1, 3})->squeeze(1);
    infinilm::runtime::Tensor q_decode, output;
    const bool dense_cache = decode_choice_ && decode_choice_->runtime == &runtime
                          && decode_choice_->dense;
    // Eager single-row decode already has the host cache position snapshot;
    // write the new token with a plain device Copy instead of the HND
    // ReshapeAndCacheFlash host fallback (which synchronizes every layer).
    const bool direct_cache_copy = dense_cache && !runtime.isGraphRecording()
                                && query->size(0) == 1
                                && attn_metadata.first_past_sequence_length.has_value();
    if (direct_cache_copy) {
        const size_t cache_pos = *attn_metadata.first_past_sequence_length;
        auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
        auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0)->narrow({{3, 0, value->size(3)}});
        if (cache_pos >= k_cache_layer->size(2)) {
            throw std::invalid_argument("Static decode cache position is outside its cache row");
        }
        auto k_cache_update = k_cache_layer->narrow({{2, cache_pos, 1}});
        auto v_cache_update = v_cache_layer->narrow({{2, cache_pos, 1}});
        const auto copy_config = infini::ops::Copy::DefaultConfig(runtime.device().type());
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, copy_config,
            key, false, k_cache_update);
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, copy_config,
            value, false, v_cache_update);
        INFINILM_TRACE_OP(PagedCaching, k_cache);
    } else {
        const auto &paged_mapping = attn_metadata.slot_mapping.value();
        const auto paged_config = infinilm::execution::paged_cache_checks::validate(
            runtime, k_cache, v_cache, key_decode, value_decode, paged_mapping);
        if (paged_config) {
            const auto paged_tokens = paged_mapping->size(0);
            const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
            const std::string paged_mode{"auto"};
            for (infinilm::runtime::Size paged_start = 0; paged_start < paged_tokens;) {
                const auto paged_count = std::min<infinilm::runtime::Size>(32768, paged_tokens - paged_start);
                auto paged_key = key_decode->narrow({{0, paged_start, paged_count}});
                auto paged_value = value_decode->narrow({{0, paged_start, paged_count}});
                auto paged_slots = paged_mapping->narrow({{0, paged_start, paged_count}});
                infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                    paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode, k_cache, v_cache);
                INFINILM_TRACE_OP(PagedCaching, k_cache);
                paged_start += paged_count;
            }
        }
    }

    q_decode = query->squeeze(2)->contiguous(runtime);
    output = infinilm::runtime::Tensor::empty(runtime, q_decode->shape(), q_decode->dtype());
    ASSERT(q_decode->ndim() == 3 && output->shape() == q_decode->shape());
    // Build the singleton sequence axis with a real stride. `unsqueeze`
    // inserts a zero stride, which CANN rejects for BNSD attention inputs.
    const auto kv_query = q_decode->view(
        {q_decode->size(0), 1, q_decode->size(1), q_decode->size(2)});
    const auto kv_output = output->view(
        {output->size(0), 1, output->size(1), output->size(2)});
    const auto kv_window = window_size;
    const auto kv_bound = infinilm::layers::attention::detail::check_kvcache(
        runtime, kv_output, kv_query, k_cache, v_cache, attn_metadata.total_sequence_lengths.value(), attn_metadata.block_tables.value(),
        std::nullopt, window_size[0] >= 0 ? attn_metadata.logical_kv_upper_bound : 0);
    infini::ops::FlashAttnWithKvcacheConfig kv_config(kv_bound);
    kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
    const std::optional<infinilm::runtime::Tensor> kv_none;
    const std::optional<infinilm::runtime::Tensor> blocks_arg = dense_cache ? kv_none
                                                                            : std::optional<infinilm::runtime::Tensor>{attn_metadata.block_tables.value()};
    // Eager static decode snapshots the uniform length on the host. Passing
    // it as a scalar avoids a per-layer device-to-host length copy and stream
    // synchronization; captured graphs keep the device tensor so the length
    // can be updated per replay.
    const bool scalar_lengths = dense_cache && !runtime.isGraphRecording()
                             && query->size(0) == 1
                             && attn_metadata.first_total_sequence_length.has_value();
    if (scalar_lengths) {
        const auto total_length = static_cast<int64_t>(*attn_metadata.first_total_sequence_length);
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, kv_config,
            kv_query, k_cache, v_cache, kv_none, kv_none, kv_none, kv_none,
            total_length, kv_none, kv_none, blocks_arg, kv_none,
            std::optional<double>{scale_}, true, kv_window, double{0.0}, true,
            int64_t{0}, false, kv_output, kv_none);
    } else {
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly, kv_config,
            kv_query, k_cache, v_cache, kv_none, kv_none, kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{attn_metadata.total_sequence_lengths.value()}, kv_none, kv_none,
            blocks_arg, kv_none,
            std::optional<double>{scale_}, true, kv_window, double{0.0}, true,
            int64_t{0}, false, kv_output, kv_none);
    }
    INFINILM_TRACE_OP(MhaKVCache, kv_output);

    return output->view({query->size(0), 1, num_heads_ * head_dim_});
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> StaticAttentionImpl::do_kv_cache_update(const AttentionLayer &layer,
                                                                                                         const infinilm::runtime::Tensor key,
                                                                                                         const infinilm::runtime::Tensor value,
                                                                                                         infinilm::runtime::Tensor &kv_cache,
                                                                                                         size_t cache_pos,
                                                                                                         infinilm::runtime::Runtime &runtime) const {

    auto batch_size = key->size(0);
    auto update_len = key->size(2);
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    v_cache_layer = v_cache_layer->narrow({{3, 0, value->size(3)}});

    size_t max_batch_size = k_cache_layer->size(0);
    size_t max_seq_len = k_cache_layer->size(2);
    ASSERT_EQ(batch_size, max_batch_size);

    auto result_len = cache_pos + update_len;
    ASSERT(result_len <= max_seq_len);

    auto k_cache_update = k_cache_layer->narrow({{2, cache_pos, update_len}});
    auto v_cache_update = v_cache_layer->narrow({{2, cache_pos, update_len}});

    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        key, false, k_cache_update);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
        value, false, v_cache_update);

    return {k_cache_layer, v_cache_layer};
}

} // namespace infinilm::layers::attention::backends
