#include "metax_flash_attn.hpp"

#include <dlfcn.h>

#include <cstdint>
#include <cstdio>

namespace infinilm::layers::attention::backends {
namespace {

// Opaque handles of the vendor FlashAttention C API.  The ABI mirrors
// /opt/maca/include/flash_attn/flash_attn.h: `Tensor_t` is an opaque pointer and
// the dtype/status enums are passed as `int`.
using VendorTensor = void;

using MakeTensor4dFn = VendorTensor *(*)(void *, int, int, int, int, int, int, int, int, int);
using MakeContiguousTensor3dFn = VendorTensor *(*)(void *, int, int, int, int);
using ReleaseTensorFn = void (*)(VendorTensor *);
using MhaFwdFn = int (*)(int64_t,
                         int64_t,
                         int64_t,
                         int64_t,
                         int64_t,
                         int64_t,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         VendorTensor *,
                         float,
                         float,
                         bool,
                         int,
                         int,
                         void *,
                         void *);

enum VendorDataType : int {
    kFp16 = 0,
    kBF16 = 1,
    kFp32 = 5,
};

struct VendorApi {
    MhaFwdFn mha_fwd{nullptr};
    MakeTensor4dFn make_tensor4d{nullptr};
    MakeContiguousTensor3dFn make_contiguous_tensor3d{nullptr};
    ReleaseTensorFn release_tensor{nullptr};

    VendorApi() {
        void *handle = ::dlopen("libmcFlashAttn.so", RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            return;
        }
        mha_fwd = reinterpret_cast<MhaFwdFn>(::dlsym(handle, "mha_fwd"));
        make_tensor4d = reinterpret_cast<MakeTensor4dFn>(::dlsym(handle, "make_tensor4d"));
        make_contiguous_tensor3d = reinterpret_cast<MakeContiguousTensor3dFn>(::dlsym(handle, "make_contiguous_tensor3d"));
        release_tensor = reinterpret_cast<ReleaseTensorFn>(::dlsym(handle, "release_tensor"));
        if (mha_fwd == nullptr || make_tensor4d == nullptr
            || make_contiguous_tensor3d == nullptr || release_tensor == nullptr) {
            mha_fwd = nullptr;
            make_tensor4d = nullptr;
            make_contiguous_tensor3d = nullptr;
            release_tensor = nullptr;
        }
        // The handle is intentionally kept open for the process lifetime.
    }

    bool available() const { return mha_fwd != nullptr; }
};

const VendorApi &vendor_api() {
    static const VendorApi api;
    return api;
}

int vendor_dtype(infinilm::runtime::DataType dtype) {
    switch (dtype) {
    case infinilm::runtime::DataType::kFloat16:
        return kFp16;
    case infinilm::runtime::DataType::kBFloat16:
        return kBF16;
    default:
        return -1;
    }
}

} // namespace

bool MetaXFlashAttention::applicable(const infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &query,
                                     const infinilm::runtime::Tensor &key,
                                     const infinilm::runtime::Tensor &value,
                                     const infinilm::runtime::Tensor &attn_mask) {
    if (!vendor_api().available()) {
        return false;
    }
    if (runtime.device().type() != infinilm::runtime::Device::Type::kMetax) {
        return false;
    }
    if (query->ndim() != 4 || key->ndim() != 4 || value->ndim() != 4) {
        return false;
    }
    // The explicit mask built here is shared by every batch row, so only a
    // single-row batch can use it.
    if (query->size(0) != 1) {
        return false;
    }
    // Decoding (a single query token) stays on the math path: on this stack
    // that matches the reference more often than the vendor kernel.
    if (query->size(2) <= 1) {
        return false;
    }
    const int dtype = vendor_dtype(query->dtype());
    if (dtype < 0 || key->dtype() != query->dtype() || value->dtype() != query->dtype()) {
        return false;
    }
    // Matches the reference predicate: equal head widths of at most 256, and
    // grouped-query attention already expanded to one KV head per query head.
    if (query->size(3) != key->size(3) || query->size(3) != value->size(3)
        || query->size(3) > 256 || query->size(1) != key->size(1)) {
        return false;
    }
    if (attn_mask->ndim() != 2 || attn_mask->dtype() != query->dtype()
        || attn_mask->size(0) != query->size(2) || attn_mask->size(1) != key->size(2)) {
        return false;
    }
    // The reference passes a plain contiguous additive mask.
    return attn_mask->strides()[0] == attn_mask->size(1) && attn_mask->strides()[1] == 1;
}

bool MetaXFlashAttention::forward(infinilm::runtime::Runtime &runtime,
                                  const infinilm::runtime::Tensor &query,
                                  const infinilm::runtime::Tensor &key,
                                  const infinilm::runtime::Tensor &value,
                                  const infinilm::runtime::Tensor &attn_mask,
                                  const infinilm::runtime::Tensor &out,
                                  float scale) {
    const VendorApi &api = vendor_api();
    if (!api.available()) {
        return false;
    }

    const auto &q_shape = query->shape();
    const int64_t batch = static_cast<int64_t>(q_shape[0]);
    const int64_t heads = static_cast<int64_t>(q_shape[1]);
    const int64_t seq_len = static_cast<int64_t>(q_shape[2]);
    const int64_t head_dim = static_cast<int64_t>(q_shape[3]);
    const int64_t total_len = static_cast<int64_t>(key->size(2));
    const int dtype = vendor_dtype(query->dtype());

    // The kernel reads a [B, S, H, D] view of every operand.  Relabelling the
    // [B, H, S, D] layout means permuting the first three strides; the last one
    // stays contiguous.
    const auto &q_strides = query->strides();
    const auto &k_strides = key->strides();
    const auto &v_strides = value->strides();
    const auto &o_strides = out->strides();

    VendorTensor *q_tensor = api.make_tensor4d(const_cast<std::byte *>(query->data()),
                                               dtype,
                                               static_cast<int>(batch),
                                               static_cast<int>(seq_len),
                                               static_cast<int>(heads),
                                               static_cast<int>(head_dim),
                                               static_cast<int>(q_strides[0]),
                                               static_cast<int>(q_strides[2]),
                                               static_cast<int>(q_strides[1]),
                                               static_cast<int>(q_strides[3]));
    VendorTensor *k_tensor = api.make_tensor4d(const_cast<std::byte *>(key->data()),
                                               dtype,
                                               static_cast<int>(batch),
                                               static_cast<int>(total_len),
                                               static_cast<int>(heads),
                                               static_cast<int>(head_dim),
                                               static_cast<int>(k_strides[0]),
                                               static_cast<int>(k_strides[2]),
                                               static_cast<int>(k_strides[1]),
                                               static_cast<int>(k_strides[3]));
    VendorTensor *v_tensor = api.make_tensor4d(const_cast<std::byte *>(value->data()),
                                               dtype,
                                               static_cast<int>(batch),
                                               static_cast<int>(total_len),
                                               static_cast<int>(heads),
                                               static_cast<int>(head_dim),
                                               static_cast<int>(v_strides[0]),
                                               static_cast<int>(v_strides[2]),
                                               static_cast<int>(v_strides[1]),
                                               static_cast<int>(v_strides[3]));
    VendorTensor *o_tensor = api.make_tensor4d(const_cast<std::byte *>(out->data()),
                                               dtype,
                                               static_cast<int>(batch),
                                               static_cast<int>(seq_len),
                                               static_cast<int>(heads),
                                               static_cast<int>(head_dim),
                                               static_cast<int>(o_strides[0]),
                                               static_cast<int>(o_strides[2]),
                                               static_cast<int>(o_strides[1]),
                                               static_cast<int>(o_strides[3]));
    // The mask is [1, 1, S, T]; its batch and head strides are unused.
    const int mask_row_stride = static_cast<int>(attn_mask->strides()[0]);
    VendorTensor *m_tensor = api.make_tensor4d(const_cast<std::byte *>(attn_mask->data()),
                                               dtype,
                                               1,
                                               1,
                                               static_cast<int>(seq_len),
                                               static_cast<int>(total_len),
                                               mask_row_stride,
                                               mask_row_stride,
                                               mask_row_stride,
                                               static_cast<int>(attn_mask->strides()[1]));

    auto softmax_lse = infinilm::runtime::Tensor::empty(
        runtime, {static_cast<size_t>(batch), static_cast<size_t>(heads), static_cast<size_t>(seq_len)},
        infinilm::runtime::DataType::kFloat32);
    VendorTensor *lse_tensor = api.make_contiguous_tensor3d(const_cast<std::byte *>(softmax_lse->data()),
                                                            kFp32,
                                                            static_cast<int>(batch),
                                                            static_cast<int>(heads),
                                                            static_cast<int>(seq_len));

    const int status = api.mha_fwd(batch,
                                   seq_len,
                                   heads,
                                   total_len,
                                   heads,
                                   head_dim,
                                   q_tensor,
                                   k_tensor,
                                   v_tensor,
                                   o_tensor,
                                   nullptr, // alibi slopes
                                   m_tensor,
                                   lse_tensor,
                                   nullptr, // softmax output
                                   nullptr, // rng state
                                   0.0f,    // dropout
                                   scale,
                                   false, // is_causal: the mask is explicit
                                   -1,    // window left
                                   -1,    // window right
                                   runtime.stream(),
                                   nullptr); // extended parameters

    api.release_tensor(q_tensor);
    api.release_tensor(k_tensor);
    api.release_tensor(v_tensor);
    api.release_tensor(o_tensor);
    api.release_tensor(m_tensor);
    api.release_tensor(lse_tensor);

    if (status != 0) {
        std::fprintf(stderr,
                     "MetaXFlashAttention: mha_fwd failed with status %d, falling back\n",
                     status);
        return false;
    }
    return true;
}

} // namespace infinilm::layers::attention::backends
