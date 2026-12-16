// Test-only adapter. Buffer ownership and the current stream stay with PyTorch.
#include "native/ascend/ops/flash_attn_with_kvcache/kernel.h"
#include <tuple>

extern "C" int check_kv(int b, int h, int kv, int w,
                        void *query, void *keys, void *values, void *lengths,
                        void *pages, void *output, void *scratch, void *stream) {
    using namespace infini::ops;
    const std::size_t batch = b, heads = h, kv_heads = kv, width = w;
    const Device device{Device::Type::kAscend, 0};
    const infini::ops::Tensor::Shape shape{batch, 1, heads, 128};
    const infini::ops::Tensor::Shape cache{batch * width, 256, kv_heads, 128};
    const auto bf = DataType::kBFloat16;
    const auto i32 = DataType::kInt32;
    const infini::ops::Tensor q(query, shape, bf, device), out(output, shape, bf, device);
    infini::ops::Tensor k(keys, cache, bf, device), v(values, cache, bf, device);
    const std::optional<infini::ops::Tensor> none;
    const std::optional<infini::ops::Tensor> seq{infini::ops::Tensor(lengths, infini::ops::Tensor::Shape{batch}, i32, device)};
    const std::optional<infini::ops::Tensor> table{infini::ops::Tensor(pages, infini::ops::Tensor::Shape{batch, width}, i32, device)};
    auto args = std::make_tuple(q, k, v, none, none, none, none, seq, none, none,
                                table, none, std::optional<double>{}, true, std::vector<int64_t>{-1, -1},
                                0., true, int64_t{0}, false, out, none);
    using Op = Operator<FlashAttnWithKvcache, Device::Type::kAscend, 0>;
    auto op = std::make_from_tuple<Op>(args);
    if (op.workspace_size_in_bytes() > (32u << 20)) {
        return -1;
    }
    op.set_workspace(scratch);
    op.set_stream(stream);
    std::apply(op, args);
    if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) {
        return -2;
    }
    return 0;
}
