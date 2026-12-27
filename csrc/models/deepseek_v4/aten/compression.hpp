#pragma once

#include <ATen/ATen.h>
#include <nlohmann/json_fwd.hpp>
#include <string>

namespace infinilm::models::deepseek_v4 {

struct Context;
struct CompressionCache {
    at::Tensor keys; // Complete blocks in absolute position order.
    at::Tensor tail; // Pending rows, plus one preceding block for ratio 4.
};

at::Tensor frequencies(const nlohmann::json &cfg, bool compressed);
at::Tensor apply_rotation(const at::Tensor &x, at::Tensor rot);
at::Tensor rotate(const at::Tensor &x, const at::Tensor &positions, const at::Tensor &freq);
void compress(const Context &ctx, const at::Tensor &x, const std::string &prefix,
              int64_t ratio, const at::Tensor &freq, int64_t past, CompressionCache &cache, bool fp32_projection = false);

} // namespace infinilm::models::deepseek_v4
