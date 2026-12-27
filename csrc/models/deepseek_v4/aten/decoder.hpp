#pragma once

#include <ATen/ATen.h>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>

namespace infinilm::models::deepseek_v4 {
struct LayerCache;
struct Request;
struct Context {
    const nlohmann::json &config;
    int rank;
    int size;
    std::function<at::Tensor(const std::string &)> weight;
    const Request *request = nullptr;
};

at::Tensor rms(const at::Tensor &x, double eps, const at::Tensor &weight = {});
at::Tensor linear(const Context &ctx, const at::Tensor &x, const std::string &name, bool packed = false);
at::Tensor attention(const Context &ctx, const at::Tensor &x, int layer, LayerCache &cache, int64_t past);
at::Tensor moe(const Context &ctx, const at::Tensor &x, const at::Tensor &ids, int layer);
} // namespace infinilm::models::deepseek_v4
