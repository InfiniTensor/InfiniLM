#include "sample_event.hpp"
#include "scheduler_engine.hpp"

// The provisional DeepSeek ops are not part of the released SDK yet.
#if __has_include(<base/ngram_hash.h>) && __has_include(<base/mxfp4_moe.h>)
#include "../models/deepseek_v41/serving.hpp"
#include <map>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace infinilm::v2 {
namespace {
using namespace deepseek_v41;
using T = runtime::Tensor;
using D = runtime::DataType;

RankWeights borrow_rank(const nlohmann::json &c, int rank, py::dict tensors) {
    static const std::map<std::string, D> types = {{"torch.bfloat16", D::kBFloat16}, {"torch.int8", D::kInt8}, {"torch.uint8", D::kUInt8}, {"torch.int32", D::kInt32}, {"torch.int64", D::kInt64}, {"torch.float32", D::kFloat32}};
    auto get = [&](py::dict source, const std::string &key) {
        auto x = source[key.c_str()];
        const runtime::Device device{runtime::Device::Type::kHygon, rank};
        // Only the immutable lookup buffers may be HIP-mapped host memory.
        // The binding keeps their registration owners alive with the engine.
        if ((key == "engram_table" || key == "engram_scales") && py::hasattr(x, "mapped_device_ptr")) {
            auto ptr = x.attr("mapped_device_ptr").cast<uintptr_t>();
            auto shape = x.attr("shape").cast<runtime::Shape>();
            if (!ptr || x.attr("rank").cast<int>() != rank || shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || x.attr("nbytes").cast<size_t>() != static_cast<size_t>(shape[0]) * shape[1]) {
                throw std::invalid_argument("invalid mapped DeepSeek shard: " + key);
            }
            return T::from_blob(reinterpret_cast<void *>(ptr), shape, D::kUInt8, device);
        }
        if (!x.attr("is_cuda").cast<bool>() || x.attr("get_device")().cast<int>() != rank || !x.attr("is_contiguous")().cast<bool>()) {
            throw std::invalid_argument("invalid DeepSeek rank tensor: " + key);
        }
        return T::from_blob(reinterpret_cast<void *>(x.attr("data_ptr")().cast<uintptr_t>()),
                            x.attr("shape").cast<runtime::Shape>(), types.at(py::str(x.attr("dtype")).cast<std::string>()),
                            device);
    };
    auto t = [&](const char *name) { return get(tensors, name); };
    RankWeights weights{{t("embedding"), t("norm"), t("head"), tensors.contains("head_scale") ? t("head_scale") : T{}},
                        {t("vocab"), t("multipliers"), t("primes"), t("offsets"), t("history")},
                        t("local_rope"),
                        t("compressed_rope"),
                        {}};
    for (auto obj : tensors["blocks"].cast<py::list>()) {
        auto block = py::reinterpret_borrow<py::dict>(obj);
        auto w = [&](const std::string &name) { return get(block, name); };
        auto opt = [&](const char *name) { return block.contains(name) ? w(name) : T{}; };
        auto hc = [&](std::string key) {
            return HyperConnections{w(key + "_fn"), w(key + "_scale"), w(key + "_base"),
                                    c.at("rms_norm_eps"), c.at("hc_eps"), c.at("hc_sinkhorn_iters")};
        };
        AttentionLayer a;
        bool channel = block.contains("expert_up");
        a.weights = {w("wq_a"), w("q_norm"), w("wq_b"), w("wkv"), w("kv_norm"), w("wo_a"), w("wo_b"), w("sink"), opt("index_q"), opt("index_weights")};
        if (channel) {
            ChannelQuant::initialize();
            a.weights.q_a_scale = w("wq_a_scale");
            a.weights.q_b_scale = w("wq_b_scale");
            a.weights.kv_scale = w("wkv_scale");
            a.weights.o_a_scale = opt("wo_a_scale");
            a.weights.o_b_scale = w("wo_b_scale");
            a.weights.index_q_scale = opt("index_q_scale");
        }
        a.compression = {opt("kw"), opt("gw"), opt("norm"), opt("iw"), opt("knorm")};
        weights.blocks.push_back({int(weights.blocks.size()), a, hc("hc_attn"), hc("hc_ffn"), w("attn_norm"), w("ffn_norm"),
                                  w("gate_weight"), w("gate_bias"), w(channel ? "expert_up" : "expert_weight"), w(channel ? "expert_up_scale" : "expert_scale"), rank == 0 ? std::make_optional(w("shared")) : std::nullopt, std::nullopt});
        if (channel) {
            weights.blocks.back().channel = ChannelQuant::Experts{w("expert_down"), w("expert_down_scale"), opt("shared_scale")};
        }
        if (block.contains("engram_table")) {
            weights.blocks.back().engram = EngramLayer{w("engram_table"), w("engram_scales"), w("engram_wkv"), w("engram_gate"), opt("engram_wkv_scale")};
        }
    }
    return weights;
}
} // namespace

void bind_deepseek_serving_engine(py::module_ &module) {
    using Engine = deepseek_v41::ServingEngine;
    py::class_<Engine>(module, "DeepSeekServingEngine", py::release_gil_before_calling_cpp_dtor())
        .def(py::init([](std::string config, py::list ranks, int slots, int pages, int page, int context, int budget, int chunk, std::string policy, size_t workspace_cells) {
                 if (slots < 1 || pages < 1 || page < 1 || context < 2 || budget < 1 || chunk < 0 || int64_t(pages) * page > INT32_MAX || int64_t(slots) * (context / 2 + int64_t(page)) > INT32_MAX) {
                     throw std::invalid_argument("invalid DeepSeek serving capacity");
                 }
                 ServingConfig cfg{nlohmann::json::parse(config), slots, pages, page, context, workspace_cells};
                 std::vector<RankWeights> weights;
                 for (auto rank : ranks) {
                     weights.push_back(borrow_rank(cfg.text, int(weights.size()), py::cast<py::dict>(rank)));
                     if (weights.back().blocks.empty() || weights.back().blocks.size() != weights.front().blocks.size()) {
                         throw std::invalid_argument("inconsistent DeepSeek rank depths");
                     }
                 }
                 py::gil_scoped_release release;
                 return std::make_unique<Engine>(std::move(cfg), std::move(weights), budget, chunk, policy);
             }),
             py::keep_alive<1, 3>(), py::arg("config"), py::arg("ranks"), py::arg("slots"), py::arg("pages"), py::arg("page"), py::arg("context"),
             py::arg("budget"), py::arg("chunk"), py::arg("policy"), py::arg("workspace_cells") = 0)
        .def("start", [](Engine &e) { e.loop.start(); })
        .def("close", [](Engine &e) { e.loop.close(); }, py::call_guard<py::gil_scoped_release>())
        .def("stats", [](Engine &e) { return e.scheduler.stats(); })
        .def("abort", [](Engine &e, std::string id) { return e.scheduler.abort(id); })
        .def("submit", [](Engine &e, std::string id, std::vector<int64_t> prompt, size_t limit, std::vector<int64_t> eos, bool ignore, float temperature, float top_p, int top_k, double elapsed, std::string salt, std::optional<int64_t> seed, int top_logprobs, bool sampling_mask) {
            e.validate_request(prompt, limit, temperature, top_p, top_k, top_logprobs, sampling_mask);
            e.scheduler.submit(std::move(id), std::move(prompt), limit, std::move(eos), ignore, temperature, top_p, top_k, elapsed, std::move(salt), seed, top_logprobs, sampling_mask); }, py::arg("request_id"), py::arg("prompt_token_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"), py::arg("ignore_eos"), py::arg("temperature"), py::arg("top_p"), py::arg("top_k"), py::arg("server_pre_submit_ms"), py::arg("cache_salt"), py::arg("seed") = py::none(), py::arg("top_logprobs") = -1, py::arg("sampling_mask") = false)
        .def("poll", [](Engine &e, size_t count, size_t timeout) {
            std::vector<Scheduler::Event> events;
            {
                py::gil_scoped_release release;
                events = e.scheduler.poll(count, timeout);
            }
            py::list result;
            for (const auto &event : events) {
                result.append(sample_event(event));
            }
            return result; });
}
} // namespace infinilm::v2
#else
void infinilm::v2::bind_deepseek_serving_engine(pybind11::module_ &) {}
#endif
