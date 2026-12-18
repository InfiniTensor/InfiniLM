#include "scheduler_engine.hpp"

#include "../engine/infer_engine.hpp"

#include <infini/ops.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace infinilm::v2 {

void bind_native_serving_engine(py::module_ &module) {
    using Executor = engine::RankExecutor;
    py::class_<Executor>(module, "_RankLoader")
        .def("state_dict_keyname", &Executor::state_dict_keys)
        .def("required_keys", &Executor::state_required_keys)
        .def("state_dict", [](Executor &worker) {
            py::dict params;
            for (const auto &[name, param] : worker.state_dict()) {
                params[py::cast(name)] = runtime::Tensor(param);
            }
            return py::make_tuple(params);
        })
        .def("load_params", &Executor::load_params, py::call_guard<py::gil_scoped_release>())
        .def("preprocess", &Executor::preprocess, py::call_guard<py::gil_scoped_release>());
    module.def("_run_rank", [](int command, int completion, py::function load) {
        py::gil_scoped_release release;
        engine::serve_rank(command, completion, [&](Executor &rank, const std::string &config, size_t index, size_t experts) {
            py::gil_scoped_acquire acquire;
            load(py::cast(&rank, py::return_value_policy::reference), config, index, experts);
        });
    });
    module.def("supports_stochastic_sampling", [](runtime::Device::Type device) {
        return !infini::ops::TopKTopPSamplingFromLogits::active_implementation_indices(device).empty();
    });
    py::class_<NativeServingEngine, std::shared_ptr<NativeServingEngine>>(
        module,
        "NativeServingEngine",
        py::release_gil_before_calling_cpp_dtor())
        .def(
            py::init([](
                         const std::string &config_str,
                         const engine::distributed::DistConfig &distributed_config,
                         runtime::Device::Type device_type,
                         std::shared_ptr<const cache::CacheConfig> cache_config,
                         bool enable_graph_compiling,
                         const std::string &attention_backend,
                         std::optional<runtime::DataType> kv_cache_dtype,
                         bool use_mla,
                         const std::string &weight_load_mode,
                         bool pre_transpose,
                         std::size_t max_num_batched_tokens, bool prefix_cache, const std::string &policy, std::size_t chunk_size,
                         std::optional<size_t> cuda_graph_max_bs, std::vector<size_t> prefill_graph_tokens, bool padded_full, std::vector<size_t> cuda_graph_bs_decode, size_t dp_size, bool grouped_experts,
                         size_t nnodes, size_t node_rank, const std::string &master_address, int master_port, std::vector<int> step_peers, std::vector<std::pair<int, int>> sockets, double fraction, size_t max_pages) {
                const auto *paged_cache = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config.get());
                if (paged_cache == nullptr) {
                    throw py::value_error("NativeServingEngine requires PagedKVCacheConfig");
                }
                const auto frozen_dist = distributed_config;
                py::gil_scoped_release release;
                return std::make_shared<NativeServingEngine>(
                    config_str,
                    frozen_dist,
                    device_type,
                    paged_cache,
                    enable_graph_compiling,
                    backends::parse_attention_backend(attention_backend),
                    kv_cache_dtype,
                    use_mla,
                    weight_load_mode,
                    pre_transpose,
                    max_num_batched_tokens, prefix_cache, policy, chunk_size,
                    GraphCaptureOptions{cuda_graph_max_bs, std::move(cuda_graph_bs_decode), std::move(prefill_graph_tokens), padded_full}, dp_size, grouped_experts, engine::NodeConfig{nnodes, node_rank, master_address, master_port, std::move(step_peers)}, engine::ProcessOptions{std::move(sockets), fraction, max_pages});
            }),
            py::arg("config_str"),
            py::arg("distributed_config"),
            py::arg("device_type"),
            py::arg("cache_config"),
            py::arg("enable_graph_compiling") = false,
            py::arg("attention_backend") = "default",
            py::arg("kv_cache_dtype") = py::none(),
            py::arg("use_mla") = false,
            py::arg("weight_load_mode") = "async",
            py::arg("pre_transpose") = false,
            py::arg("max_num_batched_tokens") = 8192, py::arg("prefix_cache") = true, py::arg("policy") = "fcfs", py::arg("chunk_size") = 0, py::arg("cuda_graph_max_bs") = py::none(), py::arg("prefill_graph_tokens") = std::vector<size_t>{}, py::arg("padded_full") = false,
            py::arg("cuda_graph_bs_decode") = std::vector<size_t>{}, py::arg("dp_size") = 1, py::arg("grouped_experts") = false, py::arg("nnodes") = 1, py::arg("node_rank") = 0,
            py::arg("master_address") = "", py::arg("master_port") = 0, py::arg("step_peers") = std::vector<int>{}, py::arg("rank_sockets") = std::vector<std::pair<int, int>>{}, py::arg("fraction") = 0.0, py::arg("max_pages") = 0)
        .def("load_params", &NativeServingEngine::load_params, py::arg("params"), py::arg("strict") = true, py::call_guard<py::gil_scoped_release>())
        .def("state_dict_keyname", &NativeServingEngine::state_dict_keys)
        .def("state_dict", [](NativeServingEngine &self) {
            auto states = [&] { py::gil_scoped_release release; return self.state_dict(); }();
            py::list ranks;
            for (const auto &state : states) {
                py::dict params;
                for (const auto &[name, param] : state) {
                    params[py::cast(name)] = runtime::Tensor(param);
                }
                ranks.append(params);
            }
            return ranks;
        })
        .def("process_weights_after_loading", &NativeServingEngine::process_weights_after_loading, py::call_guard<py::gil_scoped_release>())
        .def("configure_kv_budget", &NativeServingEngine::configure_kv_budget)
        .def("kv_pages", &NativeServingEngine::kv_pages)
        .def("start", &NativeServingEngine::start, py::call_guard<py::gil_scoped_release>())
        .def("close", &NativeServingEngine::close, py::call_guard<py::gil_scoped_release>())
        .def("submit", &NativeServingEngine::submit, py::arg("request_id"), py::arg("prompt_token_ids"), py::arg("max_new_tokens"), py::arg("eos_token_ids"), py::arg("ignore_eos") = false, py::arg("temperature") = 0.0f, py::arg("top_p") = 1.0f, py::arg("top_k") = 1, py::arg("server_pre_submit_ms") = 0.0, py::arg("cache_salt") = "", py::call_guard<py::gil_scoped_release>())
        .def("abort", &NativeServingEngine::abort, py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("active_cluster_step", &NativeServingEngine::active_cluster_step)
        .def_property_readonly("cluster_stopped", &NativeServingEngine::cluster_stopped)
        .def("poll", [](NativeServingEngine &engine, std::size_t max_events, std::size_t timeout_ms) {
                std::vector<NativeServingEngine::Event> events;
                {
                    py::gil_scoped_release release;
                    events = engine.poll(max_events, timeout_ms);
                }
                py::list result;
                for (const auto &event : events) {
                    py::dict item;
                    item["request_id"] = event.request_id;
                    item["token_id"] = event.token_id;
                    item["finished"] = event.finished;
                    item["finish_reason"] = event.finish_reason;
                    item["prompt_tokens"] = event.prompt_tokens;
                    item["completion_tokens"] = event.completion_tokens;
                    item["admission_to_first_schedule_ms"] = event.admission_to_first_schedule_ms;
                    result.append(std::move(item));
                }
                return result; }, py::arg("max_events") = 256, py::arg("timeout_ms") = 100)
        .def("stats", &NativeServingEngine::stats);
}

} // namespace infinilm::v2
