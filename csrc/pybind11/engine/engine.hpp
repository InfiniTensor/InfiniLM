#include "../../debug_utils/hooks.hpp"
#include "../../engine/infer_engine.hpp"
#include "runtime/tensor.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace infinilm::engine {
struct MtpHiddenPack {
    std::vector<std::vector<infinilm::runtime::Tensor>> by_rank;
};
} // namespace infinilm::engine

namespace infinilm::engine::distributed {

inline void bind_dist_config(py::module &m) {
    py::class_<DistConfig>(m, "DistConfig")
        .def(py::init<>(), "Default constructor, empty device list")
        .def(py::init<int>(), py::arg("tp_size"),
             "Constructor with tensor parallel size, auto-assigns device IDs 0..tp_size-1")
        .def(py::init<const std::vector<int> &>(), py::arg("tp_device_ids"),
             "Constructor with explicit device IDs")
        .def_readwrite("tp_device_ids", &DistConfig::tp_device_ids,
                       "List of device IDs used in tensor parallelism")
        .def_readwrite("moe_ep_backend", &DistConfig::moe_ep_backend,
                       "MoE expert-parallel backend")
        .def_readwrite("moe_ep_size", &DistConfig::moe_ep_size,
                       "MoE expert-parallel size")
        .def_readwrite("pp_size", &DistConfig::pp_size,
                       "Pipeline parallel size")
        .def_readwrite("pp_stage", &DistConfig::pp_stage,
                       "Pipeline parallel stage index for this engine")
        .def_readwrite("master_addr", &DistConfig::master_addr,
                       "Address used to bootstrap distributed communication")
        .def_readwrite("master_port", &DistConfig::master_port,
                       "TCP port used to bootstrap distributed communication")
        .def("__repr__", [](const DistConfig &cfg) {
            return std::string(cfg);
        })
        .def("__str__", [](const DistConfig &cfg) {
            return std::string(cfg);
        });
}

} // namespace infinilm::engine::distributed

namespace infinilm::engine {

inline void bind_hook_registry(py::module &m) {
    using infinilm::models::debug_utils::HookRegistry;

    // TODO: HookRegistry should be moved out from Llama-specific bindings to InfiniCore as common utils in future work
    // Bind HookRegistry
    py::class_<HookRegistry, std::shared_ptr<HookRegistry>>(m, "HookRegistry")
        .def(py::init<>())
        .def(
            "register_hook", [](HookRegistry &self, const std::string &name, py::object callback) {
                // Convert Python callable to C++ function
                self.register_hook(name, [callback](const std::string &hook_name, const infinilm::runtime::Tensor &tensor, int layer_idx) {
                    try {
                        // Call Python callback with hook name, tensor, and layer index
                        callback(hook_name, tensor, layer_idx);
                    } catch (const py::error_already_set &e) {
                        // Re-raise Python exception
                        throw;
                    }
                });
            },
            py::arg("name"), py::arg("callback"))
        .def("clear", &HookRegistry::clear)
        .def("has_hooks", &HookRegistry::has_hooks);
}

inline void bind_infer_engine(py::module &m) {
    py::class_<InferEngine, std::shared_ptr<InferEngine>> infer_engine(
        m, "InferEngine", py::release_gil_before_calling_cpp_dtor());
    infer_engine.def_property_readonly("deepseek_v4_raw_ring_rows", &InferEngine::deepseek_v4_raw_ring_rows);
    infer_engine.def_property_readonly("mtp_graph_packed_direct_commit_version", [](const InferEngine &) { return 1; });
    infer_engine.attr("mtp_graph_batch8_version") = 1;
    infer_engine.attr("mtp_graph_packed_draft_version") = 1;
    infer_engine.attr("mtp_graph_packed_draft_reuse_version") = 1;
    infer_engine.def_property_readonly("mtp_eager_packed_direct_commit_version", [](const InferEngine &) { return 1; });
    infer_engine.attr("mtp_draft_cache_only_version") = 1;
    infer_engine.attr("mtp_c3_draft_repair_cache_only_version") = 1;
    infer_engine.attr("mtp_eager_c3_draft_repair_cache_only_version") = 1;
    infer_engine.attr("mtp_cpu_metadata_shadow_version") = 1;
    infer_engine.attr("mtp_shared_compression_plan_version") = 1;
    infer_engine.attr("mtp_scratch_step_version") = 1;
    infer_engine.attr("mtp_scratch_hc_version") = 1;
    infer_engine.attr("mtp_last_logits_version") = 1;
    infer_engine.attr("mtp_k1_graph_seed_version") = 1;
    infer_engine.attr("mtp_graph_fresh_prefill_version") = 1;
    infer_engine.attr("mtp_graph_draft_seed_version") = 1;

    infer_engine
        .def(py::init([](
                          const std::string &config_str,
                          const distributed::DistConfig &dist,
                          infinilm::runtime::Device::Type dev,
                          std::shared_ptr<const infinilm::cache::CacheConfig> cache_cfg,
                          bool enable_graph_compiling,
                          const std::string &attention_backend,
                          std::optional<infinilm::runtime::DataType> kv_cache_dtype,
                          bool use_mla,
                          const std::string &weight_load_mode,
                          bool pre_transpose) {
                 const auto frozen_dist = dist;
                 py::gil_scoped_release release;
                 return std::make_shared<InferEngine>(
                     config_str,
                     frozen_dist,
                     dev,
                     cache_cfg ? cache_cfg.get() : nullptr,
                     enable_graph_compiling,
                     infinilm::backends::parse_attention_backend(attention_backend),
                     kv_cache_dtype,
                     use_mla,
                     weight_load_mode,
                     pre_transpose);
             }),
             py::arg("config_str"),
             py::arg("distributed_config"),
             py::arg("device_type"),
             py::arg("cache_config") = py::none(),
             py::arg("enable_graph_compiling") = false,
             py::arg("attention_backend") = "default",
             py::arg("kv_cache_dtype") = py::none(),
             py::arg("use_mla") = false,
             py::arg("weight_load_mode") = "async",
             py::arg("pre_transpose") = false)
        .def("load_param", &InferEngine::load_param,
             py::arg("name"), py::arg("param"),
             py::call_guard<py::gil_scoped_release>(),
             "Load a parameter tensor into all workers (each worker picks its shard)")
        .def("load_params", &InferEngine::load_params,
             py::arg("params"), py::arg("strict") = true,
             py::call_guard<py::gil_scoped_release>(),
             "Load a batch of parameter tensors into all workers, syncing once per worker")
        .def("state_dict_keyname", &InferEngine::state_dict_keys)
        .def("state_dict", [](InferEngine &self) {
            const auto tensors = [&self] {
                py::gil_scoped_release release;
                return self.state_dict();
            }();
            py::list state_dict_tp_all;
            for (const auto &state_dict_tp : tensors) {
                py::dict result;
                for (const auto &[name, param] : state_dict_tp) {
                    result[py::cast(name)] = infinilm::runtime::Tensor(param);
                }
                state_dict_tp_all.append(result);
            }
            return state_dict_tp_all;
        })
        .def("process_weights_after_loading", &InferEngine::process_weights_after_loading, py::call_guard<py::gil_scoped_release>(), "Process the weights after loading on all workers (e.g., for quantization)")
        .def("forward", [](InferEngine &self, const InferEngine::Input &input) -> InferEngine::Output {
                // IMPORTANT: Release the GIL before calling forward() to allow other Python threads
                // to run concurrently during inference (which may block for a long time).
                // Do NOT remove this — without it, the GIL is held throughout inference and will
                // deadlock or stall any other Python thread (e.g., request handling, scheduling).
                const auto frozen_input = input; // copy native values/properties while GIL still held
                py::gil_scoped_release release;
                return self.forward(frozen_input); }, "Run inference on all ranks with arbitrary arguments")
        .def("reset_cache", [](InferEngine &self, std::shared_ptr<cache::CacheConfig> cfg) { self.reset_cache(cfg ? cfg.get() : nullptr); }, py::arg("cache_config") = py::none(), py::call_guard<py::gil_scoped_release>())
        .def("clone_v4_cache_pages", &InferEngine::clone_v4_cache_pages, py::arg("copies"), py::call_guard<py::gil_scoped_release>(), "Clone leased V4 physical pages to private destinations, then drain all ranks")
        .def("get_kv_cache", &InferEngine::get_kv_cache, py::call_guard<py::gil_scoped_release>(), "Get per-rank kv cache list")
        .def("copy_mamba_state", &InferEngine::copy_mamba_state, py::call_guard<py::gil_scoped_release>(), "Copy one mamba state pool row to another on every rank")
        .def("get_nsa_pool_epoch", [](InferEngine &self) {
            py::gil_scoped_release release;
            return self.get_nsa_pool_epoch(); }, "Readonly native VideoNSA raw-pool lifetime stamp")
        .def("get_cache_config", [](const InferEngine &self) -> std::shared_ptr<cache::CacheConfig> {
            py::gil_scoped_release release;
            return self.get_cache_config(); })
        .def("__repr__", [](const InferEngine &self) { return "<InferEngine: " + std::string(self.get_dist_config()) + ">"; });

    // Immutable, generation-stamped pages. Python caches this value, never
    // admission decisions or effective CPU uploads.
    struct DecodePages {
        std::vector<nsa::Page> pages;
    };
    py::class_<DecodePages, std::shared_ptr<DecodePages>>(infer_engine, "NsaDecodePages")
        .def(py::init([](std::vector<nsa::Page> values) {
            return DecodePages{std::move(values)};
        }));
    using DecodeRow = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                 std::shared_ptr<DecodePages>, std::int64_t>;
    infer_engine.def_static("make_nsa_decode", [](
        std::uint64_t epoch, std::uint64_t page_size, std::uint64_t page_count,
        const std::vector<DecodeRow> &rows,
        std::vector<std::int32_t> past, std::vector<std::int32_t> total,
        std::vector<std::int32_t> offsets, std::vector<std::int32_t> cu,
        const std::vector<std::vector<std::int32_t>> &tables,
        std::vector<std::int64_t> slots) {
        if (tables.empty() || tables.size() != rows.size())
            throw py::value_error("Missing NSA decode tables");
        const size_t n = rows.size(), width = tables.front().size();
        nsa::Snapshot s{epoch, page_size, page_count, {},
                        {std::move(past), std::move(total), std::move(offsets),
                         std::move(cu), {}, width, std::move(slots)}};
        auto &u = s.upload;
        s.rows.reserve(n);
        u.tables.reserve(n * width);
        for (size_t i = 0; i < n; ++i) {
            const auto &[id, rev, p, t, pages, slot] = rows[i];
            if (!pages || tables[i].size() != width)
                throw py::value_error("Invalid NSA decode page row");
            s.rows.push_back({id, rev, p, t, pages->pages, {slot}});
            u.tables.insert(u.tables.end(), tables[i].begin(), tables[i].end());
        }
        if (!nsa::validate(s, u))
            throw py::value_error("NSA fast path requires a single decode token per row");
        // Each tensor owns a private copy independent of the frozen snapshot.
        // The worker still compares the actual upload with the immutable proof.
        auto host = [](const auto &v, runtime::Shape shape, runtime::DataType dtype) {
            using V = std::decay_t<decltype(v)>;
            auto copy = std::make_shared<V>(v);
            return runtime::Tensor::from_blob(copy->data(), shape, dtype,
                runtime::Device(runtime::Device::Type::kCpu), copy);
        };
        auto i32 = runtime::DataType::kInt32;
        auto buffers = py::make_tuple(host(u.past, {n}, i32), host(u.total, {n}, i32),
            host(u.offsets, {n+1}, i32), host(u.cu, {n+1}, i32),
            host(u.tables, {n, width}, i32), host(u.slots, {n}, runtime::DataType::kInt64));
        return py::make_tuple(std::move(s), buffers);
    });
    using NsaRowValue = std::tuple<std::uint64_t, std::uint64_t, std::uint64_t, std::uint64_t,
                                   std::vector<nsa::Page>, std::vector<std::int64_t>>;
    py::class_<nsa::Snapshot>(infer_engine, "NsaOwnerSnapshot")
        .def(py::init([](std::uint64_t epoch, std::uint64_t page_size, std::uint64_t page_count,
                         const std::vector<NsaRowValue> &rows,
                         const std::vector<std::int32_t> &past, const std::vector<std::int32_t> &total,
                         const std::vector<std::int32_t> &offsets, const std::vector<std::int32_t> &cu,
                         const std::vector<std::vector<std::int32_t>> &tables,
                         const std::vector<std::int64_t> &slots) {
            nsa::Snapshot s{epoch, page_size, page_count, {}, {past, total, offsets, cu, {}, 0, slots}};
            for (const auto &r : rows) {
                s.rows.push_back({std::get<0>(r), std::get<1>(r), std::get<2>(r),
                                  std::get<3>(r), std::get<4>(r), std::get<5>(r)});
            }
            if (tables.empty() || tables.size() != rows.size()) {
                throw py::value_error("NSA table rows missing");
            }
            s.upload.table_width = tables.front().size();
            for (const auto &t : tables) {
                if (t.size() != s.upload.table_width) {
                    throw py::value_error("NSA table is not rectangular");
                }
                s.upload.tables.insert(s.upload.tables.end(), t.begin(), t.end());
            }
            nsa::validate(s, s.upload);
            return s; // no py::object, Tensor or borrowed CPU pointer survives
        }));

    py::class_<InfinilmModel::SpeculativeRequest>(infer_engine, "_SpeculativeRequest")
        .def(py::init([](int64_t remaining_tokens, std::vector<int64_t> eos_token_ids) {
                 return InfinilmModel::SpeculativeRequest{remaining_tokens, std::move(eos_token_ids)};
             }),
             py::arg("remaining_tokens"), py::arg("eos_token_ids"));
    py::class_<InfinilmModel::SpeculativeRound>(infer_engine, "_SpeculativeRound")
        .def(py::init([](size_t draft_tokens, std::vector<InfinilmModel::SpeculativeRequest> requests) {
                 return InfinilmModel::SpeculativeRound{draft_tokens, std::move(requests)};
             }),
             py::arg("draft_tokens"), py::arg("requests"));

    py::class_<InferEngine::Input>(infer_engine, "Input")
        .def(
            py::init([](
                         std::optional<infinilm::runtime::Tensor> input_ids,
                         std::optional<infinilm::runtime::Tensor> position_ids,
                         std::optional<infinilm::runtime::Tensor> past_sequence_lengths,
                         std::optional<infinilm::runtime::Tensor> total_sequence_lengths,
                         std::optional<infinilm::runtime::Tensor> input_offsets,
                         std::optional<infinilm::runtime::Tensor> cu_seqlens,
                         std::optional<infinilm::runtime::Tensor> block_tables,
                         std::optional<infinilm::runtime::Tensor> ratio4_block_tables,
                         std::optional<infinilm::runtime::Tensor> ratio128_block_tables,
                         std::optional<infinilm::runtime::Tensor> state4_block_tables,
                         std::optional<infinilm::runtime::Tensor> state128_block_tables,
                         std::optional<infinilm::runtime::Tensor> slot_mapping,
                         std::optional<infinilm::runtime::Tensor> mamba_init_state_indices,
                         std::optional<infinilm::runtime::Tensor> mamba_final_state_indices,
                         std::optional<std::vector<infinilm::runtime::Tensor>> pixel_values,
                         std::optional<std::vector<infinilm::runtime::Tensor>> image_bound,
                         std::optional<std::vector<infinilm::runtime::Tensor>> tgt_sizes,
                         std::optional<std::vector<infinilm::runtime::Tensor>> image_grid_thw,
                         std::optional<std::vector<size_t>> image_req_ids,
                         std::optional<std::vector<size_t>> visual_token_ranges,
                         std::optional<infinilm::runtime::Tensor> target_hidden_states,
                         bool sample_all_positions,
                         py::kwargs kwargs) {
                InferEngine::Input input{
                    std::move(input_ids),
                    std::move(position_ids),
                    std::move(past_sequence_lengths),
                    std::move(total_sequence_lengths),
                    std::move(input_offsets),
                    std::move(cu_seqlens),
                    std::move(block_tables),
                    std::move(ratio4_block_tables),
                    std::move(ratio128_block_tables),
                    std::move(state4_block_tables),
                    std::move(state128_block_tables),
                    std::move(slot_mapping),
                    std::move(mamba_init_state_indices),
                    std::move(mamba_final_state_indices),
                    std::move(pixel_values),
                    std::move(image_bound),
                    std::move(tgt_sizes),
                    std::move(image_grid_thw),
                    std::move(image_req_ids),
                    std::move(visual_token_ranges),
                    std::move(target_hidden_states),
                    sample_all_positions,
                };
                // Explicit defaults
                input.temperature = 1.0f;
                input.top_p = 1.0f;
                input.top_k = 1;

                // Allowed keyword arguments
                static const std::unordered_set<std::string> allowed_kwargs = {
                    "temperature",
                    "top_p",
                    "top_k",
                    "random_values",
                    "sampling_rows",
                    "nsa_owner_snapshot",
                    "fuse_mtp_draft",
                    "mtp_prefill_next_tokens",
                    "fuse_mtp_refresh",
                    "fuse_packed_mtp_proposal",
                    "packed_proposal_input",
                    "return_draft_hidden_states",
                    "rollback_v4_cache",
                    "target_hidden_states_by_rank",
                    "target_hidden_segments_by_rank",
                    "mtp_draft_cache_only",
                    "mtp_eager_c3_draft_repair_cache_only",
                    "mtp_cpu_metadata_shadow",
                    "mtp_shared_compression_plan",
                    "mtp_scratch_step",
                    "mtp_last_logits",
                    "mtp_graph_direct_commit",
                    "mtp_eager_packed_direct_commit",
                    "mtp_graph_fresh_prefill",
                    "mtp_graph_draft_seed",
                    "diffusion_preview",
                    "diffusion_expert_budget",
                };

                for (auto &item : kwargs) {
                    const std::string key = py::cast<std::string>(item.first);

                    if (allowed_kwargs.find(key) == allowed_kwargs.end()) {
                        throw py::value_error(
                            "InferEngine.Input got an unexpected keyword argument '" + key + "'");
                    }

                    if (key == "diffusion_expert_budget") {
                        input.diffusion_expert_budget = py::cast<bool>(item.second);
                    } else if (key == "diffusion_preview") {
                        input.diffusion_preview = py::cast<bool>(item.second);
                    } else if (key == "temperature") {
                        input.temperature = py::cast<float>(item.second);
                    } else if (key == "top_p") {
                        input.top_p = py::cast<float>(item.second);
                    } else if (key == "top_k") {
                        input.top_k = py::cast<int>(item.second);
                    } else if (key == "random_values") {
                        if (!item.second.is_none()) {
                            input.random_values = py::cast<std::vector<float>>(item.second);
                        }

                    } else if (key == "nsa_owner_snapshot") {
                        if (!item.second.is_none()) {
                            input.nsa_owner_snapshot = py::cast<nsa::Snapshot>(item.second);
                        }
                    } else if (key == "sampling_rows") {
                        if (!item.second.is_none()) {
                            input.sampling_rows = py::cast<std::vector<std::tuple<float, float, int>>>(item.second);
                        }
                    } else if (key == "return_draft_hidden_states") {
                        input.return_draft_hidden_states = py::cast<bool>(item.second);
                    } else if (key == "rollback_v4_cache") {
                        input.rollback_v4_cache = py::cast<bool>(item.second);
                    } else if (key == "mtp_draft_cache_only") {
                        input.mtp_draft_cache_only = py::cast<bool>(item.second);
                    } else if (key == "mtp_eager_c3_draft_repair_cache_only") {
                        input.mtp_eager_c3_draft_repair_cache_only = py::cast<bool>(item.second);
                    } else if (key == "mtp_cpu_metadata_shadow" || key == "mtp_shared_compression_plan") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error(key + " must be a bool");
                        }
                        auto &flag = key == "mtp_cpu_metadata_shadow"
                                       ? input.mtp_cpu_metadata_shadow
                                       : input.mtp_shared_compression_plan;
                        flag = py::cast<bool>(item.second);
                    } else if (key == "mtp_scratch_step") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_scratch_step must be a bool");
                        }
                        input.mtp_scratch_step = py::cast<bool>(item.second);
                    } else if (key == "mtp_last_logits") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_last_logits must be a bool");
                        }
                        input.mtp_last_logits = py::cast<bool>(item.second);
                    } else if (key == "mtp_graph_direct_commit") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_graph_direct_commit must be a bool");
                        }
                        input.mtp_graph_direct_commit = py::cast<bool>(item.second);
                    } else if (key == "mtp_eager_packed_direct_commit") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_eager_packed_direct_commit must be a bool");
                        }
                        input.mtp_eager_packed_direct_commit = py::cast<bool>(item.second);
                    } else if (key == "mtp_graph_fresh_prefill") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_graph_fresh_prefill must be a bool");
                        }
                        input.mtp_graph_fresh_prefill = py::cast<bool>(item.second);
                    } else if (key == "mtp_graph_draft_seed") {
                        if (!py::isinstance<py::bool_>(item.second)) {
                            throw py::value_error("mtp_graph_draft_seed must be a bool");
                        }
                        input.mtp_graph_draft_seed = py::cast<bool>(item.second);
                    } else if (key == "target_hidden_states_by_rank" && !item.second.is_none()) {
                        input.target_hidden_states_by_rank = py::cast<std::vector<infinilm::runtime::Tensor>>(item.second);
                    } else if (key == "target_hidden_segments_by_rank" && !item.second.is_none()) {
                        if (py::isinstance<infinilm::engine::MtpHiddenPack>(item.second)) {
                            input.target_hidden_segments_by_rank = py::cast<const infinilm::engine::MtpHiddenPack &>(item.second).by_rank;
                        } else {
                            input.target_hidden_segments_by_rank = py::cast<std::vector<std::vector<infinilm::runtime::Tensor>>>(item.second);
                        }
                    } else if (key == "fuse_mtp_draft") {
                        input.fuse_mtp_draft = py::cast<bool>(item.second);
                    } else if (key == "mtp_prefill_next_tokens" && !item.second.is_none()) {
                        input.mtp_prefill_next_tokens = py::cast<std::vector<int64_t>>(item.second);
                    } else if (key == "fuse_mtp_refresh") {
                        input.fuse_mtp_refresh = py::cast<bool>(item.second);
                    } else if (key == "fuse_packed_mtp_proposal") {
                        input.fuse_packed_mtp_proposal = py::cast<bool>(item.second);
                    } else if (key == "packed_proposal_input" && !item.second.is_none()) {
                        input.packed_proposal_input = std::make_shared<InferEngine::Input>(
                            py::cast<const InferEngine::Input &>(item.second));
                    }
                }

                return input;
            }),
            py::arg("input_ids") = std::nullopt,
            py::arg("position_ids") = std::nullopt,
            py::arg("past_sequence_lengths") = std::nullopt,
            py::arg("total_sequence_lengths") = std::nullopt,
            py::arg("input_offsets") = std::nullopt,
            py::arg("cu_seqlens") = std::nullopt,
            py::arg("block_tables") = std::nullopt,
            py::arg("ratio4_block_tables") = std::nullopt,
            py::arg("ratio128_block_tables") = std::nullopt,
            py::arg("state4_block_tables") = std::nullopt,
            py::arg("state128_block_tables") = std::nullopt,
            py::arg("slot_mapping") = std::nullopt,
            py::arg("mamba_init_state_indices") = std::nullopt,
            py::arg("mamba_final_state_indices") = std::nullopt,
            py::arg("pixel_values") = std::nullopt,
            py::arg("image_bound") = std::nullopt,
            py::arg("tgt_sizes") = std::nullopt,
            py::arg("image_grid_thw") = std::nullopt,
            py::arg("image_req_ids") = std::nullopt,
            py::arg("visual_token_ranges") = std::nullopt,
            py::arg("target_hidden_states") = std::nullopt,
            py::arg("sample_all_positions") = false)
        .def("set_dspark", [](InferEngine::Input &input, DSparkRows rows, int budget, bool graph, std::vector<DSparkWeights> shards, std::vector<size_t> keep, bool streaming) {
            input.dspark = {true, graph, budget, std::move(rows), {}, std::move(keep), streaming};
            if (!shards.empty()) {
                if (shards.size() != 8) {
                    throw std::invalid_argument("Expected eight DSpark shards");
                }
                input.dspark.shards = std::make_shared<const std::vector<DSparkWeights>>(std::move(shards));
            }
        })
        .def_readwrite("input_ids", &InferEngine::Input::input_ids)
        .def_readwrite("position_ids", &InferEngine::Input::position_ids)
        .def_readwrite("past_sequence_lengths", &InferEngine::Input::past_sequence_lengths)
        .def_readwrite("total_sequence_lengths", &InferEngine::Input::total_sequence_lengths)
        .def_readwrite("input_offsets", &InferEngine::Input::input_offsets)
        .def_readwrite("cu_seqlens", &InferEngine::Input::cu_seqlens)
        .def_readwrite("block_tables", &InferEngine::Input::block_tables)
        .def_readwrite("ratio4_block_tables", &InferEngine::Input::ratio4_block_tables)
        .def_readwrite("ratio128_block_tables", &InferEngine::Input::ratio128_block_tables)
        .def_readwrite("state4_block_tables", &InferEngine::Input::state4_block_tables)
        .def_readwrite("state128_block_tables", &InferEngine::Input::state128_block_tables)
        .def_readwrite("slot_mapping", &InferEngine::Input::slot_mapping)
        .def_readwrite("mamba_init_state_indices", &InferEngine::Input::mamba_init_state_indices)
        .def_readwrite("mamba_final_state_indices", &InferEngine::Input::mamba_final_state_indices)
        .def_readwrite("pixel_values", &InferEngine::Input::pixel_values)
        .def_readwrite("image_bound", &InferEngine::Input::image_bound)
        .def_readwrite("tgt_sizes", &InferEngine::Input::tgt_sizes)
        .def_readwrite("image_grid_thw", &InferEngine::Input::image_grid_thw)
        .def_readwrite("image_req_ids", &InferEngine::Input::image_req_ids)
        .def_readwrite("visual_token_ranges", &InferEngine::Input::visual_token_ranges)
        .def_readwrite("target_hidden_states", &InferEngine::Input::target_hidden_states)
        .def_readwrite("fuse_mtp_draft", &InferEngine::Input::fuse_mtp_draft)
        .def_readwrite("fuse_mtp_refresh", &InferEngine::Input::fuse_mtp_refresh)
        .def_readwrite("fuse_packed_mtp_proposal", &InferEngine::Input::fuse_packed_mtp_proposal)
        .def_readwrite("sample_all_positions", &InferEngine::Input::sample_all_positions)
        .def_readwrite("_speculative_round", &InferEngine::Input::speculative_round)
        .def_readwrite("_sampled_logits_only", &InferEngine::Input::sampled_logits_only)
        .def_readwrite("diffusion_preview", &InferEngine::Input::diffusion_preview)
        .def_readwrite("diffusion_expert_budget", &InferEngine::Input::diffusion_expert_budget)
        .def_readwrite("temperature", &InferEngine::Input::temperature)
        .def_readwrite("top_k", &InferEngine::Input::top_k)
        .def_readwrite("top_p", &InferEngine::Input::top_p)
        .def_readwrite("random_values", &InferEngine::Input::random_values)
        .def_readwrite("sampling_rows", &InferEngine::Input::sampling_rows);

    py::class_<InferEngine::Output>(infer_engine, "Output")
        .def_readonly("dspark_rows", &InferEngine::Output::dspark_rows)
        .def_readwrite("output_ids", &InferEngine::Output::output_ids, "Sampled token IDs")
        .def_readwrite("logits", &InferEngine::Output::logits, "Raw logits tensor")
        .def_readwrite("hidden_states", &InferEngine::Output::hidden_states, "Raw hidden states tensor")
        .def_property_readonly("speculative_counts", [](const InferEngine::Output &output) {
            return py::make_tuple(output.speculative_counts.accepted, output.speculative_counts.proposed);
        })
        .def_readonly("mtp_valid_counts", &InferEngine::Output::mtp_valid_counts)
        .def_readwrite("draft_ids", &InferEngine::Output::draft_ids, "Fused MTP draft token IDs")
        .def_readonly("hidden_states_by_rank", &InferEngine::Output::hidden_states_by_rank)
        .def_readonly("mtp_prefill_seeds_by_rank", &InferEngine::Output::mtp_prefill_seeds_by_rank)
        .def_readonly("mtp_draft_cache_only_used", &InferEngine::Output::mtp_draft_cache_only_used)
        .def_readonly("mtp_cpu_metadata_shadow_used", &InferEngine::Output::mtp_cpu_metadata_shadow_used)
        .def_readonly("mtp_shared_compression_plan_used", &InferEngine::Output::mtp_shared_compression_plan_used)
        .def_readonly("mtp_last_logits_used", &InferEngine::Output::mtp_last_logits_used)
        .def_property_readonly("execution_report", [](const InferEngine::Output &output) {
            py::dict result;
            const auto *graph = output.graph_execution ? &*output.graph_execution : nullptr;
            const size_t device_segments = graph ? graph->device_graph_segments : 0;
            const size_t host_segments = graph ? graph->host_segments : 0;
            const size_t eager_steps = graph ? graph->eager_model_steps : 0;
            result["mode"] = graph == nullptr                       ? "eager"
                           : device_segments == 0                   ? "host_replay"
                           : host_segments == 0 && eager_steps == 0 ? "device_graph"
                                                                    : "mixed_graph";
            result["device_graph_segments"] = device_segments;
            result["host_segments"] = host_segments;
            if (eager_steps) {
                result["eager_model_steps"] = eager_steps;
            }
            result["operator_count"] = graph ? graph->operator_count : 0;
            result["fallback_reason"] = graph ? graph->fallback_reason : output.eager_reason;
            if (graph && graph->mtp_graph_plan) {
                result["mtp_graph_plan"] = graph->mtp_graph_plan;
                result["mtp_c128_state_only"] = graph->mtp_c128_state_only;
                result["mtp_flashmla_schedules_prepared"] = graph->mtp_flashmla_schedules_prepared;
            }
            if (const auto &receipt = output.mtp_eager_target_receipt) {
                result["mtp_eager_packed_direct_commit"] = true;
                result["mtp_eager_packed_target_collectives_used"] = receipt->packed_collectives;
                result["mtp_eager_shared_target_plan_used"] = receipt->shared_plan;
                result["mtp_eager_packed_mhc_pre_used"] = receipt->packed_mhc_pre;
                result["mtp_eager_short_c4_index_used"] = receipt->short_c4_index;
            }
            if (!output.mtp_graph_direct_rank_reports.empty()) {
                py::list rank_reports;
                for (size_t rank = 0; rank < output.mtp_graph_direct_rank_reports.size(); ++rank) {
                    const auto &report = output.mtp_graph_direct_rank_reports[rank];
                    py::dict entry;
                    entry["rank"] = rank;
                    entry["device_graph_segments"] = report.device_graph_segments;
                    entry["host_segments"] = report.host_segments;
                    entry["operator_count"] = report.operator_count;
                    if (report.mtp_graph_plan) {
                        entry["mtp_graph_plan"] = report.mtp_graph_plan;
                        entry["mtp_packed_mhc_calls"] = report.mtp_packed_mhc_calls;
                        entry["mtp_c128_state_only"] = report.mtp_c128_state_only;
                        entry["mtp_flashmla_schedules_prepared"] = report.mtp_flashmla_schedules_prepared;
                    }
                    rank_reports.append(std::move(entry));
                }
                result["mtp_graph_direct_rank_reports"] = std::move(rank_reports);
            }
            return result;
        });
}

} // namespace infinilm::engine
