-- Explicit include inputs let a provisioned environment supply system or pip
-- installed pybind11 headers without re-downloading the pinned xrepo package.
-- Leaving PYBIND11_INCLUDE unset preserves the default managed-package path.
-- PYTHON_INCLUDE_DIR is consumed only in explicit-header mode and supplies the
-- matching interpreter headers.
local PYBIND11_INCLUDE = os.getenv("PYBIND11_INCLUDE")
local PYTHON_INCLUDE_DIR = os.getenv("PYTHON_INCLUDE_DIR")
if PYBIND11_INCLUDE and not os.isdir(PYBIND11_INCLUDE) then
    raise("PYBIND11_INCLUDE does not exist: " .. PYBIND11_INCLUDE)
end
if PYTHON_INCLUDE_DIR and not os.isdir(PYTHON_INCLUDE_DIR) then
    raise("PYTHON_INCLUDE_DIR does not exist: " .. PYTHON_INCLUDE_DIR)
end
if not PYBIND11_INCLUDE then
    add_requires("pybind11 3.0.4", {system = false})
end

-- Core owns SDK builds; LM consumes an explicitly installed prefix.
local INFINI_ROOT = os.getenv("INFINI_ROOT")
if not INFINI_ROOT or INFINI_ROOT == "" then
    raise("INFINI_ROOT is required. Build the pinned stack using third_party/InfiniCore/README.md, then set INFINI_ROOT to its installed prefix.")
end
local CUDA_ROOT = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
local NEUWARE_ROOT = os.getenv("NEUWARE_HOME") or "/usr/local/neuware"
local KUNLUN_HOME = os.getenv("KUNLUN_HOME") or ""
local KUNLUN_XRE_ROOT = ""
if KUNLUN_HOME ~= "" then
    if os.isdir(KUNLUN_HOME .. "/xre/include") then
        KUNLUN_XRE_ROOT = KUNLUN_HOME .. "/xre"
    else
        KUNLUN_XRE_ROOT = KUNLUN_HOME
    end
end
local ASCEND_ROOT = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME") or os.getenv("ASCEND_HOME") or "/usr/local/Ascend/ascend-toolkit/latest"
local MUSA_ROOT =
    os.getenv("MUSA_ROOT")
    or os.getenv("MUSA_HOME")
    or os.getenv("MUSA_PATH")
    or "/usr/local/musa"
local TORCH_LIB = os.getenv("TORCH_LIB")
set_toolchains("gcc")

-- A build configured with `-m release` does not gain optimization unless the
-- project selects a mode rule or optimization explicitly. Keep symbols for
-- runtime diagnostics while optimizing every production target.
if is_mode("release") then
    set_optimize("fastest")
end

option("cxx11-abi")
    set_default(nil)
    set_showmenu(true)
    set_description("Set _GLIBCXX_USE_CXX11_ABI to match PyTorch and the installed Infini stack")
    set_values("0", "1")
option_end()

local cxx11_abi = os.getenv("INFINILM_CXX11_ABI")
if not cxx11_abi or cxx11_abi == "" then
    cxx11_abi = get_config("cxx11-abi")
    -- xmake stores command-line 0/1 option values as Lua booleans.
    if cxx11_abi == false then
        cxx11_abi = "0"
    elseif cxx11_abi == true then
        cxx11_abi = "1"
    end
end
if cxx11_abi and cxx11_abi ~= "" then
    if cxx11_abi ~= "0" and cxx11_abi ~= "1" then
        raise("INFINILM_CXX11_ABI must be 0 or 1")
    end
    add_defines("_GLIBCXX_USE_CXX11_ABI=" .. cxx11_abi)
end

-- Add spdlog from third_party directory
add_includedirs("third_party/spdlog/include")
add_includedirs("third_party/json/single_include/")
-- Kunlun SDK headers must precede the default /usr/local/cuda include: on
-- images where both exist, "cublas_api.h" otherwise resolves to the CUDA
-- header instead of the XPU xBLAS one.
if KUNLUN_XRE_ROOT ~= "" and os.isdir(KUNLUN_XRE_ROOT .. "/include") then
    add_includedirs(KUNLUN_XRE_ROOT .. "/include")
    add_linkdirs(KUNLUN_XRE_ROOT .. "/so")
end
if KUNLUN_HOME ~= "" then
    for _, sub in ipairs({"xhpc/xdnn/include", "xhpc/xblas/include"}) do
        local dir = KUNLUN_HOME .. "/" .. sub
        if os.isdir(dir) then
            add_includedirs(dir)
        end
    end
end
if os.isdir(CUDA_ROOT .. "/include") then
    add_includedirs(CUDA_ROOT .. "/include")
end
if os.isdir(NEUWARE_ROOT .. "/include") then
    add_includedirs(NEUWARE_ROOT .. "/include")
    add_linkdirs(NEUWARE_ROOT .. "/lib64")
end
if os.isdir(ASCEND_ROOT .. "/include") then
    add_includedirs(ASCEND_ROOT .. "/include")
    add_linkdirs(ASCEND_ROOT .. "/lib64")
end
if os.isdir(MUSA_ROOT .. "/include") then
    add_includedirs(MUSA_ROOT .. "/include")
    add_linkdirs(MUSA_ROOT .. "/lib", MUSA_ROOT .. "/lib64")
end

target("infinilm_runtime")
    set_default(false)
    set_kind("shared")
    set_languages("cxx17")
    if not is_plat("windows") then
        add_cxflags("-fPIC")
    end

    add_includedirs("csrc", { public = true })
    add_includedirs(INFINI_ROOT .. "/include", { public = true })
    add_includedirs(INFINI_ROOT .. "/include/infiniccl", { public = true })

    -- InfiniRT's generated public header only declares graph capture/replay
    -- types and functions for runtimes that implement them (CUDA etc. do,
    -- Kunlun XRE does not). Probe by compiling a small snippet with xmake's
    -- built-in compiler checker instead of reading files at description time:
    -- os.readfile is unavailable in xmake 3.1's description sandbox and
    -- filesystem/grep probes are not portable across hosts.
    on_config(function (target)
        local graph_probe = [[
#include <infini/rt.h>
void infinilm_graph_capability_probe() {
    infini::rt::runtime::Graph *graph = nullptr;
    infini::rt::runtime::GraphExec *exec = nullptr;
    auto mode = infini::rt::runtime::StreamCaptureMode::kStreamCaptureModeRelaxed;
    (void)graph;
    (void)exec;
    (void)mode;
}
]]
        if target:check_cxxsnippets(graph_probe, {trylink = false}) then
            target:add("defines", "USE_INFINIRT_GRAPH")
        end
    end)

    add_linkdirs(INFINI_ROOT .. "/lib", INFINI_ROOT .. "/lib64", { public = true })
    if is_plat("linux") then
        add_rpathdirs("$ORIGIN")
        -- A shared-library link otherwise tolerates missing provider symbols
        -- and only fails later at native executable link or Python import.
        -- Shared targets consume shflags; ldflags only affect binary links.
        add_shflags("-Wl,--no-undefined", {force = true})
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path")
    end
    add_links("infiniops", "infiniccl", "infinirt", { public = true })

    add_files("csrc/runtime/*.cc")
    add_files("csrc/runtime/tensor/*.cc")
    add_files("csrc/execution/trace/op_trace.cc")
    add_files("csrc/execution/graph/graph.cc")

    set_installdir("python/infinilm/_lib")
    on_install(function (target)
        os.mkdir(target:installdir())
        os.cp(target:targetfile(), target:installdir())
    end)
target_end()

target("_infinilm")
    if PYBIND11_INCLUDE then
        add_includedirs(PYBIND11_INCLUDE)
        if PYTHON_INCLUDE_DIR then
            add_includedirs(PYTHON_INCLUDE_DIR)
        end
    else
        add_packages("pybind11")
    end
    set_default(false)
    add_rules("python.module", {soabi = true})
    set_languages("cxx17")
    set_kind("shared")

    add_deps("infinilm_runtime")

    if is_plat("linux") then
        add_rpathdirs("$ORIGIN/infinilm/_lib")
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path/infinilm/_lib")
    end

    add_includedirs("csrc")
    add_includedirs(INFINI_ROOT .. "/include")
    add_includedirs(INFINI_ROOT .. "/include/infiniccl")

    -- Ops headers instantiate CPU fallback kernels in this target; openmp
    -- parallels the checkpoint-loading casts and avoids a serial host path.
    if not is_plat("windows") then
        add_cxflags("-fopenmp")
        add_ldflags("-fopenmp")
    end

    add_files("csrc/**.cpp|runtime/**.cpp")
    add_files("csrc/**.cc|runtime/**.cc|execution/graph/graph.cc|execution/trace/op_trace.cc")

    set_installdir("python")
    on_install(function (target)
        os.mkdir(target:installdir())
        os.cp(target:targetfile(), target:installdir())
    end)

target_end()

target("test_rank_barrier")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_includedirs("csrc/engine")
    add_files("test/native/rank_barrier_test.cpp")
    add_files("csrc/engine/rank_barrier.cpp")
    if is_plat("linux") then
        add_syslinks("pthread")
    end
target_end()

for _, name in ipairs({"operator_tuning", "tensor_empty_view", "paged_input_copy"}) do
    target("test_" .. name)
        set_default(false)
        set_kind("binary")
        set_languages("cxx17")
        add_deps("infinilm_runtime")
        add_includedirs("csrc")
        add_files("test/native/" .. name .. "_test.cpp")
        if is_plat("linux") then
            add_syslinks("pthread")
        end
    target_end()
end

target("test_post_load_traversal")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_deps("infinilm_runtime")
    add_includedirs("csrc")
    add_files("test/native/post_load_traversal_test.cpp")
    add_files("csrc/weights/weights.cpp", "csrc/layers/embedding/embedding.cpp")
    add_files("csrc/layers/normalization/*.cpp")
    add_files("csrc/models/infinilm_model.cpp", "csrc/models/models_registry.cpp", "csrc/models/model_factory.cpp")
    add_files("csrc/models/minicpm4/minicpm4_for_causal_lm.cpp")
    add_files("csrc/cache/kv_cache.cpp")
    add_files("csrc/layers/linear/*.cpp", "csrc/layers/mlp/mlp.cpp")
    add_files("csrc/layers/attention/attention.cpp", "csrc/layers/attention/backends/*.cpp")
    add_files("csrc/layers/attention/kv_cache_quant_params.cpp")
    add_files("csrc/layers/rotary_embedding/*.cpp", "csrc/layers/quantization/kv_quant.cpp")
    add_files("csrc/config/model_config.cpp", "csrc/config/quant_config.cpp")
    add_files("csrc/layers/quantization/base_quantization.cpp", "csrc/layers/quantization/none_quantization.cpp")
    add_files("csrc/layers/quantization/awq.cpp", "csrc/layers/quantization/gptq.cpp")
    add_files("csrc/layers/quantization/w4_execution.cpp", "csrc/layers/quantization/w4_marlin_adapter.cpp")
    add_files("csrc/engine/distributed/communication_group.cpp",
              "csrc/engine/distributed/tcp_rendezvous.cpp",
              "csrc/engine/distributed/dist_config.cpp")
    if is_plat("linux") then
        add_syslinks("pthread")
    end
target_end()

target("test_parallel_topology")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_files("test/native/parallel_topology_test.cpp",
              "csrc/engine/distributed/dist_config.cpp")
target_end()
