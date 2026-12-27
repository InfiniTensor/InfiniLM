add_requires("pybind11")

set_toolchains("gcc")

option("cxx11-abi")
    set_default(nil)
    set_showmenu(true)
    set_description("Set _GLIBCXX_USE_CXX11_ABI to match the installed InfiniCore")
    set_values("0", "1")
option_end()

local cxx11_abi = os.getenv("INFINILM_CXX11_ABI") or get_config("cxx11-abi")
if cxx11_abi and cxx11_abi ~= "" then
    if cxx11_abi ~= "0" and cxx11_abi ~= "1" then
        raise("INFINILM_CXX11_ABI must be 0 or 1")
    end
    add_defines("_GLIBCXX_USE_CXX11_ABI=" .. cxx11_abi)
end

-- Add spdlog from third_party directory
add_includedirs("third_party/spdlog/include")
add_includedirs("third_party/json/single_include/")

option("ivcore11-w2-decode")
    set_default(false)
    set_showmenu(true)
    set_description("Use the Qwen3 MoE TP16 INT8 down projection for Iluvatar decode")
option_end()

option("ivcore11-gate-decode")
    set_default(false)
    set_showmenu(true)
    set_description("Enable Qwen3 TP16 INT8 gate and down projections for Iluvatar decode")
option_end()

rule("ivcore11")
    set_extensions(".ivcore")
    on_buildcmd_file(function (target, batchcmds, sourcefile)
        local corex = os.getenv("CUDA_HOME") or "/usr/local/corex"
        local objectfile = target:objectfile(sourcefile)
        table.insert(target:objectfiles(), objectfile)
        batchcmds:mkdir(path.directory(objectfile))
        batchcmds:vrunv(path.join(corex, "bin/clang++"), {
            "-std=c++17", "-O3", "-fPIC", "--cuda-path=" .. corex,
            "--cuda-gpu-arch=ivcore11", "-x", "ivcore", "-c", sourcefile, "-o", objectfile
        })
        batchcmds:add_depfiles(sourcefile)
        batchcmds:set_depmtime(os.mtime(objectfile))
        batchcmds:set_depcache(target:dependfile(objectfile))
    end)
rule_end()

target("_infinilm")
    if has_config("ivcore11-w2-decode") or has_config("ivcore11-gate-decode") then
        add_defines("INFINILM_IVCORE11_W2_DECODE")
        add_rules("ivcore11")
        add_files("csrc/models/qwen3_moe/qwen3_moe_down.ivcore")
        if has_config("ivcore11-gate-decode") then
            add_defines("INFINILM_IVCORE11_GATE_DECODE")
            add_files("csrc/models/qwen3_moe/qwen3_moe_gate.ivcore")
        end
        add_linkdirs(path.join(os.getenv("CUDA_HOME") or "/usr/local/corex", "lib64"))
        add_links("cudart")
    end
    add_packages("pybind11")
    set_default(false)
    add_rules("python.library", {soabi = true})
    set_languages("cxx17")
    set_kind("shared")

    local INFINI_ROOT = os.getenv("INFINI_ROOT") or (os.getenv(is_host("windows") and "HOMEPATH" or "HOME") .. "/.infini")

    -- add_includedirs("csrc", { public = false })
    -- add_includedirs("csrc/pybind11", { public = false })
    add_includedirs(INFINI_ROOT.."/include", { public = true })
    -- spdlog is already included globally via add_includedirs at the top

    add_linkdirs(INFINI_ROOT.."/lib")
    add_links("infinicore_cpp_api", "infiniop", "infinirt", "infiniccl")

    -- Add C++ sources
    add_files("csrc/**.cpp")
    add_files("csrc/**.cc")
    if is_mode("release") then add_files("csrc/models/deepseek_v4/deepseek_v4_attention.cpp", {cxxflags = "-O3"}) end

    set_installdir("python/infinilm")
target_end()

-- Optional CoreX ivcore11 kernels loaded by KernelLib next to _infinilm.
target("dsv4_kernels")
    set_default(false)
    set_kind("shared")
    set_installdir("python/infinilm")
    on_build(function (target)
        local corex = os.getenv("CUDA_HOME") or "/usr/local/corex"
        os.mkdir(target:targetdir())
        os.vrunv(path.join(corex, "bin/clang++"), {
            "-std=c++17", "-O3", "-fPIC", "-shared", "-Wl,-z,defs",
            "--cuda-path=" .. corex, "--cuda-gpu-arch=ivcore11",
            "-x", "ivcore", "csrc/models/deepseek_v4/deepseek_v4_kernels.cu",
            "-L" .. path.join(corex, "lib64"), "-lcudart", "-o", target:targetfile()
        })
    end)
target_end()
