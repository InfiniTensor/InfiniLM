# CMake 构建

InfiniLM 使用 CMake 3.24+ 和 C++17 编译器。依赖栈由 InfiniCore 的固定
子模块独立构建；LM 只消费一个 `INFINI_ROOT`，不自动下载或重建 SDK。

## Python 安装

```bash
git submodule update --init --recursive
export INFINI_ROOT=/absolute/path/to/installed-prefix
export INFINILM_CXX11_ABI=0 # 按 SDK 的 libstdc++ ABI 设置为 0 或 1
export CMAKE_BUILD_PARALLEL_LEVEL=6
python -m pip install 'cmake>=3.24' 'pybind11>=3.0.4,<4' 'setuptools>=64'
python -m pip install -e . --no-build-isolation
```

普通 wheel 构建也使用同一入口：`python -m pip wheel . --no-deps`。
默认构建隔离会安装 `pyproject.toml` 中的构建依赖。使用
`--no-build-isolation` 时，需要自行准备这些依赖。

已有 xmake 离线环境可沿用 `PYBIND11_INCLUDE`，指向包含
`pybind11/pybind11.h` 的目录。此时 CMake 直接使用头文件，跳过 pybind11
包查找，仍根据当前 Python 解释器生成扩展后缀。请自行确认头文件版本与
`pyproject.toml` 兼容。若 Python 开发头文件也在独立目录，可用
`PYTHON_INCLUDE_DIR` 指向包含 `Python.h` 的目录。下面的命令适用于已设置
`PYBIND11_PREFIX` 且当前 Python 能定位开发头文件的环境。

```bash
export PYBIND11_INCLUDE="$PYBIND11_PREFIX/include"
export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
python -m pip wheel . --no-deps --no-build-isolation
```

`CMAKE_BUILD_TYPE` 默认为 `Release`；`CMAKE_ARGS` 接收额外 CMake 参数。
SDK 前缀、Python 解释器、ABI 和 Python 构建开关由安装入口显式传入。
安装继续执行 SDK 依赖、ELF 辅助库和许可证检查。

`INFINILM_CMAKE_BUILD_DIR` 可指定 pip 的构建目录，支持绝对路径或相对仓库的路径。
切换 SDK、ABI 或生成器时使用独立目录，例如：

```bash
export INFINILM_CMAKE_BUILD_DIR="$PWD/build/my-sdk-release"
python -m pip wheel . --no-deps --no-build-isolation
```

`CMAKE_ARGS` 支持 `-G`、toolchain 文件及 `-D` 参数。不要在其中放 `-S`、`-B`、
`--preset`、`--build`、`--install` 或脚本模式；这些会与打包入口冲突，安装会在
复制依赖之前拒绝。直接原生构建仍可正常使用 CMake presets。

构建和运行前先加载对应设备的厂商运行环境。SDK 启用了 Torch provider 时，
还需使用匹配的 Torch 和设备扩展环境。切换 SDK 前缀时使用独立的构建、安装目录，
并在验证时核对实际加载的 SDK 库路径，保证运行产物与选定前缀一致。

## 原生构建与测试

```bash
cmake --preset release -DPython_EXECUTABLE="$(command -v python)"
cmake --build --preset release --parallel 6
ctest --preset release
```

`debug` preset 使用独立的 Debug 构建目录。需要 GPU 的 post-load 测试需显式开启：

```bash
cmake --preset release -DINFINILM_TEST_NVIDIA=ON
cmake --build --preset release --parallel 6
CUDA_VISIBLE_DEVICES=0 ctest --test-dir build/cmake-release -L nvidia --output-on-failure
```

不需要 SDK 或 GPU 的 host 测试可以独立构建：

```bash
cmake --preset host-tests
cmake --build --preset host-tests --parallel 2
ctest --preset host-tests
```

只构建原生组件可设置 `-DINFINILM_BUILD_PYTHON=OFF`，不查找 Python 或 pybind11。
`BUILD_TESTING=OFF` 关闭原生测试目标。
默认在 Release 中保留断言，与原 xmake 配置一致；需要关闭时显式设置
`INFINILM_ENABLE_ASSERTIONS=OFF`。

`INFINILM_DEVICE_GRAPH=AUTO` 根据 SDK 公共 graph API 的编译/链接能力选择原生
device graph，不按设备名称判断。无该 API 的 SDK 使用已有 recorded-operator
路径；设置 `ON` 时缺失 API 会在配置阶段报错，`OFF` 则显式禁用原生 device graph。
该探测不执行程序，不能证明具体算子或模型可被设备 capture。
要求 device graph 的部署应显式设为 `ON`，使 SDK 更新造成的 API 缺失直接报错。

## 构建边界

`csrc/CMakeLists.txt` 定义公共依赖并汇总原生目标。runtime、config、layers、
models、engine 和 Python bindings 各自在对应目录的 `CMakeLists.txt` 定义目标
并显式列出源文件。新增源文件时更新所属组件的列表。cache、weights 和调试
辅助代码共同组成 `infinilm_support`，由 `csrc/CMakeLists.txt` 维护。
内部组件使用 OBJECT targets，注册模型的翻译单元直接进入最终链接，避免静态库
按需提取丢失注册。当前组件之间保留已有源码依赖，后续按实际接口逐步收敛。

发布产物仍为 `libinfinilm_runtime` 和根模块 `_infinilm`。Runtime、Graph 和
trace 保持同一个动态库所有者。原生测试复用生产组件，避免重复维护生产源文件列表。

直接执行 `cmake --install build/cmake-release --prefix /path/to/staging`，会把
根扩展放到 staging 根目录，把 runtime 放到 `infinilm/_lib`。该命令只安装 LM
原生产物；完整 Python wheel 由 Python 打包入口收集 SDK 库和许可证。

## xmake 回退

`INFINILM_BUILD_SYSTEM` 默认为 `cmake`。迁移期间可显式选择已弃用的 xmake，
原生构建和 Python 打包都会输出 deprecated 提示。请使用独立的干净源码目录，
保留相同的提交、SDK、ABI 和 Python 环境。回退只切换构建工具，仍需当前
InfiniCore 对应的公共头文件和库，包括 InfiniOps 的 `capture_handle.h`。

安装 xmake，并按上文设置 `INFINI_ROOT` 和 `INFINILM_CXX11_ABI`。若 CMake
本身不可用，可使用当前 Python 环境中的头文件和非隔离构建，避免 pip 安装
默认构建依赖或让 xmake 重新下载 pybind11。

```bash
python -m pip install 'pybind11>=3.0.4,<4' 'setuptools>=64' wheel
export PYBIND11_INCLUDE="$(python -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
xmake f -c -y -m release --cxx11-abi="$INFINILM_CXX11_ABI"
INFINILM_BUILD_SYSTEM=xmake python -m pip install -v -e . --no-build-isolation
```

xmake 与 CMake 的 `AUTO` 共用同一份 RT 接口编译和链接检查。缺少图捕获接口时
xmake 会提示并使用已有的算子记录路径。若要求缺少该能力时终止构建，请使用
CMake 的 `INFINILM_DEVICE_GRAPH=ON`。

## 安装后的动态库选择

Linux 安装产物默认优先加载相邻 `_lib` 中已打包的 SDK，避免旧 SDK 目录混在
`LD_LIBRARY_PATH` 中时覆盖包内依赖。CMake 的 `INFINILM_PREFER_BUNDLED_SDK=OFF`
或 xmake 的 `--prefer-bundled-sdk=n` 可显式恢复外部路径优先的开发方式；此时
调用方须自行保证外部 SDK 与编译 ABI/API 匹配。未打包的厂商运行库仍须由环境提供。

## SDK 依赖与参数边界

默认 `INFINILM_SDK_MODE=CONFIG`，消费同一个前缀中的
`InfiniRT::infinirt`、`InfiniOps::infiniops`、`InfiniCCL::infiniccl`。
厂商头文件、运行库和传递依赖由 SDK target 导出。LM 只启用 C++，不扫描设备
节点，不设置 GPU 架构，不选择厂商编译器，也不枚举厂商默认安装目录。
配置阶段编译并链接一个包含公共 SDK 头文件的程序，不执行它，构建机可以没有
加速卡，但 SDK 和对应开发工具包须完整可用。

SDK 配置文件和主库必须属于选定的 `INFINI_ROOT`；缺少一个组件不会回退到其他
SDK。切换前缀、ABI 或 SDK 模式时，已有构建目录会要求重新选择目录，避免依赖
缓存混用。同一前缀内正常更新头文件和库仍可增量编译。

旧或定制的 SDK 若没有 CMake exports，可显式选择 `LEGACY` 模式：

```bash
cmake -S . -B build/legacy -DINFINI_ROOT="$INFINI_ROOT" \
  -DINFINILM_SDK_MODE=LEGACY \
  -DINFINILM_TOOLKIT_INCLUDE_DIRS="$VENDOR_ROOT/include" \
  -DINFINILM_CXX11_ABI="$INFINILM_CXX11_ABI"
```

`INFINILM_TOOLKIT_INCLUDE_DIRS` 是分号分隔的绝对目录列表；
`INFINILM_SDK_EXTRA_LIBRARIES` 是额外公共链接依赖列表，可传库的绝对路径或
toolchain 定义的 CMake target。两者默认均为空，也可补充不完整的 CONFIG 元数据。
优先修复 SDK 的导出信息，LM 中不添加机器路径或厂商分支。

CMake/C++ 的最低版本是项目构建要求；pybind11 的兼容范围在 `pyproject.toml`
声明，CMake 在查找 pybind11 包时检查最低版本。厂商 SDK 版本、芯片型号、算子 profile 和通信
backend 由固定 InfiniCore 子模块及其参数管理。各平台入口与未实测边界见
[平台构建矩阵](build-platforms.md)。

## 持续更新与验证

配置和增量构建会审计 `csrc` 中的 C++ 源文件。新增模型或实现文件未加入所属
target，会直接报出文件名。Python bindings 只在 `INFINILM_BUILD_PYTHON=OFF`
时排除。审计不代替显式 source 列表，不自动把未知文件编入产物。

自动 CI 每次 PR / push 运行 SDK-free host 构建及构建契约测试：

```bash
python -m unittest discover -s test/scripts -p test_cmake_contracts.py -v
```

契约测试覆盖 SDK 传递依赖、带空格路径、不完整/混用前缀、SDK/ABI 切换、
LEGACY 显式参数、多配置生成器，以及增量新增源文件的遗漏和修复。它使用合成
SDK 检查构建接口，不能替代真实 SDK 编译和设备推理。

自动 CI 另有 `sdk-api-compile`：从固定子模块构建 CPU/MPI SDK，使用 SDK 的
`public_api_only` profile 导出算子接口，实际编译全部模型、runtime 和 Python
bindings，再用同一前缀通过 xmake 编译、打包并在独立安装目录中导入扩展。
这能捕获新增源码与 SDK API 不兼容的错误。它不执行算子，该专用前缀不能
用于部署；真实厂商实现和推理正确性仍由设备测试验证。

有设备时还应从干净目录编译完整目标与测试，构建 wheel / sdist，在源码树外
移除构建 SDK 路径后检查 wheel 动态库加载，并运行所需模型的单卡、多卡与跨机
对照。更新模型、算子 API 或 SDK 后重跑涉及的用例；暂无设备的平台保留“未实测”。
