# 平台构建矩阵

所有平台使用相同的 [LM 构建入口](build-cmake.md)。下表的 `WITH_*` 仅用于
InfiniRT / InfiniOps / InfiniCCL 独立构建，不传给 LM。厂商环境和工具链由 SDK
消费，LM 通过导出的 CMake target 获取公共头文件与链接要求。

| 平台 | RT / Ops 选择 | SDK 消费环境或参数 | CCL 选择 | LM 设备名 | 验证边界 |
| --- | --- | --- | --- | --- | --- |
| CPU | `WITH_CPU=ON` | 编译器与 OpenMP | 按 SDK 的 CPU / MPI 支持配置 | `cpu` | host 测试；模型依赖算子覆盖 |
| NVIDIA | `WITH_NVIDIA=ON` | `CUDAToolkit_ROOT`、`CUDA_HOME` | `WITH_NVIDIA=ON;WITH_NCCL=ON` | `nvidia` / `cuda` | A100 实测 |
| 天数智芯 Iluvatar | `WITH_ILUVATAR=ON` | CoreX 环境；`CUDAToolkit_ROOT` 指向其 CUDA 兼容工具包 | `WITH_ILUVATAR=ON;WITH_NCCL=ON` | `iluvatar` | 无当前设备；保留相同 LM 编译路径 |
| 沐曦 MetaX | `WITH_METAX=ON` | `MACA_PATH` 或 `InfiniRT_METAX_ROOT` | `WITH_METAX=ON;WITH_MCCL=ON` | `metax` | C500 实测 |
| 海光 Hygon | `WITH_HYGON=ON` | 加载 DTK CUDA 兼容环境；`CUDAToolkit_ROOT` | `WITH_HYGON=ON;WITH_NCCL=ON` | `hygon` | 历史实测；当前 SSH 会话阻塞 |
| 摩尔线程 Moore | `WITH_MOORE=ON` | `MUSA_ROOT` / `MUSA_HOME` / `MUSA_PATH` 或 `InfiniRT_MOORE_ROOT` | `WITH_MOORE=ON;WITH_MCCL=ON` | `moore` / `musa` | 无当前设备；保留相同 LM 编译路径 |
| 寒武纪 Cambricon | `WITH_CAMBRICON=ON` | `NEUWARE_HOME` 或 `InfiniRT_CAMBRICON_ROOT` | `WITH_CAMBRICON=ON;WITH_CNCL=ON` | `cambricon` / `mlu` | MLU590 实测；旧 InitAll 需外部适配 |
| 昇腾 Ascend | `WITH_ASCEND=ON` | CANN 环境；`ASCEND_HOME_PATH` 或 `InfiniRT_ASCEND_ROOT` | `WITH_ASCEND=ON;WITH_HCCL=ON` | `ascend` / `npu` | 910B 实测；CANN 8.2 需匹配兼容 SDK |
| 平头哥 T-Head | `WITH_THEAD=ON` | SDK CUDA 兼容环境；`CUDAToolkit_ROOT` | 固定 CCL 有 `WITH_THEAD`，具体通信覆盖待验证 | Python 映射未开放 | SDK 入口存在，不声明 LM 端到端可用 |
| Mars | `WITH_MARS=ON` | `HPCC_PATH` 或 `InfiniRT_MARS_ROOT` | 固定 CCL 无 `WITH_MARS` 选项 | Python 映射未开放 | RT/Ops 存在；CCL/LM 接入尚缺失 |

实际可用的模型、算子和并行能力由安装的 SDK 决定。配置可用不等于硬件实测通过。
旧 README 的 `qy`、`ali` 在当前 Python device 映射中没有实现，不能据旧命令示例
宣称支持；CMake 迁移不补造这些设备映射。

## 暂无设备时如何编译

先按固定子模块的文档安装同一平台、同一 ABI 的三个组件：

- [InfiniRT 构建](../third_party/InfiniCore/submodules/InfiniRT/docs/build.md)
- [InfiniOps 构建与 profile](../third_party/InfiniCore/submodules/InfiniOps/docs/build.md)
- [InfiniCCL 构建与通信 backend](../third_party/InfiniCore/submodules/InfiniCCL/README.md)

例如摩尔线程：加载 MUSA 开发环境，RT 与 Ops 选择 `WITH_MOORE=ON`，CCL
选择 `WITH_MOORE=ON;WITH_MCCL=ON`，使用 MUSA 的 MCCL，安装到同一 `SDK_PREFIX`。
设备编译器、芯片架构、Torch provider 和算子 profile 的配置均在 SDK 层完成。
三个组件的 installed exports 须齐全。之后在 LM 中运行：

```bash
export MUSA_ROOT="$VENDOR_ROOT"  # 部署环境提供实际工具包目录
export INFINI_ROOT="$SDK_PREFIX"
export INFINILM_CXX11_ABI="$SDK_ABI"
export INFINILM_CMAKE_BUILD_DIR="$PWD/build/moore-release"
python -m pip install 'cmake>=3.24' 'pybind11>=3.0.4,<4' 'setuptools>=64'
python -m pip install -e . --no-build-isolation
```

若工具包不在标准位置，可以给 LM 的 CMake 参数传 SDK 自己的消费参数，例如
`CMAKE_ARGS="-DInfiniRT_MOORE_ROOT=$VENDOR_ROOT"`。带空格路径须在 `CMAKE_ARGS`
字符串内部保留引号，例如 `CMAKE_ARGS='-DInfiniRT_MOORE_ROOT="/my sdk"'`。
Iluvatar、海光等平台按表选择对应 SDK 环境，执行同一组 LM 命令。

待设备可用，再单独执行模型与通信测试：

```bash
python examples/test_infer.py --device moore --model "$MODEL_PATH" --tp 1
# 仅在对应模型算子和通信库均已支持时验证多卡。
python examples/test_infer.py --device moore --model "$MODEL_PATH" --tp 2
```

无卡的构建机需要完整的厂商开发工具包与可链接的运行库/合法 stub，不能只有
Infini SDK 的头文件。SDK 的 CMake config 可能调用厂商工具包查找；LM 本身
不运行设备探测。构建时没有设备不应成为删除其 target、源文件或构建说明的理由。

## 兼容问题的归属

旧 SDK 缺少 exports 时，显式使用 [LEGACY 参数](build-cmake.md#sdk-依赖与参数边界)。
厂商头文件缺失、算子实现与 SDK 版本不兼容、通信 InitAll 适配等问题在 SDK 层
处理。测试服务器地址、模型目录、SDK 版本、芯片架构和临时兼容补丁均不进入 LM
的 CMake。编译器与 sysroot 等部署差异通过标准 `CMAKE_TOOLCHAIN_FILE` 传入。
