# 按平台和模型裁剪 InfiniOps

在 InfiniLM 根目录运行，使用 Python 3.10+ 和当前提交锁定的 InfiniOps。
初次检出时先初始化子模块。

```bash
git submodule update --init third_party/InfiniCore
git -C third_party/InfiniCore submodule update --init submodules/InfiniOps
python3 scripts/infiniops_profile.py --list
```

## 编译

先按 [InfiniCore 构建说明](../third_party/InfiniCore/README.md) 安装同一后端的 InfiniRT。
保留原有的安装前缀、后端、ABI 和依赖参数，将原命令的
`-DINFINI_OPS_OPS=...` 换成下面三项。平台和模型参数必须位于 `-C` 前面。

```bash
-DINFINILM_PLATFORM=nvidia \
'-DINFINILM_MODELS=qwen3;llama' \
-C "$LM/scripts/infiniops_profile.cmake"
```

`LM` 是 InfiniLM 根目录绝对路径。单模型可写 `-DINFINILM_MODELS=llama`。
初始缓存脚本在构建目录生成 `infinilm_ops.json` 并设置 `INFINI_OPS_OPS`。
更新源码或切换模型后，**重新执行含 -C 的配置命令**，再构建、安装 InfiniOps
并重新编译 InfiniLM。只运行 `cmake --build` 不会重新加载初始缓存。
不同平台使用独立构建目录，避免混用依赖。生成器仅选择算子，后端、Torch、
linked provider 和工具链选项仍由调用方设置，需和目标平台一致。

也可以先导出普通 JSON，查看后用 `-DINFINI_OPS_OPS="$PWD/ops.json"` 交给 InfiniOps。

```bash
python3 scripts/infiniops_profile.py --platform nvidia --models qwen3 llama -o ops.json
```

### 当前 NVIDIA 依赖的兼容处理

InfiniOps `7ccd7827` 的 NVIDIA Mul 头文件缺少 `native/cuda/nvidia/caster.cuh`。
Qwen3 采样路径会读取 Mul 配置，即使温度为 1 也要保留实现。上述 `-C` 入口检测到缺失时，
默认设置 `INFINI_OPS_DISPATCH_BATCH_SIZE=12`，使当前分组中的 RmsNorm 引入所需声明。
直接使用 JSON 时，在配置 InfiniOps 前手动导出该环境变量。此临时处理依赖算子分组，
增删算子后要复验。修复 Mul 头文件后即可使用默认分组。

## 推荐范围

模型名代表下表中的推理路径。默认使用非量化稠密模型。配置不覆盖同名系列的 MoE、视觉、
量化、任意注意力后端或所有采样方式。仅 NVIDIA 做了本次硬件验证，其他平台是从锁定版
InfiniOps 配置和平台工作流整理出的起点，需在对应设备复测。

| 平台 | 模型名 | 路径与依赖 |
| --- | --- | --- |
| nvidia | llama | Llama 3.1 静态 KV、贪心，可关闭 linked、Torch 和 FlashAttention |
| nvidia | qwen3 | Qwen3 分页 KV、FlashAttention、贪心或 FlashInfer 采样。启用 WITH_LINKED 和 BUILD_NVIDIA_FLASH_INFERENCE，准备匹配的 sampling.so 及 TVM FFI |
| ascend | llama / qwen3 | Llama 静态贪心，Qwen3 包含 NZ、FlashAttention 和原生采样 |
| metax | llama / 9g-llama | Llama 静态贪心，9G 使用 ATen 和 linked FlashAttention |
| moore | llama / qwen3 | 静态贪心，需要 Torch。Qwen3 的 fill、softmax 也使用 ATen |
| iluvatar | qwen3 | 分页 FlashAttention，贪心 argmax 使用 ATen |
| mars | llama | 分页 FlashAttention，锁定版本的 linked 实现为槽位 16，argmax 使用 ATen |
| cambricon | qwen3 | 静态 KV，BF16 建议使用 top-k 2 采样，避开 FP32 argmax 限制 |

多个模型按算子合并，槽位取排序去重后的并集，`"all"` 覆盖有限集合。
槽位列表没有优先级，合并后默认分派可能变化。需要不同默认实现时分开构建。
例如 NVIDIA 的 `llama` 提供 tril/triu，`qwen3` 提供 FlashAttention 和采样，
合并后两种路径共用一个安装前缀。API-only 只保证编译和链接，执行该算子仍需要可用实现。

## 新增或删除算子

1. 在 `csrc` 使用 `infini::ops::ClassName`，确保锁定版 InfiniOps 已提供对应声明。
2. 运行下列检查。新增项带有首次引用的文件路径，删除项以减号标记。
   `--sync` 更新 [operators.json](../configs/infiniops/operators.json)，随代码一起提交。
3. 只在需要执行该算子的路径中调整 [profiles.json](../configs/infiniops/profiles.json)。
   `groups` 把算子映射到槽位数组或 `"all"`，`platforms` 选择组。
   多个模型共享组时，先确认它们都需要新增实现，否则新建单独的组。
4. 重新配置、构建并在目标路径运行模型。删除算子时也要移除已经失效的组引用。

```bash
python3 scripts/infiniops_profile.py --check
python3 scripts/infiniops_profile.py --sync
git diff -- configs/infiniops
python3 -m unittest discover -s test/scripts -p test_infiniops_profile.py
```

生成时直接扫描源码，即使清单还没同步，新增的未选算子也默认得到
`{"public_api_only": true}`。CI 用 `--check` 阻止清单与源码不一致。
仅 `guarded` 中依赖 `INFINI_OPS_HAS_*` 宏且有回退路径的可选算子在未选择时省略。

扫描器按锁定版 `src/base/*.h` 中的命名空间和类声明识别 `ops::ClassName` 引用，
不解析 C++ 宏展开、任意命名空间别名或裸类名。引入新调用写法时同步扩展检测与测试。
运行时是否需要某个实现取决于模型、参数和设备，不能仅从引用关系推断。
