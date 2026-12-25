# InfiniLM Gemma 4 模型适配说明

本文档说明 InfiniLM 对 `model_type = gemma4` 家族的配置驱动实现、算子对齐关系、沐曦 C550 构建与端到端验收方法，覆盖必选模型（E2B、E4B、31B）及可选 MoE 模型（26B-A4B）。

## 1. 配置驱动架构与模型参数差异

所有规模共享同一套 `csrc/models/gemma4/` 主干，按 `config.json` 字段动态构建模块，不按模型名称分支：

| 字段 | E2B | E4B | 31B | 26B-A4B |
| --- | --- | --- | --- | --- |
| `num_hidden_layers` / `hidden_size` | `35` / `1536` | `42` / `2560` | `60` / `5376` | `30` / `2816` |
| `intermediate_size` / `use_double_wide_mlp` | `6144` / `true` | `10240` / `false` | `21504` / `false` | `2112` / `false` |
| `enable_moe_block` / `num_experts` / `top_k_experts` / `moe_intermediate_size` | `false` | `false` | `false` | `true` / `128` / `8` / `704` |
| `hidden_size_per_layer_input` (PLE) | `256` | `256` | `0` | `0` |
| `num_attention_heads` | `8` | `8` | `32` | `16` |
| `num_key_value_heads`（滑窗层） | `1` | `2` | `16` | `8` |
| `num_global_key_value_heads`（全局层） | 沿用 `1` | 沿用 `2` | `4` | `2` |
| `head_dim` / `global_head_dim` | `256` / `512` | `256` / `512` | `256` / `512` | `256` / `512` |
| `sliding_window` / 滑窗:全局比例 | `512` / 4:1 | `512` / 5:1 | `1024` / 5:1 | `1024` / 5:1 |
| `num_kv_shared_layers` / `attention_k_eq_v` | `20` / `false` | `18` / `false` | `0` / `true` | `0` / `true` |
| `use_bidirectional_attention` | `null` | `null` | `"vision"` | `"vision"` |
| `final_logit_softcapping` / `eos_token_id` | `30.0` / `[1, 106]` | `30.0` / `[1, 106]` | `30.0` / `[1, 106]` | `30.0` / `[1, 106]` |
| `vision_config`（层 / 维 / `head_dim` / `standardize`） | 16 / 768 / 64 / `false` | 16 / 768 / 64 / `false` | 27 / 1152 / 72 / `true` | 27 / 1152 / 72 / `true` |
| `audio_config` | 12L / 1024 / `output_proj_dims=1536` | 12L / 1024 / `output_proj_dims=1536` | `null` | `null` |

派生规则：
- `has_ple = (hidden_size_per_layer_input > 0)`，开启时每层独立构建 PLE 门控与投影，31B 与 26B-A4B 不进入 PLE 分支。
- `has_moe = (enable_moe_block == true)`，开启时并行执行稠密共享支路（`mlp` + `post_feedforward_layernorm_1`）与路由专家支路（`router` + `pre_feedforward_layernorm_2` + `experts` + `post_feedforward_layernorm_2`），合并后经 `post_feedforward_layernorm` 残差相加；稠密模型不绑定 MoE 权重。
- `first_kv_shared_layer_idx = num_hidden_layers - num_kv_shared_layers`；共享层复用前序同类型（sliding/full）最后一层 KV Cache，并忽略 checkpoint 中的冗余 `k_proj`/`v_proj`/`k_norm`。
- `audio_config` 为 `null`（31B、26B-A4B）时，Python processor 与 C++ forward 均显式拒绝音频输入。

## 2. 模块组织与权重布局

核心代码全部收口在 `csrc/models/gemma4/`：
- `gemma4_config.hpp`：文本、视觉、音频与 MoE 配置解析与合法性校验。
- `gemma4_attention.{hpp,cpp}`：异构 `head_dim`（256/512）与混合滑窗/全局注意力、proportional RoPE、`attention_k_eq_v`、静态 KV Cache 分配、31B/26B-A4B 视觉区间双向掩码（每次 prefill 构造一次并跨滑窗层复用）及单步 decode 静态图捕获。
- `gemma4_vision.{hpp,cpp}`：视觉 patch 编码、2D 轴向 RoPE、平均池化、`standardize`（权重按 checkpoint dtype 绑定并在设备端转 FP32 计算，消除对 CPU `Cast` 的依赖）与多模态投影。
- `gemma4_audio.{hpp,cpp}`：两层 stride-2 因果下采样卷积、无 bias `LayerNorm`、分组因果 depthwise 卷积、FP32 相对位置分块注意力与音频投影。
- `gemma4_moe.{hpp,cpp}`：`Gemma4Router`（无 scale RMSNorm、缩放、投影、`TopkSoftmax` 与 `per_expert_scale` 查表乘权）与 `Gemma4Experts`（按专家维 dim 0 切分支持单卡及多卡 EP/TP、`MoeAlignBlockSize` + `MoeFusedDense(activation="gelu_pytorch_tanh")` + `allreduce_`）。
- `gemma4_for_causal_lm.{hpp,cpp}`：解码主干、多模态特征注入、PLE、预分配常量标量、`final_logit_softcapping` 及模型注册。

Checkpoint 前缀映射集中在 `python/infinilm/modeling_utils.py`：将 `model.language_model.` 映射至 `model.`，保留 `model.vision_tower.` / `model.embed_vision.` / `model.audio_tower.` / `model.embed_audio.`，按需忽略 E2B/E4B 共享层冗余 KV 键；`gemma4_processor.py` 复用 HuggingFace `AutoProcessor` 生成 token、图像 patch 坐标和有效 log-mel 帧。

## 3. InfiniOps 新增与扩展算子对照表

所有算子均在设备端执行，由调用方分配同设备输出张量。`S` 表示输入形状，`F` 表示 FP32、FP16、BF16 之一。无 `mcoplib` 的 MetaX 环境将 `rms_norm` 与 `silu_and_mul` 固定为原生实现槽位 `[0]`。

### 3.1 逐元素、视觉、音频与 MoE 算子

| InfiniOps 算子 | 参考框架与路径 | 参考函数或类方法 | 输入参数与 dtype | 输出 shape 与 dtype | 语义与 Gemma 4 用法 |
| --- | --- | --- | --- | --- | --- |
| `Cast(input, out)`，MetaX 原生 `[0]` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `native_functions.yaml`][torch-aten] | `torch.Tensor.to(dtype)` / `.float()`（`aten::to.dtype`） | `input` 为 `S`、`F_in`，目标 `F_out` 由 `out.dtype()` 指定，支持非连续步幅 | `S`、`F_out` | 同设备浮点转换，连续张量走快速路径。用于视觉/音频特征转换、31B/26B-A4B 标准化参数转换及 MoE `per_expert_scale` 升 FP32。 |
| `Clamp(input, min, max, out)`，MetaX/NVIDIA 原生 `[0]` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `native_functions.yaml`][torch-aten] | `torch.clamp`（`aten::clamp` / `aten::clamp.Tensor`） | 连续 `input` 为 `S`、`F`；`min`/`max` 为可选 `double` 或单元素同设备标量张量 | `S`、`F`，连续 | 对齐上下界裁剪（含 `±inf` 与单边无界），用于 `ClippableLinear` 与音频激活裁剪。 |
| `Tanh(input, out)`，MetaX/NVIDIA 原生 `[0]` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `native_functions.yaml`][torch-aten] | `torch.tanh`（`aten::tanh`） | `input` 为 `S`、`F`，支持独立步幅 | `S`、`F` | 按 FP32 计算后舍入至输出 dtype，用于最终 logits 与音频注意力 softcap。 |
| `Softplus(input, beta, threshold, out)`，MetaX/NVIDIA 原生 `[0]` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `functional.py`][torch-functional] | `torch.nn.functional.softplus` | `input` 为 `S`、`F`，`beta`/`threshold` 为 `double`（Gemma 4 传 `1.0`/`20.0`） | `S`、`F` | `beta * x > threshold` 返回 `x`，用于音频注意力 `per_dim_scale`。 |
| `MaskedFill(input, mask, value, out)`，MetaX/NVIDIA 原生 `[0]` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `native_functions.yaml`][torch-aten] | `torch.Tensor.masked_fill` | 连续 `input` 为 `S`、`F`；`mask` 为同设备连续 `bool`（支持前置轴广播）；`value` 为 `double` 或零维张量 | `S`、`F`，连续 | `mask=True` 写 `value`，用于音频分块注意力无效位置置 `attention_invalid_logits_value`。 |
| `Gemm(a, b, out)`，MetaX mcBLAS `FullFp32` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[PyTorch `native_functions.yaml`][torch-aten] | `torch.matmul`（`aten::matmul`） | `[M, K]`/`[B, M, K]` 与 `[K, N]`/`[B, K, N]` FP32 | `[M, N]`/`[B, M, N]` FP32 | 显式 `MCBLAS_COMPUTE_32F`，用于视觉平均池化及音频 FP32 注意力矩阵乘。 |
| `MoeAlignBlockSize(...)`，MetaX 原生 `[0]` | [vLLM `moe_align_block_size`][vllm-moe] | `moe_align_block_size` | `topk_ids` int32 `[N, K]`、可选 `expert_map` int32 `[E_global]`、`num_experts`、`block_size` | `sorted_token_ids`、`experts_ids`、`num_tokens_post_pad`（int32） | 复用上游标准 CUDA 内核注册至 MetaX 槽位 `[0]`，支持 EP `expert_map` 过滤，标记 `capture_safe=true`。 |
| `MoeFusedDense(..., activation="silu")`，MetaX/NVIDIA 原生 `[0]` | [vLLM `fused_moe.py`][vllm-moe]，[Transformers `modeling_gemma4.py`][hf-gemma4] | `fused_experts(..., activation=...)`、`Gemma4TextExperts.forward` | 保持原 12 参重载默认 `"silu"`；13 参重载新增 `activation`（支持 `"silu"` 与 `"gelu_pytorch_tanh"`） | `output` `[N, H]`（FP16/BF16） | 按专家分桶执行 GEMM1 → SwiGLU/GeGLU(tanh) → GEMM2 → FP32 乘权归约；支持空路由 rank（`num_tokens_post_pad=0`）安全写零，供多卡 EP 归约。 |

### 3.2 文本注意力算子

MetaX 静态缓存路径链接设备端 FlashAttention 2.6.3（实现槽位 `[16]`），并扩展非分页密集 `head_dim=512`、兼容链接库 `mha_varlen_fwd` 两种 ABI 签名、标记图捕获安全并确保临时显存池生命周期覆盖已捕获设备图：

| InfiniOps 算子 | 参考框架与路径 | 参考接口 | 关键参数与语义 |
| --- | --- | --- | --- |
| `FlashAttnVarlenFunc` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[FlashAttention `flash_attn_interface.py`][flash-attn] | `flash_attn_varlen_func` | `D=256/512`、`softmax_scale=1.0`、因果滑窗或全局 prefill；31B/26B-A4B 图像双向区间走设备端密集路径。 |
| `FlashAttnWithKvcache` | [Transformers `modeling_gemma4.py`][hf-gemma4]，[FlashAttention `flash_attn_interface.py`][flash-attn] | `flash_attn_with_kvcache` | Decode 先用 `ReshapeAndCacheFlash` 写 KV，再传 `cache_batch_idx` 调注意力，兼容单步静态图捕获与多请求交错缓存复用。 |

[hf-gemma4]: https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/gemma4/modeling_gemma4.py
[torch-aten]: https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml
[torch-functional]: https://github.com/pytorch/pytorch/blob/main/torch/nn/functional.py
[flash-attn]: https://github.com/Dao-AILab/flash-attention/blob/v2.6.3/flash_attn/flash_attn_interface.py
[vllm-moe]: https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/fused_moe.py

## 4. 沐曦 C550 构建与复现步骤

当前提交需要配套的 InfiniOps 实现。以下命令在已初始化子模块的独立构建目录中运行。预先设置 `INFINI_ROOT`、`INFINI_OPS_BUILD` 和 `GEMMA4_OPS_PROFILE`，并安装匹配的 InfiniRT 和 InfiniCCL。上游同步后仍需在 C550 重建和复测。

```bash
set -euo pipefail
export INFINILM_SRC="$PWD"
export INFINI_OPS_SRC="$INFINILM_SRC/third_party/InfiniCore/submodules/InfiniOps"
git -C "$INFINI_OPS_SRC" fetch https://github.com/luis-233/InfiniOps.git f7d7ffb20666ba26d2b24c1009b99ebb822f9b7e
git -C "$INFINI_OPS_SRC" switch --detach FETCH_HEAD

# 无 mcoplib 镜像将以下 8 个算子固定至原生槽位 [0]，保留 FlashAttention 槽位 [16]
python - "$GEMMA4_OPS_PROFILE" "$GEMMA4_OPS_PROFILE.gemma4.json" <<'PY'
import json, sys
from pathlib import Path
profile = json.loads(Path(sys.argv[1]).read_text())
for op in (
    "cast", "clamp", "masked_fill", "softplus", "tanh",
    "rms_norm", "silu_and_mul", "moe_align_block_size",
):
    profile[op] = {"implementations": [0]}
Path(sys.argv[2]).write_text(json.dumps(profile, indent=2) + "\n")
PY

cmake -S "$INFINI_OPS_SRC" -B "$INFINI_OPS_BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DWITH_METAX=ON -DWITH_LINKED=ON -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DINFINI_OPS_OPS="$GEMMA4_OPS_PROFILE.gemma4.json"
cmake --build "$INFINI_OPS_BUILD" --target infiniops -j
cmake --install "$INFINI_OPS_BUILD"

export INFINILM_CXX11_ABI="$(python -c 'import torch; print(int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
export PYBIND11_INCLUDE="$(python -c 'import pybind11; print(pybind11.get_include())')"
export PYTHON_INCLUDE_DIR="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
xmake f -c -y -m release --cxx11-abi="$INFINILM_CXX11_ABI"
xmake build -j infinilm_runtime
xmake build -j _infinilm
xmake install infinilm_runtime
xmake install _infinilm
cp -f "$INFINI_ROOT/lib/libinfiniops.so" "$INFINILM_SRC/python/infinilm/_lib/libinfiniops.so"
python -m pip install -e '.[server]' --no-build-isolation --no-deps
```

> 注：MetaX 环境下在导入 `_infinilm` 前预导入 `torch` 可避免进程退出析构冲突；若镜像内预装不兼容的 `torchcodec`，卸载后安装 `soundfile` 与 `librosa` 即可正常解码 WAV/MP3。

## 5. 设备驻留与模型级测试

`test/models/gemma4/test_device_residency.py` 同时执行静态源码守卫（检查 `csrc/models/gemma4/*.cpp` 全部通过 `RecordingPolicy::DeviceOnly` 提交且无 CPU 算子路径）与运行时算子追踪（`INFINI_OPS_TRACE_CALLS=1` + `INFINI_OPS_TRACE_CALLS_DETAILED=1`）：

```bash
INFINI_OPS_TRACE_CALLS=1 INFINI_OPS_TRACE_CALLS_DETAILED=1 \
  GEMMA4_DEVICE=metax GEMMA4_REQUIRE_ASSETS=1 \
  GEMMA4_E2B_PATH=/data/gemma4-c550/models/gemma-4-E2B-it \
  GEMMA4_E4B_PATH=/data/gemma4-c550/models/gemma-4-E4B-it \
  GEMMA4_31B_PATH=/data/gemma4-c550/models/gemma-4-31B-it GEMMA4_31B_TP=2 \
  python -m pytest -q -rs test/models/gemma4/test_device_residency.py

INFINI_OPS_TRACE_CALLS=1 INFINI_OPS_TRACE_CALLS_DETAILED=1 \
  GEMMA4_DEVICE=metax \
  GEMMA4_26B_PATH=/data/gemma4-c550/models/gemma-4-26B-A4B-it GEMMA4_26B_TP=2 \
  python -m pytest -q -rs test/models/gemma4/test_moe.py
```

## 6. 沐曦 C550 双卡历史实测汇总

以下为团队版本 `2e85909` 中保存的开发阶段记录，算子基线为 `5c597e4` 加团队补丁。当前分支已同步更新的上游代码，尚未完成同环境复测。表中文本一栏是团队记录的 HF 严格比对，评测包的 `run_text_correctness.py` 另按预期子串判定。媒体样例的成功数仅表示请求完成，内容仍需单独比对。

实测环境：2 × MetaX C550（64 GiB/卡，MX1 互联），MACA `3.10.2.6`，`torch 2.10.0+metax3.10.2.6`，`transformers 5.24.1`，纯原生加载（`WITH_CPU=OFF`）。吞吐来自官方 `gemma4_eval_package` 的 1 次 warmup + 3 次正式测量中位数（每次输出严格 128 tokens）。

| 模型与并行 | 场景 | 文本严格一致 / 媒体请求成功 | 中位吞吐（tok/s） | Decode 执行模式 | 峰值显存（GPU0 / GPU1 MiB） | 前向 CPU 算子数 |
| --- | --- | --- | ---: | --- | ---: | ---: |
| E2B (`--tp 1`) | text | 18/20（与 HF 5.24.1 逐 token 一致） | 91.17 | 设备图（+34.8%） | 12,654 / 861 | 0 |
| E2B (`--tp 1`) | image | 3/3，0 失败 | 105.65 | 设备图（+35.8%） | 12,653 / 861 | 0 |
| E2B (`--tp 1`) | audio | 2/2，0 失败 | 98.87 | 设备图（+33.3%） | 12,653 / 861 | 0 |
| E4B (`--tp 1`) | text | 20/20 | 62.20 | 设备图（+17.6%） | 18,914 / 862 | 0 |
| E4B (`--tp 1`) | image | 3/3，0 失败 | 70.35 | 设备图（+16.8%） | 18,913 / 861 | 0 |
| E4B (`--tp 1`) | audio | 2/2，0 失败（`bajie.wav` 49/49 与 HF 一致） | 67.41 | 设备图（+15.9%） | 18,913 / 861 | 0 |
| 31B (`--tp 2`) | text | 20/20 | 24.91 | 设备图含 MCCL（+17.4%） | 39,738 / 39,736 | 0 |
| 31B (`--tp 2`) | image | 3/3，0 失败；音频显式拒绝 | 29.94 | 设备图含 MCCL（+20.6%） | 39,738 / 39,736 | 0 |
| 26B-A4B MoE (`--tp 2`) | text | 20/20 | 30.81 | Eager（EP 切分） | 31,019 / 31,019 | 0 |
| 26B-A4B MoE (`--tp 2`) | image | 3/3，0 失败；2 图对拍 24/24 一致；音频显式拒绝 | 34.14 | Eager（EP 切分） | 31,019 / 31,019 | 0 |

模型级 `pytest` 历史记录（`GEMMA4_REQUIRE_ASSETS=1`，C550 双卡实测）：
- `test_text_infer.py`：**3 passed**（E2B `22/25`、E4B `21/25`、31B `--tp 2` `23/25` 严格逐 token 一致，全部分叉点经 HF teacher-forcing 校验为 top-3 BF16 近并列，三模型 >1024 token 长上下文滑窗用例均召回 `CEDAR`）。
- `test_image_infer.py`：**6 passed**（E2B / E4B / 31B `--tp 2` 单图与 2 图输入全通过）。
- `test_audio_infer.py`：**9 passed**（E2B / E4B 单音频与变长双音频 16/16 逐 token 一致，31B 音频显式拒绝）。
- `test_device_residency.py`：**10 passed, 1 skipped**（31B 无音频塔），E2B / E4B / 31B `--tp 2` 全模态 `CPU compute=0`。
- `test_moe.py`：**6 passed**（显式 `EPConfig` TP1/TP2 与拓扑拒绝、合成 HF 对拍、26B-A4B `--tp 2` 文本与图像 `CPU compute=0`）。
- 非 Gemma 4 回归：`Qwen2.5-0.5B-Instruct`（`WITH_CPU=OFF`）端到端推理正常完成。
