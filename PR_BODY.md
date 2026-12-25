[2026秋季][推理引擎赛道] lkhhfd1

## 赛题
推理引擎赛道 · gemma4_unified（P1），目标：在 InfiniLM C++ 推理框架中新增
Gemma4Unified 模型支持，对齐 HuggingFace 参考实现，完成 checkpoint 严格加载。

## 改动内容

### C++ 模型实现（csrc/models/gemma4_unified/，15 文件）
- `gemma4_config.hpp/.cpp`：config 后处理、逐层几何（sliding head_dim=256/8KV，
  full head_dim=512/1KV）、双 RoPE 参数解析。
- `gemma4_attention.hpp/.cpp`：自定义 attention —— 按 layer_types 分派两种形态、
  full 层 `attention_k_eq_v`（无 v_proj，v=k）、q/k RMSNorm、attention scale=1.0、
  sliding_window=1024。
- `gemma4_decoder_layer.hpp/.cpp`：4 个 RMSNorm + `layer_scalar` 逐层残差缩放
  （TextDecoderLayer 模板无法表达，故自定义）。
- `gemma4_mlp.hpp/.cpp`：SwiGLU + gelu_pytorch_tanh 激活。
- `gemma4_text_model.hpp/.cpp`：embed_tokens（含 sqrt(hidden_size) 缩放，在 remap 侧完成）
  + 48 层 decoder + final norm。
- `gemma4_multimodal_embedder.hpp/.cpp`：vision_embedder（9 个实测 key）与
  embed_vision / embed_audio 的 embedding_projection 权重绑定。
- `gemma4_for_conditional_generation.hpp/.cpp`：顶层组装、tied lm_head、
  final_logit_softcapping=30、reset_cache。
- `gemma4_for_causal_lm.cpp`：`INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL` 注册。

### Python 侧
- `python/infinilm/gemma4_unified_remap.py`：RMSNorm w-1→+1、embedding scale、严格 key 校验。
- `python/infinilm/multimodal/multimodal.py`：audio 分支支持。
- `docs/DESIGN_ALIGNMENT.md`：逐项接口对齐、checkpoint 677 key 对齐、编译状态诚实标注。
- `docs/hf_reference_greedy.py`：20 条 greedy 对齐 golden 生成脚本。

## 验证结果（真实运行，不虚报）

| 项目 | 状态 |
|---|---|
| RMSNorm remap 单测（8 条） | ✅ 全部通过 |
| 8 个 gemma4 .cpp 的 `g++ -std=c++17 -fsyntax-only`（真实 InfiniCore 头文件） | ✅ 0 error |
| 窄目标 xmake 构建中 gemma4 .cpp 编译 | ✅ 全部编译成功 |
| text-only 加载真实权重 forward | ❌ 未跑通（见下） |
| HF 20 条 greedy 对齐 | ❌ 未运行 |

## 已知阻塞（如实标注）

容器 CPU 版 InfiniOps 仅实例化 23 个算子，缺 `Gelu/Tanh/Div/LayerNorm/MatmulWeightNz`；
InfiniLM main 引用的 `infini::ops::Softmax` 也已被 InfiniOps main 删除，导致框架层
`layer_norm.cpp` / `paged_attn.cpp` 及部分无关模型编译失败。本 PR 已用
`#if defined(INFINI_OPS_HAS_GELU)` / `INFINI_OPS_HAS_DIV_TANH` 保护缺算子路径（缺则显式
抛错，绝不静默替换激活），但完整链接与 HF 对齐需用与 InfiniLM main 匹配的 pinned
InfiniCore 完整 op-set 重建后完成。图像 forward 因缺真实多模态样本核对而显式抛错，
未标注为已验证。

详见 `docs/DESIGN_ALIGNMENT.md` §5。

## 提交信息
分支：2026-fall-lkhhfd1-gemma4_unified
署名：梁力兮（lkhhfd1），见 HONOR_CODE.md
