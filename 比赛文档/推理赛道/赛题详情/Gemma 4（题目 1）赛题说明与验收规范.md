# INFINILM 模型适配赛题规范 · 题目 1 精简版

# Gemma 4（题目 1：gemma4）赛题说明与验收规范

- **适用赛题**：题目 1（`model_type = gemma4`）
- **必选模型**：E2B、E4B、31B
- **可选加分**：26B-A4B MoE
- **目标平台**：沐曦 C550

本文件聚焦题目 1：`gemma4`（必选：E2B、E4B、31B；可选加分：26B-A4B MoE）。赛题按独立赛题评审，选手只需关注本题目内的实现质量和可合并性。

---

## 1. 总体目标

### 1.0 目标平台：沐曦 C550

本赛题需要在沐曦 C550 完成适配。具体要求如下：

- 沐曦 C550 运行环境由主办方在赛前提供；
- 底层计算应走 InfiniOps 的沐曦 C550 provider 或沐曦 C550 兼容 kernel 路径；
- 选手提交的实现应在主办方提供的沐曦 C550 环境中完成编译和推理验证；
- 不要求兼容 CPU 推理后端，也不要求为了入围而适配其他加速平台；
- 额外提供一个通过验收的其他平台实现，可获得可选加分，具体见评分规则。

### 1.1 设计目标

本赛题希望选手完成的是可合并进 InfiniLM 主线的模型适配，不是一次性 demo。因此要求：

- 代码结构符合 InfiniLM 现有模型组织方式；
- 除确有必要外，不修改公共框架；
- 必须提供模型级测试和推理验证；
- 所有改动的 Python / C++ / 头文件必须使用仓库自带格式化工具格式化：`python scripts/format.py`；
- 运行时关键张量计算路径必须全程驻留沐曦 C550；不得因缺少沐曦 C550 算子而将张量搬运到 CPU 计算后再搬回沐曦 C550，即不允许出现 operator-level CPU fallback；
- 涉及 InfiniCore / InfiniRT / InfiniOps / InfiniCCL 等 submodule 的改动，必须符合对应仓库自己的代码风格、构建、测试和提交要求；
- 新增或扩展算子的公开接口、命名、输入输出语义和错误行为需与 Transformers、vLLM 等主流开源框架中的至少一个实现对齐，并在 PR 中说明对齐来源；
- 不同规模模型应通过同一套 config-driven 实现，而不是复制多份模型代码；
- 结赛时选手需将分支 rebase 到主办方指定的最新主分支，并配合主办方完成代码 review、冲突解决和合并工作。

### 1.2 不允许的做法

以下做法严禁采用：

- 为 E2B / E4B / 31B / 26B-A4B 各写一套完全独立模型；
- 在公共 TextCausalLM 或 models_registry 中加入 Gemma 4 专属侵入逻辑；
- 只实现 text 路径却声称完成多模态模型；
- 不提供 checkpoint remap 和最小正确性测试；
- 因缺少沐曦 C550 算子而把运行时张量搬到 CPU 计算，再搬回沐曦 C550；
- 在 submodule 中引入不符合对应仓库规范的代码；
- 自行发明与 Transformers / vLLM 等主流实现不一致的算子接口，且不提供语义说明和参考实现对照。

## 2. 目标模型（题目 1：gemma4）

| 模型 | 状态 | 模态 | 结构要点 |
|---|---|---|---|
| `google/gemma-4-E2B-it` | 必选 | text + image + audio → text | PLE、独立 vision/audio encoder、hybrid attention |
| `google/gemma-4-E4B-it` | 必选 | text + image + audio → text | PLE、独立 vision/audio encoder、hybrid attention |
| `google/gemma-4-31B-it` | 必选 | text + image → text | dense、无 PLE、无 audio、更大上下文 |
| `google/gemma-4-26B-A4B-it` | 可选加分 | text + image → text | MoE、128 expert + 1 shared expert、top-8 |

## 3. 题目边界

本题目只处理 `model_type = gemma4`。`gemma4_unified` 不属于本题，必须单独实现。

要求实现一个配置驱动的 Gemma 4 家族，而不是为 E2B / E4B / 31B / 26B-A4B 各写一套独立模型。

## 4. 必须实现的结构

### 4.1 Gemma 4 text backbone

需要支持：decoder-only 主干、RMSNorm / Gemma activation、GQA、hybrid attention、p-RoPE、unified K/V 表示、sliding window attention、full attention、text-only forward、multimodal conditional generation wrapper。

不同模型应通过 config 控制以下差异：

| 项 | E2B | E4B | 31B | 26B-A4B |
|---|---:|---:|---:|---:|
| 层数 | 35 | 42 | 60 | 30 |
| hidden | 1536 | 2560 | 5376 | 2816 |
| Q heads | 8 | 8 | 32 | 16 |
| KV heads | 1 | 2 | 16 | 8 |
| sliding window | 512 | 512 | 1024 | 1024 |
| PLE | 是 | 是 | 否 | 否 |
| audio | 是 | 是 | 否 | 否 |
| MoE | 否 | 否 | 否 | 是 |
| 上下文 | 128K | 128K | 256K | 256K |

### 4.2 PLE（Per-Layer Embeddings）

E2B / E4B 必须实现 PLE。

**要求：**

- 每层有独立 embedding lookup，不把 PLE 实现成单个共享 embedding；
- 支持 checkpoint 中的 per-layer embedding 权重；
- PLE 只应在 config 标记启用时生效，31B 和 26B-A4B 不应误走 PLE 路径。

**验收重点：**E2B / E4B 文本输出与 HuggingFace 参考实现一致；31B 不因 PLE 分支产生额外开销或错误路径。

### 4.3 Hybrid attention

Gemma 4 使用 local sliding window attention + 少量 global full attention。

**需要实现：**

- `layer_types` 解析与 sliding window mask；
- full attention 层；
- 不同 RoPE 参数（sliding attention、full attention / p-RoPE）；
- 统一 K/V 表示，且 attention 输出与 HuggingFace 对齐。

**注意：**E2B 的 local/global 比例是 4:1；E4B / 26B-A4B / 31B 基本是 5:1；不应把所有层都当作 full attention 处理。

### 4.4 Vision encoder

E2B / E4B / 31B / 26B-A4B 都有 image 输入。

**需要实现：**Gemma 4 vision encoder、image token 化、image embedding 与 text embedding 的拼接、image position encoding、image batch 处理、image resolution 变化、image + text → text 推理。

**最低验收：**单图 + 文本输入可生成正确文本；多图输入不 crash；text-only 请求不回归。

### 4.5 Audio encoder

E2B / E4B 有 audio 输入。

**需要实现：**Gemma 4 audio encoder、audio token 化、audio embedding 与 text embedding 的拼接、audio + text → text 推理、audio 输入预处理、audio 长度变化、audio 与 text 混合输入。

**最低验收：**单音频 + 文本输入可生成正确文本；text-only 请求不回归；31B 不走 audio 路径。

### 4.6 沐曦 C550 执行约束

本赛题面向沐曦 C550。运行时关键张量计算路径必须全程驻留沐曦 C550，不得出现 operator-level CPU fallback。

**必须在沐曦 C550 上执行的计算包括：**

- text backbone forward、attention / RoPE；
- PLE lookup 与 embedding 计算；
- vision encoder、audio encoder、image / audio embedding projection；
- MoE router、expert dispatch 和 expert FFN；
- checkpoint 加载后的设备侧初始化计算。

**允许在 CPU 上执行的部分仅限于控制面、I/O 和 API 边界逻辑，例如：**config 解析、tokenizer / processor 预处理、checkpoint key 映射、checkpoint 文件读取与索引、shape 与调度计算、request 状态管理、文本解码和最终结果返回、调试或用户显式请求的 host-side inspection。

不允许将某个算子因为实现困难而 fallback 到 CPU tensor 计算后再搬回沐曦 C550。若沐曦 C550 算子缺失，应在初始化或首次执行时显式失败，而不是静默降级。

### 4.7 算子接口对齐约束

Gemma 4 涉及的关键算子或结构包括：p-RoPE、unified K/V attention、PLE lookup 与 embedding、vision encoder、audio encoder、image / audio projection、MoE router、MoE expert dispatch、MoE expert FFN。新增或扩展这些算子时，不能只从 InfiniLM 内部调用方便出发发明一套新语义。

1. **接口对齐：**公开接口、命名、参数顺序、输入输出 shape 和语义应对齐 Transformers 或 vLLM 中至少一个主流实现；如两者存在差异，应明确选择其中一个作为主参考，并说明原因。
2. **参考来源：**PR 或设计说明中需给出对齐的框架和文件路径（例如 HuggingFace transformers 中 Gemma 4 的参考实现，或 vllm-project/vllm 中对应 attention / MoE / multimodal projection 实现）。
3. **语义一致：**不允许只对齐函数名但改变核心语义。对齐对象应覆盖输入 dtype、输入 shape、layout、mask 语义、position id 语义、expert routing 权重和缩放、输出 shape 与 dtype。
4. **无直接对应算子时的处理：**若主流框架没有独立暴露该算子，应优先拆解为上游框架已有的组合语义；PR 中需说明拆解方式和与参考实现的对照关系；不得创建与上游语义无法对照的私有算子接口。

## 5. 26B-A4B MoE 加分项

26B-A4B 是可选加分，不应阻塞必选模型。

**需要实现：**MoE FFN block、128 routed expert、1 shared expert、top-8 expert routing、expert dispatcher、expert parallel 基础支持、MoE checkpoint remap、MoE cache、MoE 推理路径。

**验收重点：**expert routing 与 HuggingFace 参考实现一致；输出与 dense 路径不混淆；不会把 MoE 权重错误加载进 dense FFN；不会把 shared expert 重复路由。

**实施要求：**必选 E2B / E4B / 31B 完成后再做 26B-A4B；26B-A4B 作为独立加分 milestone，不影响主题验收。

## 6. 预期代码改动

**新增文件：**

```text
csrc/models/gemma4/
├── gemma4_for_conditional_generation.cpp
├── gemma4_for_conditional_generation.hpp
├── gemma4_text.cpp
├── gemma4_text.hpp
├── gemma4_vision.cpp
├── gemma4_vision.hpp
├── gemma4_audio.cpp
├── gemma4_audio.hpp
├── gemma4_attention.cpp
├── gemma4_attention.hpp
├── gemma4_moe.cpp
├── gemma4_moe.hpp
├── gemma4_config.cpp
├── gemma4_config.hpp
└── gemma4_checkpoint.cpp
```

**同步修改：**

```text
python/infinilm/processors/
python/infinilm/modeling_utils.py
python/infinilm/multimodal/
test/models/gemma4/
```

**不允许：**大幅修改 `models_registry.hpp`；大幅修改通用 `TextCausalLM`；为 Gemma 4 单独引入新的全局 runtime 分支。

## 7. 必选验收标准

### 7.1 模型加载

- E2B / E4B / 31B 均能加载 safetensors；
- config 解析正确，`model_type = gemma4` 注册成功；
- checkpoint remap 正确，无权重缺失或多余 key。

### 7.2 文本推理

- text-only 输入可正常生成；
- 至少 20 条固定 prompt 的 greedy 输出与 HuggingFace 对齐；
- E2B / E4B / 31B 均通过，且不影响已有 InfiniLM 模型。

### 7.3 图文推理

- 支持 image + text → text；
- 单图输入通过，多图输入不 crash，输出与 HuggingFace 参考实现一致。

### 7.4 音文推理

- 支持 audio + text → text；
- E2B / E4B 必须支持，31B 不要求 audio，输出与 HuggingFace 参考实现一致。

### 7.5 无 operator-level CPU fallback 验收

- E2B / E4B / 31B 必须在主办方指定的沐曦 C550 设备参数下完成 text-only、image+text、audio+text 验证；
- 上述路径不得将中间张量搬到 CPU 执行算子后再搬回沐曦 C550；
- 26B-A4B MoE 的 router、expert dispatch、expert FFN 必须保持在沐曦 C550 上执行；
- 代码中不应新增静默 CPU 兼容路径，测试或日志中应能证明关键计算路径保持在沐曦 C550 上。

### 7.6 算子接口与 submodule 规范验收

- 新增算子接口需说明对齐的 Transformers 或 vLLM 参考实现；
- 需提供接口对照表，至少包含：框架与文件路径、函数或类名、输入参数、输出 shape / dtype、语义差异（若有）；
- 涉及 submodule 的改动必须运行对应仓库的格式化、构建和测试流程；若 submodule 有独立 `CONTRIBUTING.md`、格式化脚本或 CI 要求，必须优先遵守该 submodule 的要求。

## 8. 评分标准

### 8.1 基础分

| 内容 | 权重 |
|---|---:|
| E2B / E4B / 31B 文本推理 | 20% |
| E2B / E4B / 31B 图文推理 | 20% |
| E2B / E4B 音文推理 | 20% |
| 代码质量 / 测试 / 可合并性 / 性能 | 40% |
| **合计** | **100%** |

其中 40% 的工程与性能分拆分如下：代码质量、测试完备性、接口清晰度和可合并性占 30%；沐曦 C550 端到端性能占 10%。

### 8.2 性能评分方案

性能分只在作品通过正确性验收和入围基准后参与计算。性能子项按以下方式组织：

| 场景 | 性能子项权重 | 模型 |
|---|---:|---|
| text-only | 40% | E2B / E4B / 31B 等分 |
| image + text | 40% | E2B / E4B / 31B 等分 |
| audio + text | 20% | E2B / E4B 等分 |

**评分流程：**

1. 每个用例使用固定输入长度、固定输出 token 数、固定 batch size 和固定生成参数；text-only 使用 2048 token 输入、128 token 输出，image+text 和 audio+text 分别使用主办方预发布的固定媒体输入。
2. 每个用例先执行 1 次 warmup，再执行 3 次正式测量，取中位数。
3. 主指标为端到端生成吞吐，单位为 generated tokens/s；TTFT、prefill 时间和显存占用需记录，但不直接计分。
4. 对每个用例计算 `case_score = 最快入围方案的吞吐 / 该方案吞吐`，再按上表权重汇总得到 `performance_index`。
5. 性能得分为 `10% × performance_index`。若正确性、processor 行为或无 CPU fallback 检查失败，该方案的性能成绩无效。

若同一方案多次官方复测的吞吐差异超过 10%，主办方应保留测试日志并额外复测一次；仍不稳定时取复测中位数。

### 8.3 入围基准

达到以下全部条件才具备 `gemma4` 赛题入围资格：

- E2B、E4B、31B 均能加载 safetensors，config 解析、模型注册和 checkpoint remap 通过，无权重缺失或多余 key；
- E2B、E4B 通过 text-only、image+text、audio+text 固定集 correctness 验收；31B 通过 text-only 和 image+text 固定集 correctness 验收；
- 所有必要推理路径通过无 operator-level CPU fallback 检查；
- 模型级测试通过，且不影响已有 InfiniLM 模型；
- 改动文件已使用 `python scripts/format.py` 格式化；
- 代码可 review，不是一次性和硬编码 demo；
- 结赛分支已按通知 rebase 到最新主分支，并能配合主办方完成 review 和合并。

26B-A4B MoE、其他平台适配和其他工程增强均不计入入围门槛。

### 8.4 可选加分

| 内容 | 加分 |
|---|---:|
| 通过 26B-A4B MoE 的结构、正确性和性能补充验收 | +20% |
| 在沐曦 C550 之外，额外支持一个 CUDA 或 CUDA-like 平台，并通过该平台的 correctness 与无 CPU fallback 验收 | +5% |
| 在沐曦 C550 之外，额外支持一个昇腾或寒武纪平台，并通过该平台的 correctness 与无 CPU fallback 验收 | +10% |

每类平台加分最多计算一次；可选加分只影响入围后的排名和奖金分配，不降低入围基准。

## 9. 入围与奖金分配

总分为基础分与可选加分之和；只有先满足本题目的入围基准，基础分和可选加分才进入排名。本题最多设置 3 个获奖名额，按实际入围队伍数量分配该题奖金池：

| 入围队伍数 | 分配比例 | 等效份额 |
|---:|---:|---|
| 1 队 | 100% | 1 队独占奖金池 |
| 2 队 | 18:7 | 72% / 28% |
| 3 队 | 15:7:3 | 60% / 28% / 12% |

**补充规则：**

- 排名第一为总分最高的入围队伍，其后按总分从高到低排序；
- 总分相同时，以 correctness 固定集得分高者优先；仍相同由主办方按 review 质量和合并风险裁定；
- 无队伍满足入围基准时，该题奖金池不发放，后续处理由主办方另行公告；
- 若主办方程控原因需要调整入围名额，必须在赛前公布替代分配规则。

## 10. 合并与评审注意事项

### 10.0 赛制级交付要求

**格式化：**所有改动文件必须使用 InfiniLM 仓库自带格式化脚本 `python scripts/format.py`；提交前应确认格式化后代码仍可编译、测试通过；禁止为了通过格式化而引入无关重构。

**Rebase：**结赛时选手分支必须 rebase 到主办方指定的最新主分支；若主分支在评审期间发生更新，选手需按主办方通知再次 rebase；Rebase 后需重新运行必要测试并确认无回归。

**配合合并：**入围选手需配合主办方完成代码 review；需要按 review 意见修改代码、拆分 PR 或调整接口；需协助解决与其他赛题或主线改动的冲突；最终获奖结果以代码可合并、测试通过且主办方确认为准。

**Submodule 与算子接口要求：**

- 子模块代码必须符合对应仓库自己的代码要求，而不是只按 InfiniLM 侧习惯修改；
- 修改 InfiniCore / InfiniRT / InfiniOps / InfiniCCL 时，应优先阅读对应仓库的 README.md、CONTRIBUTING.md、格式化脚本、测试说明与 CI 配置；
- 新增算子的接口设计必须对齐 Transformers、vLLM 等主流开源框架中的至少一个实现，PR 中需明确参考实现路径和接口映射；若无法完全对齐，应给出语义差异、兼容策略和验证结果。

### 10.1 代码结构

- `gemma4` 与 `gemma4_unified` 应分目录实现，不应把 unified 实现塞进 `gemma4` 目录；
- 不应在 `model_factory` 中写 Gemma 4 专属分支。

### 10.2 公共框架修改

**允许少量修改：**processor 注册、multimodal input dispatch、checkpoint remap hook、config 解析辅助。

**不允许：**为 Gemma 4 修改全局 attention 语义；为 Gemma 4 修改通用 KV cache 语义；在不相关模型中引入行为变化。

### 10.3 测试要求

**最低测试集：**

```text
test/models/gemma4/
├── test_config.py
├── test_checkpoint.py
├── test_text_infer.py
├── test_image_infer.py
├── test_audio_infer.py
└── test_moe.py
```

- text-only 必测；image + text 必测；audio + text 必测（除非该模型本身不支持 audio）；
- 26B-A4B MoE 为可选加分测试；
- 不要求上传模型权重；
- 需要覆盖无 operator-level CPU fallback 检查，至少通过日志或设备断言确认关键算子路径保持在沐曦 C550 上。

## 11. 备注与参考资料

- 本文件中的规模与结构参数来自 Hugging Face 官方模型配置和 model card；
- 实际赛题可按权重可得性、机器资源和评审时间调整验收规模；
- 若官方模型配置发生变化，应以最新 `config.json` 为准。

**配套参考附件（C500 工作流及算子裁剪示例）：**`c500-basic-workflow.md`、`infiniops_ops_c500_basic.json`
