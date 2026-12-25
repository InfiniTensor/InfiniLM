# Gemma 4 参考资料与使用说明

提交账号为 `luis-233`。本文列出当前实现和验证工作使用的主要资料，具体的输入、输出、数据类型及语义差异见 [算子接口对照表](docs/gemma4_interface.md#3-infiniops-新增与扩展算子对照表)。

- 赛方《2026 秋季推理赛题》题目 1 和 `gemma4_eval_package.zip` 提供模型范围、固定输入、服务接口和基准参数。未随代码分发权重、媒体或私有评测环境。
- [Hugging Face Transformers Gemma 4](https://github.com/huggingface/transformers/tree/v5.24.1/src/transformers/models/gemma4) 的配置、处理器和模型实现用于核对 PLE、KV 共享、位置编码、多模态输入、专家路由和生成结果。权重与配置来自 Google 官方 Gemma 4 模型。
- [vLLM fused MoE](https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/fused_moe) 用于核对专家分桶、排序、填充和激活语义。
- [PyTorch ATen](https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/native_functions.yaml) 和 [FlashAttention](https://github.com/Dao-AILab/flash-attention/blob/v2.6.3/flash_attn/flash_attn_interface.py) 用于比对逐元素计算、变长注意力和 KV 缓存接口。
- 模型沿用 InfiniLM 现有注册、调度和执行机制。底层实现基于 [InfiniOps](https://github.com/InfiniTensor/InfiniOps)，通过独立 PR 提交。
- 开发和提交过程中使用了 OpenAI Codex 辅助源码分析、实现、测试、冲突处理和文档整理。历史设备数据与本次主机验证分列，设备复测仍需完成。
