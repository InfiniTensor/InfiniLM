# References

1. HuggingFace Transformers — Gemma4Unified modeling reference (`Gemma4UnifiedTextDecoderLayer`,
   `Gemma4UnifiedTextAttention`, `Gemma4UnifiedTextMLP`, `Gemma4UnifiedVisionEmbedder`),
   local copy `/data/ref/t_model.py`, upstream https://github.com/huggingface/transformers
2. InfiniLM model adaptation guide — `MODELS.md`（`TextDecoderLayer` / `TextModel` /
   `TextCausalLM` 模板、模型注册宏、KV cache 约定）
3. InfiniLM 参考模型实现：`csrc/models/qwen3/qwen3_attention.*`（自定义 attention 模板）、
   `csrc/models/qwen3_vl/qwen3_vl_for_conditional_generation.*`（多模态顶层组装）、
   `csrc/models/fm9g/fm9g_for_causal_lm.*`（模块组合与 config 后处理）
4. gemma-4-12B-it 权重与配置：`/data/gemma-4-12B-it/config.json` 与
   `model.safetensors`（23.9GB，实测 677 个 key）
5. HuggingFace Gemma 权重 remap 规则：`python/infinilm/gemma4_unified_remap.py`
6. InfiniCore（InfiniRT / InfiniOps / InfiniCCL）https://github.com/InfiniTensor/InfiniCore
