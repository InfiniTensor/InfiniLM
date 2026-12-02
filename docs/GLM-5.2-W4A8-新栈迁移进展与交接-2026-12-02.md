# GLM-5.2-W4A8 新栈迁移进展与交接（2026-12-02）

## 当前状态

- InfiniLM 分支 `glm52-w4a8-port` 已 rebase 到最新 main `3a630d18`（PR #631 fm9g70-serving-performance）。
- InfiniOps 分支 `glm52-w4a8-iluvatar` 已 rebase 到 main 记录的 `5c597e4b`，当前 HEAD `09e6a92`。
- 本轮完成了 Phase B：GLM-5.2 DSA 稀疏注意力路径接入新版 InfiniLM，TP=1 与 TP=16 tiny 前向/decode 均通过。

## Phase B 新增内容

- `csrc/global_state/forward_context.hpp`：新增 `mla_fp8_cache_vec`、`indexer_cache_vec`、`mla_vendor_cache_vec`、`dsa_topk_indices`、`dsa_request_ids`、`dsa_cu_seqlen_ks/ke`。
- `csrc/layers/rotary_embedding/rope.hpp`：新增 `cos_sin_cache()` 访问器供 fused indexer 使用。
- 新增 `csrc/models/glm_moe_dsa/glm_indexer.{hpp,cpp}`：wq_b/wk（W8A8）、weights_proj（BF16）、k_norm（带 bias 的 LayerNorm）；forward 调用 fused_fp8_indexer、fp8_indexer_logits、select_prefill/decode_topk_block_indices；TP>1 时 rank0 计算、其余 rank 清零后 allreduce。
- 新增 `csrc/models/glm_moe_dsa/glm_dsa_allocate_cache_tensors.{hpp,cpp}`：要求 `block_size=64`；MLA FP8 cache stride=656B；indexer stride=132B；可选 BF16 vendor shadow cache。
- `GlmForCausalLM::reset_cache`：DSA 配置下分配 FP8+indexer cache；非 DSA 保留 dense latent cache。
- `GlmModel::forward`：每步分配并初始化 `dsa_topk_indices`、`dsa_request_ids`，prefill 额外构建 `cu_seqlen_ks/ke`。
- `GlmMLAAttention::forward_paged_` 增加 DSA 分支：Fp8MlaRmsnormCache → indexer → MapDecodeRequestBlockIndices → TopkIndicesContextLens → Fp8SparseMla（或 vendor SparseFlashMla）。
- `csrc/execution/submit.hpp`：`check_owner` 允许 CPU host 张量（vendor prefill 的 counts 需要留在 host），仍拒绝跨 GPU 设备。

## 本轮修复的关键 Bug

1. InfiniOps linked 封装把 vLLM `map_decode/map_prefill` 声明成 `void`，实际返回 `at::Tensor`/`vector<at::Tensor>`，sret ABI 不匹配导致段错误；已在 `09e6a92` 修复。
2. `dequantize_kv_b_` 使用全量 `out_features`，TP>1 时越界读 sharded 权重；改为按实际 `weight->size(0/1)`。
3. tiny 冒烟模型的 MoE/dense intermediate 在 TP=16 下过小（8/32），vendor W4A8/scaled_mm 拒绝；已提升至 2048（真实模型 12288/16=768、2048/16=128 无此问题）。

## 验证

- tiny TP=1：`bash run58bg.sh glm_tiny.sh glm_tiny.sh phaseb-tiny-final-tp1.log` → rc=0。
- tiny TP=16：`bash run58bg.sh glm_tiny_tp16b.sh glm_tiny_tp16.sh phaseb-tiny-final-tp16.log` → rc=0。

## 后续工作

1. 4 层真实权重 fixture（含 shared/full indexer 混布）数值验证。
2. 全量 78 层模型加载与生成验证（NFS 加载慢；index.json 与文件头 key 不一致——文件头为 `weight_scale`，index 为 `weight_scale_inv`，raw 路径按文件头读取，可用）。
3. 去掉 `prepare_dsa_forward_` 中的 per-step host 同步（改为引擎侧下发 request_ids/cu_seqlen）。
4. 性能调优：vendor sparse 路径切换、topk allreduce 优化。
