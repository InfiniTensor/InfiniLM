# REFERENCE.md · 引用与来源清单（赛道 3 · P1 多模态前缀复用）

> 原则：凡本作品使用、对照或改写的第三方代码与资料，逐项列出来源与许可；仅"思路借鉴"也标注。
> 版本基准：`InfiniLM` main `0089e45`（2026-12-23，#679）。所有行号对应该 commit。

> 提交说明：本 PR 分支基于 `InfiniLM` main `422b08c`（2026-12-25，#685 合入后）创建；行号锚点仍以上述 0089e45 口径为准（0089e45..422b08c 区间未触及本补丁涉及文件）。

## 1. 上游源码（Apache-2.0，以参赛仓库实际 LICENSE 为准）

| # | 路径 | 用途 | 位置锚点 |
|---|---|---|---|
| 1 | `python/infinilm/llm/prefix_cache.py` | 被改写的块哈希入口 `hash_block_tokens`（v1 schema `InfiniLM-prefix-cache-v1`） | 本补丁新增 `media_content_digest` / `mm_mapping_digest` / `block_mm_items` / `mm_prefix_cache_enabled` |
| 2 | `python/infinilm/llm/request.py` | `initialize_block_hashes` 只使用 `prompt_token_ids`（原 L313）；`mm_token_index_mappings` 定义于 L163 附近 | 补丁改为按块装配 `mm_items` |
| 3 | `python/infinilm/llm/scheduler.py` | 多模态前缀缓存排除处 | L354 附近 TODO 原文（见下） |
| 4 | `python/infinilm/llm/static_scheduler.py` | 同上（静态调度器） | L150 附近同一 TODO |
| 5 | `python/infinilm/llm/llm.py` | 输入处理与 mm mapping 生产 | `LLM.generate` / `AsyncLLMEngine` 注入点 |
| 6 | `python/infinilm/multimodal/multimodal.py` | 图像/视频加载与预处理（`_load_image` 对 data URL 的规整） | 新增 digest 函数 |
| 7 | `python/infinilm/processors/*_processor.py` | `get_mm_token_index_list` 返回字段的真实形状（`start_index`/`end_index`/`identifier`） | 如 `videonsa_processor.py:515`、`qwen3_5_processor.py:511`、`ernie4_5_vl_processor.py:412` |
| 8 | `python/infinilm/llm/cache_manager.py` | `BlockManager` 的 `hash_to_block_ids`、eviction、前缀匹配逻辑（本补丁零改动，作为对照基准） | 第 2 层对拍以其为真源 |
| 9 | `python/infinilm/server/agent_protocol.py` | 仅赛道 4 使用，本赛道无关（列出以免混淆） | — |

**被引用的上游 TODO 原文**（`scheduler.py:354` / `static_scheduler.py:150`）：
`# TODO: Remove the multimodal exclusion once media-aware prefix hashing and model-side cache-boundary handling are supported.`

## 2. 第三方库

| 库 | 用途 | 许可 |
|---|---|---|
| `xxhash` | 块哈希实际使用的 xxh3_128（缺失时对拍脚本回退 `blake2b-128`，真机环境以 xxhash 为准） | BSD-2-Clause |
| `Pillow` (PIL) | 图像解码与 RGB 归一（`image_content_digest` 取摘要前的像素来源） | HPND |
| `numpy` | 像素/帧序列摘要的字节化 | BSD-3-Clause |
| `pytest`（可选） | 若按上游习惯改写成 pytest 用例 | MIT |

## 3. 参考资料（思路借鉴，无代码复用）

| # | 资料 | 借鉴点 |
|---|---|---|
| 1 | vLLM `PrefixCachingBlockAllocator` / automatic prefix caching 设计文档 | 前缀块哈希链与"整块命中"口径；本补丁沿用其"父哈希 + 块内容"结构 |
| 2 | SGLang RadixAttention 论文与实现说明 | 多轮同图复用视觉 KV 的收益模型 |
| 3 | Qwen2.5-VL / ERNIE-4.5-VL 官方处理流程（动态分辨率 patch 化、mrope 位置编码） | 图像 token 区间与位置编码衔接，第 5 层对拍关注点的来源 |

## 4. 本作品自研部分

`赛道3-推理引擎/p1-multimodal-prefix-reuse/` 下全部文件：`mm_prefix_hash.py`、5 个对拍脚本、`run_all_parity.sh`、`设计说明.md`、`p1-multimodal-prefix-hash.patch`。

## 5. 待补（提交前）

- [ ] 引用版本号钉到最终 PR 基线的 commit（若上游在提 PR 前有新提交，需重跑六层对拍并更新锚点）
- [ ] 补 Qwen2.5-VL 相关代码/文档的精确 URL 与版本
- [ ] 确认各开源项目的许可文本随 PR 附上（如赛题要求）

> AI生成
