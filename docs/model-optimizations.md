# Per-engine model optimizations

Select optimizations when creating the engine. No checkpoint edits are needed.
To change a weight layout or a captured execution path, restart the engine with
the new options. Use the same options on all pipeline stages.

```bash
python examples/test_infer.py --model "$MODEL" --device cuda --tp 2 \
    --enable-paged-attn --attn flash-attn --tp-parallel-lm-head \
    --prompt "What is the capital of France?"
```

The same switches work with `examples/bench.py` and
`python/infinilm/server/inference_server.py`. A bare switch enables the option.
For example, `--tp-parallel-lm-head` and `--tp-parallel-lm-head=true` are
equivalent. Use `--tp-parallel-lm-head=false` to disable it explicitly.
Explicit values override the checkpoint setting for this engine only.
If omitted, LM head sharding follows the checkpoint or the model's declared
default. Without either setting it stays off. Enabling an optimization
still requires a supported model, device, layout and parallel configuration.

| CLI switch | Effect |
|---|---|
| `--tp-parallel-lm-head` | Shard the output projection on supported `TextCausalLM` models and gather logits. Requires TP > 1, a valid communicator, an evenly divisible vocabulary and compatible output dtype. Qwen3.5 supports this. Qwen3-Next uses its own replicated head. |
| `--pack-gdn-input-projections` | Load dense GDN input projections directly into one weight matrix for a single GEMM. Clover keeps separate projections. |
| `--gdn-fused-output-gate` | Fuse GDN normalization and output gating when available. |
| `--fuse-shared-expert-into-routed` | Include the shared expert in routed execution on compatible MoE models with EP disabled. Clover always keeps its separate shared MLP. |
| `--moe-fused-decode` | Use dense MoE kernels for eligible small batches. Unsupported shapes keep the grouped path. |

## Python

Pass an `OptimizationConfig` to `LLM`, `AsyncLLMEngine` or `InferEngine`.
Each field accepts `True`, `False` or `None` (no override).

```python
from infinilm import LLM, OptimizationConfig

llm = LLM(
    model_path=model_path,
    device="cuda",
    tensor_parallel_size=2,
    cache_type="paged",
    optimizations=OptimizationConfig(
        tp_parallel_lm_head=True,
        pack_gdn_input_projections=False,
    ),
)
try:
    for rank, state in enumerate(llm.engine.model_runner.model_engine.state_dict()):
        print(rank, state["lm_head.weight"].shape)
finally:
    llm.close()
```

For Qwen3.5-0.8B with TP=2, each rank's LM head has shape
`[124160, 1024]` when sharded and `[248320, 1024]` when replicated.
