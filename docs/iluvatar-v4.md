# DeepSeek V4 Flash W4A8 on BI-V150

This experimental target requires a compressed-tensors packed INT4 checkpoint,
TP8, CoreX 4.5 and matching native InfiniRT, InfiniCCL and InfiniOps builds.
Build the extension with the same profile used at runtime.

```bash
export INFINILM_V4_PROFILE=$(python3 scripts/deepseek_v4_profile.py "$MODEL")
test "$INFINILM_V4_PROFILE" = packed_int4
xmake f -y -m release --cxx11-abi=0
xmake build _infinilm
xmake install infinilm_runtime
xmake install _infinilm
bash scripts/serve_iluvatar_v4.sh "$MODEL" --port 19865
```

For a classic one-token MTP draft, append
`--enable-deepseek-v4-mtp --draft-model "$MODEL" --num-draft-tokens=1`.
The native server uses 64 pages for initial checks. Size V4_BLOCKS for
the full concurrent token budget before benchmarking. Verify graph replay,
token counts and greedy outputs before using throughput numbers.
