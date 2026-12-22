# DeepSeek V4 Flash W4A8 on BI-V150

This experimental target requires a compressed-tensors packed INT4 checkpoint,
TP8, CoreX 4.5 and matching native InfiniRT, InfiniCCL and InfiniOps builds.
After installing InfiniRT and InfiniCCL into INFINI_ROOT, configure the pinned
InfiniOps checkout with the CoreX compiler environment active. Use a clean
build directory and keep the SDK and extension on the same C++ ABI.

```bash
OPS="$PWD/third_party/InfiniCore/submodules/InfiniOps"
cmake -S "$OPS" -B build/ops-iluvatar \
  -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" -DINFINI_RT_ROOT="$INFINI_ROOT" \
  -DWITH_ILUVATAR=ON -DWITH_CPU=ON -DWITH_TORCH=ON \
  -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON \
  -DINFINI_OPS_OPS="$OPS/scripts/configs/ops_iluvatar_deepseek_v4_w4a8.json"
cmake --build build/ops-iluvatar --target infiniops
cmake --install build/ops-iluvatar
```

Check the checkpoint layout and build the shared extension.

```bash
layout=$(python3 scripts/deepseek_v4_profile.py "$MODEL")
test "$layout" = packed_int4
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
