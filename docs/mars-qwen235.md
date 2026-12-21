# Qwen3-235B-A22B-Instruct-2507 on Mars X203

Use eight 64 GiB devices on the same host with TP8. The BF16 checkpoint
and the compressed-tensors W8A8 checkpoint use the same 94-layer model.
W8A8 uses INT8 expert weights and input activations. Attention and the
paged KV cache remain BF16. The benchmark uses greedy decoding with
device graphs, no MTP and no prefix caching.

## Runtime

Use the InfiniCore revision pinned by this branch, including its InfiniRT,
InfiniOps and InfiniCCL revisions. The test environment used HPCC 3.9,
Python 3.10, PyTorch 2.10 and the C++11 ABI. Install InfiniRT with Mars
and CPU support. Use the same prefix for the remaining components.

```bash
S=$PWD/third_party/InfiniCore/submodules
O=$S/InfiniOps
cmake -S "$O" -B "$BUILD/ops" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DWITH_MARS=ON -DWITH_CPU=ON \
  -DCMAKE_C_COMPILER="$O/scripts/htcc_wrapper.sh" \
  -DCMAKE_CXX_COMPILER="$O/scripts/htcc_wrapper.sh" \
  -DWITH_TORCH=ON -DWITH_LINKED=OFF -DINFINI_OPS_TORCH_OPS=argmax \
  -DGENERATE_OPERATOR_CALL_INSTANTIATIONS=ON -DGENERATE_PYTHON_BINDINGS=OFF \
  -DINFINI_OPS_OPS="$O/scripts/configs/infiniops_ops_mars_qwen3_moe.json" \
  -DPython_EXECUTABLE="$(command -v python3)"
cmake --build "$BUILD/ops" --target infiniops
cmake --install "$BUILD/ops"
cmake -S "$S/InfiniCCL" -B "$BUILD/ccl" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$INFINI_ROOT" \
  -DINFINI_RT_ROOT="$INFINI_ROOT" -DWITH_MARS=ON -DWITH_HCCL=ON \
  -DAUTO_DETECT_DEVICES=OFF -DWITH_ASCEND=OFF -DWITH_OMPI=OFF -DWITH_MPICH=OFF
cmake --build "$BUILD/ccl" --target install
xmake f -y -m release --cxx11-abi=1
xmake _infinilm
```

Put the matching Python package and native extension on the Python
search path. Install `libinfinilm_runtime.so` and all three SDK libraries
under `infinilm/_lib`. Check the actual shared libraries used by the
process before comparing builds.

## Communication checks

Run the eight-rank test in `InfiniCCL/tests/mars` before benchmarking.
This is important on HPCC 3.9 with `HCCL_FC_MAX_BLOCKS=36`. The device
library can return a partial sum for 17 rows of 4096 BF16 elements even
when 16 rows pass. The pinned InfiniCCL version splits BF16 sums above
128 KiB through 256 KiB in that configuration. Using a different build
without this change can corrupt generation. Pass `--fc-blocks 0` for the
default HCCL configuration. Do not export the tuned setting globally.

## Reproduce the comparison

Run each engine in a fresh process on the same idle node. Use vLLM Mars
0.29.0 for the reference and the InfiniLM build above for both candidates.
Set `BF16` and `W8A8` to the respective checkpoint directories.

```bash
set -e
export HPCC_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bench=scripts/bench_mars_qwen235.py
VLLM_WORKER_MULTIPROC_METHOD=fork python3 -u "$bench" run vllm "$BF16" >vllm.log 2>&1
python3 -u "$bench" run bf16 "$BF16" >bf16.log 2>&1
python3 -u "$bench" run w8a8 "$W8A8" >w8a8.log 2>&1
python3 "$bench" compare vllm.log bf16.log w8a8.log
```

The reference uses 2048 batched tokens, 0.93 GPU memory utilization and
the default HCCL settings. InfiniLM uses 3840 batched tokens for BF16
and 4096 for W8A8. A 4096-token BF16 prefill exhausted memory on the
tested host. Both candidates use 512 pages of 256 tokens, a sharded LM
head, grouped attention, and graph batch sizes 1, 4, 8 and 16. BF16 also
shards the embedding. A bounded burst of up to 64 initial prefill chunks
prioritizes full offline batches and can delay the first output. The
global scheduler default remains unchanged. The KV capacity differs
between engines and can affect throughput for 16 long requests.

The CLI enables two optional Mars paths. `INFINILM_MARS_BATCH_UPLOAD=1`
stages seven graph inputs in pinned host memory and synchronizes once.
`INFINILM_MARS_QK_CACHE=1` combines Q/K RMSNorm, rotary embedding and
paged KV writes for BF16 decode with eight query heads per KV head
and head dimension 128 on each rank. Other shapes retain the separate
cache update. The benchmark also caches decoded text for individual
vocabulary pieces. Pending UTF-8 spans still decode together. No model
outputs or KV pages are shared across requests.

Each engine first processes 3840 copies of token 10 and generates one
token. The CLI prints its duration separately. Use the same
`--startup-prefill` on all three runs, or set it to 0 on all three
to omit this extra warmup. Each candidate also answers a short question
before the common 4 × 128 warmup. Five measured batches follow in order.
Batch sizes and lengths are 16 × 128, 4 × 1024, 4 × 4096, 16 × 1024
and 16 × 4096. Each request generates exactly as many tokens as its
input length with EOS ignored. Output tokens per second include request
submission, prefill, decoding and result assembly. Weight loading, graph
capture, input generation, chat checks and warmups are excluded.

The comparison verifies the input digests, case order, elapsed times
and rates. New logs include engine, host, prefill and completion metadata
for additional checks. Older logs require separate verification of the
host, graph capture, chat checks and scheduler steps. The command exits
with status 1 on a performance miss. Every row requires BF16 throughput
at least 1.2 times vLLM BF16 and W8A8 throughput at least equal to BF16.
The five chat prompts are smoke tests. Random input throughput does not
measure language quality.
