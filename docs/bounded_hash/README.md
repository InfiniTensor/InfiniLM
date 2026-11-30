# Opt-in routing for complete replicas

Run a native text server per replica. Each replica performs both prefill and decode. Enable its authenticated token contract with `--bounded-hash-backend-key-env` and select `--bounded-hash-cache-policy prefix_lru`. An explicitly enabled gateway can then route with `bounded_hash_v3`. The capacity-safe `round_robin` mode holds the model, cache policy, page budget and in-flight limit fixed for routing comparisons. An ordinary server uses its native cache, sampler, graph setting and scheduling options. Only an opted-in backend installs the cache observer, measures its build identity and registers the contract endpoint.

The contract supports dense Qwen3/Llama text generation with paged prefix caching, whole prefills, PP1 and no KV transfer, speculative decoding, tool parser or MoE expert parallelism. Supply a descriptive hardware ID for each compatible pool. NVIDIA and MetaX providers identify the assigned devices. TP2 additionally verifies that both native ranks own the expected BF16 parameter shards and KV tensors. Other backends retain the TP1 path using their explicit hardware ID. Use separate pools and calibration for different deployments.

## Build the CUDA reference deployment

Use Linux, GCC/G++, CMake, xmake, a CUDA 12.6 development toolkit and an SM80 system. The steps below use CPython 3.12, PyTorch 2.8.0+cu126 and a local Qwen3-32B BF16 checkpoint. Run them in Bash from this checkout.

```bash
git submodule update --init --recursive
python3.12 -m venv ../routing-venv
source ../routing-venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install pybind11==3.0.4 transformers==4.56.1 tokenizers==0.22.0 safetensors \
    numpy scipy janus fastapi uvicorn httpx jsonschema jinja2 xxhash Pillow tqdm pyyaml libclang
python -m pip install --no-deps \
  'https://github.com/flashinfer-ai/flashinfer/releases/download/v0.6.7/flashinfer_jit_cache-0.6.7%2Bcu128-cp39-abi3-manylinux_2_28_x86_64.whl#sha256=40139f1aab5435d9cb5ac0261883bf26740ba26680a9e2c9d7703168a6b4648d' \
  'https://files.pythonhosted.org/packages/50/6f/23740f06829030704e6f8f1f7093a06b7a68f904baa40053a5f594705bae/apache_tvm_ffi-0.1.10-cp312-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl#sha256=73d478395a8625dd92fde7b7fd92b4719f18f480b78336e422cb66cc7985213d'
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
export BUILD_DIR="$(realpath -m ../routing-sdk)"
bash examples/bounded_hash/build_cuda.sh
export PYTHONPATH="$PWD/python"
export INFINI_ROOT="$BUILD_DIR/prefix"
export LD_LIBRARY_PATH="$PWD/python/infinilm/_lib:$CUDA_HOME/lib64:$(python -c 'import torch,pathlib; print(pathlib.Path(torch.__file__).parent/"lib")'):$(python -c 'from importlib.util import find_spec;print(next(iter(find_spec("nvidia.nccl").submodule_search_locations))+"/lib")')"
```

The recipe builds the pinned InfiniRT, InfiniCCL, InfiniOps and InfiniLM sources. It includes the CPU, CUDA, native FlashAttention, Marlin and Torch providers. FlashInfer supplies the NVIDIA top-k/top-p sampling operator through the pinned SDK's TVM-FFI adapter. The two wheels above provide the native sampling libraries. Their loaded contents are included in the backend's calibration identity. Standard CMake `-DFETCHCONTENT_SOURCE_DIR_*` arguments can point to local copies of the pinned source archives. Normal InfiniLM builds can use the repository's [native build instructions](../../README.md). The historical A100 qualification used a separate greedy-only build.

## Calibrate one independent replica

Choose free loopback ports outside the OS ephemeral range. Set `MODEL_DIR` to the complete local checkpoint. Use the same device class, TP size, dtype, KV layout and serving settings for calibration and production. The 32B example intentionally requests greedy decoding and omits `--enable-graph`. Keep the environment and the following Bash array in each shell used below.

```bash
export MODEL_DIR=/path/to/Qwen3-32B
export STATE="$(realpath -m ../routing-deployment)"
mkdir -m 700 -p "$STATE"
(umask 077; python -c 'import secrets;print(secrets.token_hex(32))' > "$STATE/replica.key")
export INFINILM_REPLICA_KEY="$(cat "$STATE/replica.key")"
export INFINILM_MAX_NUM_BATCHED_TOKENS=8192
TP=2
args=(--device nvidia --model "$MODEL_DIR" --dtype bfloat16 --tp "$TP" --host 127.0.0.1
      --enable-paged-attn --attn flash-attn --num-blocks 128 --block-size 256 --max-batch-size 3
      --max-cache-len 8224 --max-new-tokens 32 --temperature 0 --top-p 1 --top-k 1 --ignore-eos
      --moe-ep-backend disabled --ep 1 --bounded-hash-backend-key-env INFINILM_REPLICA_KEY
      --bounded-hash-max-inflight 3 --bounded-hash-cache-policy prefix_lru --bounded-hash-hardware-id "A100-TP$TP")
USE_TORCH=0 python examples/bounded_hash/workload.py --model "$MODEL_DIR" --out "$STATE/inputs"
mkdir "$STATE/calibration"
CUDA_VISIBLE_DEVICES=0,1 INFINILM_ROUTING_IDENTITY_OUT="$STATE/calibration/identity.json" \
  python examples/bounded_hash/calibration_server.py --calibration-log "$STATE/calibration/forwards.jsonl" \
  "${args[@]}" --port 15001 --master-port 15011
```

After the calibration server reports ready, run the following in a second shell with the same exported environment. Stop the calibration server when the fit finishes. Use a new calibration directory for each run.

```bash
python examples/bounded_hash/calibrate.py --url http://127.0.0.1:15001 \
  --model "$(basename "$MODEL_DIR")" --workload-dir "$STATE/inputs" \
  --observations "$STATE/calibration/forwards.jsonl" --output "$STATE/cost.json"
```

The synthetic workload generator checks the tokenizer and three reference input digests. Calibration uses 55 independent requests, 16 prefill points and decode batches of 1, 2 and 3. The disposable wrapper synchronizes visible ranks around each model forward. Its times include CPU submission and result transfer. Normal serving uses the native forward. Each backend computes its identity from the loaded extension and DSOs, package sources, checkpoint metadata, tokenizer, device and execution settings. The gateway checks that real contracts match the calibration identity and declared capacity. A changed model, runtime, TP layout or build requires a new compatible cost file.

## Start four replicas and choose a policy

Set the allocation below to the four pairs assigned to the job. Run from the shell defining `args`. Keep the recorded PIDs for shutdown. To use TP1, set the array's TP size and hardware ID accordingly, expose one device per process and calibrate with that topology.

```bash
pairs=(0,1 2,3 4,5 6,7)
pids=()
for i in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES="${pairs[i]}" INFINILM_ROUTING_IDENTITY_OUT="$STATE/identity-$i.json" \
    python -m infinilm.server.inference_server "${args[@]}" --port "$((15101+i))" \
    --master-port "$((15110+16*i))" > "$STATE/backend-$i.log" 2>&1 &
  pids+=("$!")
done
```

After all four backends report healthy, generate the two gateway configurations. The example below uses port 15100 for the gateway and 15101–15104 for replicas.

```bash
python - <<'PY'
import json, os
from pathlib import Path
state = Path(os.environ["STATE"])
for policy in ("bounded_hash_v3", "round_robin"):
    cfg = json.loads(Path("docs/bounded_hash/gateway.example.json").read_text())
    cfg.update(enabled=True, routing_policy=policy, port=15100, state_lock=str(state/"gateway.lock"),
               expected_request=dict(prompt_tokens=8192, output_tokens=32, shared_tokens=7936),
               backends=[dict(url=f"http://127.0.0.1:{15101+i}", key_env="INFINILM_REPLICA_KEY") for i in range(4)])
    if policy == "bounded_hash_v3":
        cfg["cost_file"] = str(state/"cost.json")
    else:
        for key in ("cost_file", "skew", "virtual_nodes", "cache_ttl_s", "warm_wait_ms"):
            cfg.pop(key)
        cfg["contract_compatibility_file"] = str(state/"cost.json")
    (state/(policy+".json")).write_text(json.dumps(cfg))
PY
python -m infinilm.server.bounded_hash_gateway --config "$STATE/bounded_hash_v3.json"
```

Send a request from the second shell. The actual token IDs and admission receipt are available with streaming and non-streaming responses. To switch to D, stop the gateway and run it with `--config "$STATE/round_robin.json"`. For cold comparisons restart the replica pool between policies. In the replica shell, `kill "${pids[@]}"` stops the four recorded processes.

```bash
python - <<'PY'
import json, os, httpx
from pathlib import Path
row = json.loads((Path(os.environ["STATE"])/"inputs/workload.jsonl").open().readline())
r = httpx.post("http://127.0.0.1:15100/v1/chat/completions",
               json=dict(row["body"], model=Path(os.environ["MODEL_DIR"]).name, return_token_ids=True), timeout=300)
r.raise_for_status()
data = r.json()
print(len(data["prompt_token_ids"]), len(data["generated_token_ids"]), data["x_admission"])
PY
```

## Admission and failure handling

V3 queries every logical replica in parallel. Backends tokenize through the native processor and return instance-scoped token and prefix digests. The gateway reserves all pages for the prompt plus maximum output before submitting a single generation POST. V3 uses 128 virtual nodes, up to two persistent hot owners, skew 1.25 and a five-second cache-hint TTL. A beneficial wait is bounded by the smaller of 1,000 ms and 25% of the estimated cold/warm prefill savings. A hint can affect placement but never reduces a reservation. Round robin reserves the configured full envelope at a healthy replica and checks that replica's contract once. With 32,768 positions, 256-token pages and a maximum of three in flight, 8,192+32 tokens reserve 8,448 positions per request.

Completion, cancellation and failed streams release their lease. An uncertain generation quarantines its backend. A restarted backend has a fresh instance ID and invalidates the old cache hints. RR recovery authenticates a control-plane contract at `/internal/bounded-hash/recover/{worker}`. Each backend pool belongs to one gateway. Keep its internal endpoints and replica key private.

## Evidence

The [A100 source correspondence](https://github.com/nhcf/InfiniLM/blob/b3269ad4b88a1a148d05fbe552cefad585bfeb1a/docs/bounded_hash/a100/PROVENANCE.md), [A100 benchmark](https://github.com/nhcf/InfiniLM/blob/b3269ad4b88a1a148d05fbe552cefad585bfeb1a/docs/bounded_hash/a100/REPORT.md) and [release validation](https://github.com/nhcf/InfiniLM/blob/b3269ad4b88a1a148d05fbe552cefad585bfeb1a/docs/bounded_hash/a100/VALIDATION.md) identify that historical checkout. [W64 32B per-round receipts](history/W64_32B.md) cover two independent C550 experiments. [Historical MUSA results and V3 attribution](history/README.md) retain the original experiment scope. The [rebased checkout validation](VALIDATION.md) covers the current integration.
