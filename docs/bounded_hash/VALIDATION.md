# Rebased checkout validation on NVIDIA A100

InfiniLM served Qwen3-32B BF16 on eight A100-SXM4-80GB GPUs. The measurements and screenshot below come from [`98a3a6c5009cfe553bf11946b04b68925e6d98a7`](https://github.com/chengcuiping/InfiniLM/commit/98a3a6c5009cfe553bf11946b04b68925e6d98a7) on upstream main [`3a630d18024f781d58450ada534c9318ac3c04f9`](https://github.com/InfiniTensor/InfiniLM/commit/3a630d18024f781d58450ada534c9318ac3c04f9). A subsequent change addressed cancellation during a capacity grant on Python 3.10. The [test results on PR #616](https://github.com/InfiniTensor/InfiniLM/pull/616) identify the final head, its independent calibration and its repeated B/D checks. The full three-round performance experiment used a separate build. [Historical A100 report](https://github.com/nhcf/InfiniLM/blob/b3269ad4b88a1a148d05fbe552cefad585bfeb1a/docs/bounded_hash/a100/REPORT.md)

## Build and host regressions

A clean recursive checkout and an empty build directory produced the SM80 extension, LM runtime, InfiniRT, InfiniOps and InfiniCCL using CPython 3.12, PyTorch 2.8.0+cu126 and CUDA 12.6. The build used the checked-in recipe and cached external **source** archives. The main gitlinks include InfiniCore `b350edf6d06f6c312ac7eb2c115008799e05e5e6`, InfiniOps `5c597e4b09d6717fb17727d6232eb410e6a0879f`, InfiniRT `c0810cfef8f4e4c00a3bc404c2831428ac37b9bc` and InfiniCCL `93ed9b43d92361ae70a013d274814a9639765064`. Process mappings placed the extension and four project libraries in the checkout. The native sampling test also checked the loaded origins of `sampling.so` and `libtvm_ffi.so`. Their SHA256 digests matched the pinned SDK inputs. The cost model was fitted on a disposable replica, then its runtime identity matched each new serving replica. [Build and calibration commands](README.md)

The following passed in the build environment. The format check used the repository's CI version of Ruff, 0.15.20.

```bash
python -m pip install pytest ruff==0.15.20 colorama
python scripts/format.py --ref 3a630d18024f781d58450ada534c9318ac3c04f9 --check
python -m pytest -q -p no:cacheprovider \
  test/service/test_{agent_protocol,processor_contracts,bounded_hash_router,bounded_hash_prefix_lru,bounded_hash_tp2_layout,round_robin_router}.py \
  test/runtime/test_chunked_prefill_sched.py
python -m unittest discover -s test/scripts -p test_base_config_device_detection.py -v
g++ -std=c++17 -O2 -Icsrc/engine test/native/parallel_topology_test.cpp \
  csrc/engine/distributed/dist_config.cpp -o "$BUILD_DIR/test_parallel_topology"
"$BUILD_DIR/test_parallel_topology"
```

- The seven pytest modules passed **266 tests**. The suite emitted one warning about reloading NumPy. Coverage includes agent/processor protocols, scheduler and cache behavior, mixed/chunked prefill, concurrent admission, cancellation and incomplete streams, single release, quarantine, and invalidation of stale hints on restart.
- All **9** device-selection tests passed. The native topology test passed **540 mappings and 18,576 ranges**.

After the capacity-grant cancellation fix in [`fbbd570e`](https://github.com/chengcuiping/InfiniLM/commit/fbbd570e86516d9908727c46e263bb4ceae4574c), CPython 3.10.12 passed all 29 cases in the four routing modules. To repeat in a Python 3.10 environment, run `python -m pytest -q test/service/test_{bounded_hash_router,bounded_hash_prefix_lru,bounded_hash_tp2_layout,round_robin_router}.py`.

## Model and service checks

| Check | Observed result |
|---|---|
| TP2 cold → warm → restarted cold | All three requests matched all 8,192 expected input IDs and returned 32 generated IDs. Initial cache hits were 0, 7,936 and 0. The fresh process had a new instance ID. Replaying the warm request after restart returned the same generated IDs. |
| Both ranks participated | A read-only prefill probe bracketed the first native forward. The first scheduled K page changed on both ranks. Each held 4,294,967,296 bytes of BF16 KV. The production path checked the native rank, device, checkpoint shards and KV shape on startup. |
| Independent TP2 cost model | 55 requests yielded 1,120 synchronized forward observations, 16 prefill samples and decode batches of 1, 2 and 3. The same compatible cost identity passed at four new replicas in each pool. |
| TP1 | A single A100 loaded the full Qwen3-32B checkpoint. Two 8,192-input/32-output requests hit 0 then 7,936 tokens. |
| Ordinary TP2 server | Native mixed batching with 2,048-token chunks served an 8,192/32 request. The internal contract returned HTTP 404 and the response omitted routing metadata. The stock streaming client completed 64/64 requests at C20. Four calls with the same prompt, temperature 1.25, top-k 64 and top-p 0.95 returned four distinct 32-token completions. The stock single-request example completed on two GPUs. |
| Other platforms and scope | This A100 job had no MetaX or MUSA device. The offline engine microbenchmark and the C-Eval/MMLU accuracy suite were skipped. Neither measures HTTP routing. Hardware coverage in this run is Qwen3-32B BF16. |

### Reduced paired run

One fresh four-TP2 pool ran B and a second fresh pool ran D. Each replica first received one unrelated, direct diagnostic warmup. Both gateways then received the same diagnostic request, all 64 synthetic learning rows and the first 32 formal rows of the frozen 192-row workload. Both phases used closed-loop concurrency 16. Every request checked its token IDs and length. The canonical workload SHA256 was `921a8f90dd68e392a168382cb653cabb2a0d7b840b34713ab335a13e19548db2`. The gateway and backends were started via the [public deployment commands](README.md).

| Policy | Contracts per probe | Generation POSTs per probe | Learning / measured wall time (s) | Total contracts / generations | Peak in flight / reserved per replica | Final active / reserved per replica |
|---|---:|---:|---:|---:|---:|---|
| B · V3 | 4 | 1 | 18.97 / 8.98 | 388 / 97 | 3 / 25,344 | 0 / 0 on all four |
| D · same-cache RR | 1 | 1 | 24.67 / 12.81 | 97 / 97 | 3 / 25,344 | 0 / 0 on all four |

Each probe reserved 8,448 positions. Both policies returned to zero after the probe and again after the paired workload. The totals include the probe and exclude the four direct warmups. Each successful gateway generation corresponds to one successful POST in the backend access logs. The timings describe one reduced functional check in B–D order. Performance comparisons use the separately linked three-round benchmark.

![Redacted output from the clean A100 validation](validation-a100.png)

### Repeat the direct checks

Start a fresh replica with the arguments in the deployment guide. Set `BACKEND_URL` to its loopback origin and `ROWS` to `0,1` for the cold and warm requests. Restart the replica on the same port and repeat with `ROWS=1`. The expected hit counts are 0, 7,936 and 0. The instance ID changes across the restart. For the four-replica run, send only row 0 to each fresh backend as its direct warmup. Then send row 1 through the gateway as the probe.

```bash
export BACKEND_URL=http://127.0.0.1:15101 ROWS=0,1
python - <<'PY'
import json, os
from pathlib import Path
import httpx

state = Path(os.environ["STATE"])
rows = [json.loads(line) for line in (state / "inputs/workload_diagnostic.jsonl").read_text().splitlines()]
authorization = {"Authorization": "Bearer " + os.environ["INFINILM_REPLICA_KEY"]}
with httpx.Client(base_url=os.environ["BACKEND_URL"], trust_env=False, timeout=300) as client:
    for index in map(int, os.environ["ROWS"].split(",")):
        row = rows[index]
        body = dict(row["body"], model=Path(os.environ["MODEL_DIR"]).name, stream=False, return_token_ids=True)
        contract = client.post("/internal/bounded-hash/contract", headers=authorization,
                               json={"request": body, "prefix_tokens": 7936}).raise_for_status().json()
        headers = {**authorization, "X-InfiniLM-Backend-Instance": contract["backend_instance_id"],
                   "X-InfiniLM-Token-Digest": contract["token_digest"], "X-InfiniLM-Prefix-Tokens": "7936"}
        reply = client.post("/v1/chat/completions", headers=headers, json=body).raise_for_status().json()
        assert reply["prompt_token_ids"] == row["input_ids"] and len(reply["prompt_token_ids"]) == 8192
        assert len(reply["generated_token_ids"]) == 32 and reply["choices"][0]["finish_reason"] == "length"
        print(contract["backend_instance_id"], reply["usage"]["prompt_tokens_details"]["cached_tokens"])
PY
```

### Repeat the gateway checks

Start four replicas using the [deployment guide](README.md) and warm each with diagnostic row 0 as described above. Use a fresh pool for each policy and the same independently calibrated cost file. Set `EXPECTED_CONTRACTS=4` for V3 or `EXPECTED_CONTRACTS=1` for RR. Set `GATEWAY_URL` to the loopback origin and keep the guide's `STATE` and `MODEL_DIR` exports. This exercise uses the two manifests generated by the guide.

```bash
export GATEWAY_URL=http://127.0.0.1:15100
export EXPECTED_CONTRACTS=4
python - <<'PY'
import asyncio, json, os
from pathlib import Path
import httpx

def manifest(name):
    path = Path(os.environ["STATE"]) / "inputs" / name
    return [json.loads(line) for line in path.read_text().splitlines()]

async def run():
    limit = asyncio.Semaphore(16)
    async with httpx.AsyncClient(base_url=os.environ["GATEWAY_URL"],
                                 trust_env=False, timeout=400) as client:
        async def send(row):
            async with limit:
                body = dict(row["body"], model=Path(os.environ["MODEL_DIR"]).name,
                            stream=False, return_token_ids=True)
                data = (await client.post("/v1/chat/completions", json=body)).raise_for_status().json()
                assert data["prompt_token_ids"] == row["input_ids"]
                assert len(data["generated_token_ids"]) == 32
                assert data["choices"][0]["finish_reason"] == "length"
                assert data["x_admission"]["contract_rpc_count"] == int(os.environ["EXPECTED_CONTRACTS"])

        async def released():
            health = (await client.get("/health")).raise_for_status().json()
            assert health["healthy"] == [True] * 4
            assert health["router"]["active"] == health["router"]["kv_reserved_tokens"] == [0] * 4
            return health

        await send(manifest("workload_diagnostic.jsonl")[1])
        assert max((await released())["peak_reserved_tokens"]) == 8448
        rows = manifest("workload.jsonl")
        for group in (rows[:64], rows[64:96]):
            await asyncio.gather(*(send(row) for row in group))
        health = await released()
        assert max(health["peak_inflight"]) <= 3
        assert max(health["peak_reserved_tokens"]) <= 25344
        print("Verified 97 requests and released all four replicas.")

asyncio.run(run())
PY
```

For the ordinary service check, start the native server without the routing flags, with the guide's TP2 geometry, `--enable-mixed-batching --chunked-prefill-size 2048`, then run `NO_PROXY=127.0.0.1,localhost python scripts/test_perf.py --api-url "127.0.0.1:${PORT}/v1" --model "$(basename "$MODEL_DIR")"`. The stock client needs the `openai` Python package. The single-request entry was `python examples/test_infer.py --device nvidia --model "$MODEL_DIR" --dtype bfloat16 --tp 2 --enable-paged-attn --attn flash-attn --num-blocks 128 --block-size 256 --batch-size 1 --prompt Hello --max-new-tokens 4` on two visible GPUs.
