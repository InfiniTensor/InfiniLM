import json, os, time, random, hashlib, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
MODEL_PATH, SERVED, NAME = os.environ['PERF_MODEL_PATH'], os.environ['SERVED'], os.environ['NAME']
OUTDIR = Path(os.environ['LOGDIR']); BASE = os.environ['BW_API']
CASES = [(16,128),(4,1024),(4,4096),(16,1024),(16,4096)]
def inputs(b, n):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.environ['PERF_TOKENIZER'])
    rng = random.Random(18351 + b + n)
    words = 'apple garden peach train valley morning river house paper music bread chair winter spring green window town market tree cloud idea work study phone air lake travel night book road coffee food sun moon bird boat star ocean light'.split()
    rows = []
    for i in range(b):
        ids = tok.encode(' '.join(rng.choices(words, k=n+16)), add_special_tokens=False).ids[:n]
        assert len(ids) == n; rows.append(ids)
    return rows
def post(ids, max_tokens):
    body = {'model': SERVED, 'prompt': list(ids), 'max_tokens': max_tokens, 'temperature': 0, 'ignore_eos': True}
    req = urllib.request.Request(BASE + '/completions', data=json.dumps(body).encode('utf-8'), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=7200) as r: return json.loads(r.read().decode('utf-8'))
def run_case(rows, n, check=True):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(rows)) as ex:
        outs = [f.result() for f in [ex.submit(post, r, n) for r in rows]]
    dt = time.perf_counter() - t0
    if check:
        for i, o in enumerate(outs):
            assert o['choices'][0]['finish_reason'] == 'length', (i, o['choices'][0])
            assert o['usage']['completion_tokens'] == n and o['usage']['prompt_tokens'] == len(rows[i]), (i, o['usage'])
    return dt, outs
def measure(b, n, tag):
    rows = inputs(b, n); sha = hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    wdt, _ = run_case(rows, 16, check=False)
    dt, outs = run_case(rows, n)
    tps = b * n / dt
    rec = dict(model=NAME, b=b, n=n, tag=tag, input_sha256=sha, warmup_s=round(wdt, 2), e2e_s=round(dt, 3), tps=round(tps, 2),
               itl_ms=round(1000 * dt / n, 1), per_req_tok_s=round(tps / b, 2))
    print('MEASURE', json.dumps(rec), flush=True)
    (OUTDIR / f'svc-{tag}-{b}x{n}.json').write_text(json.dumps(dict(b=b, n=n, seconds=dt, tps=tps, sha=sha, outs=[o['choices'][0] for o in outs])))
    return rec
print('BENCH_START', time.strftime('%H:%M:%S'), flush=True)
for wb, wn in [(16, 32), (4, 64), (16, 128)]:          # global warmup: exercise each batch path once (one-off kernel JIT)
    t0 = time.perf_counter(); run_case(inputs(wb, wn), 32, check=False); print('GLOBAL_WARMUP', f'{wb}x{wn}', f'{time.perf_counter()-t0:.1f}s', flush=True)
results = [measure(b, n, 'main') for b, n in CASES]
retest = measure(16, 128, 'retest')
out = dict(model=NAME, served=SERVED, ready_s=int((OUTDIR / 'ready_seconds').read_text().strip()) if (OUTDIR / 'ready_seconds').exists() else None,
           started=time.strftime('%Y-%m-%d %H:%M:%S'), cases=results, retest=retest)
(OUTDIR / 'perf5_results.json').write_text(json.dumps(out, indent=2))
print('\n| case | e2e (s) | throughput (tok/s) | avg ITL (ms) | per-req (tok/s) |'); print('|---|---:|---:|---:|---:|')
for r in results: print(f"| {r['b']}x{r['n']} | {r['e2e_s']:.2f} | {r['tps']:.2f} | {r['itl_ms']:.1f} | {r['per_req_tok_s']:.2f} |")
print(f"| 16x128 (retest) | {retest['e2e_s']:.2f} | {retest['tps']:.2f} | {retest['itl_ms']:.1f} | {retest['per_req_tok_s']:.2f} |")
for i in range(int(os.environ.get("BW_SHORT_REPEATS", "0"))):
    measure(16, 128, f"repeat{i:02}")
print('BENCH_DONE', time.strftime('%H:%M:%S'), flush=True)
