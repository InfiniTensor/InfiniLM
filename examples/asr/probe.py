import sys
import time

import soundfile as sf
import torch
from native import Speech

m = Speech(sys.argv[1], cap=8)
a, s = sf.read("FireRedASR2S-main/assets/hello_zh.wav", dtype="float32")
print(m.transcribe(a))
print([(v.shape, v.strides, v.device) for v in m.engine.get_kv_cache()[0][:2]])
for b, n in [(1, 256), (4, 4096)]:
    for limit in [1, 32]:
        for j in range(2):
            t = time.perf_counter()
            out = m.generate([a] * b, n, limit)
            print(b, n, limit, time.perf_counter() - t, out[0][:10])
with torch.profiler.profile() as p:
    m.generate([a] * 4, 4096, 1)
print(
    p.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=24, max_name_column_width=82
    )
)
