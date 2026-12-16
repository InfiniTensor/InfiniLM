import time

import soundfile as sf
import torch
from native import Speech

m = Speech("f", cap=8)
a, _ = sf.read("meeting.wav", frames=192000, dtype="float32")
w = [a * (1 - i / 1000) for i in range(8)]
for j in range(3):
    for limit in (1, 32):
        t = time.perf_counter()
        row = m.generate(w, 4096, limit)
        print("phase", j, limit, time.perf_counter() - t, row[0][:4])
with torch.profiler.profile() as p:
    m.generate(w, 4096, 32)
print(
    p.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=24, max_name_column_width=82
    )
)
p.export_chrome_trace("/tmp/asrphase.json")
