import os
import sys
import time

import soundfile as sf
from native import Speech

m = Speech(sys.argv[1], cap=8)
a, _ = sf.read("meeting.wav", frames=192000, dtype="float32")
for b, n in [(1, 4096), (8, 1024), (8, 4096)]:
    for chunk in [4096, 8192, 16384, 32768] if b * n > 8192 else [8192]:
        os.environ["ASR_CHUNK"] = str(chunk)
        for j in range(2):
            t = time.perf_counter()
            out = m.generate([a] * b, n, 32)
            print("TUNE", b, n, chunk, j, round(time.perf_counter() - t, 4), out[0][:4])
