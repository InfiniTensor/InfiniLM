import os
import sys
import time

import soundfile as sf
from native import Speech

audio, _ = sf.read("meeting.wav", frames=192000, dtype="float32")
batch = [audio * (1 - i / 1000) for i in range(8)]
model = Speech(sys.argv[1], cap=8)
for n in (1024, 4096):
    for i in range(4):
        t = time.perf_counter()
        out = model.generate(batch, n, 32)
        print(
            "SWEEP",
            os.getenv("ASR_TEST_SPLITS"),
            n,
            i,
            time.perf_counter() - t,
            out[0][:5],
        )
