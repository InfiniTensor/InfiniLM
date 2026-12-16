"""Check all rows, mixing two different languages with equal padded length."""

import os
import sys

import numpy as np
import soundfile as sf
from native import Speech

m = Speech(sys.argv[1], cap=8)
audio = [
    sf.read("FireRedASR2S-main/assets/hello_" + lang + ".wav", dtype="float32")[0]
    for lang in ("zh", "en")
]
width = max(map(len, audio))
wavs = [
    np.pad(audio[i % 2], (0, width - len(audio[i % 2]))) * (1 - i / 1000)
    for i in range(8)
]
for n in (None, 1024, 4096):
    outputs = []
    for mode in ["0"] if n is None else ["0", "1"]:
        os.environ["ASR_SHARE"] = mode
        rows = m.generate(wavs, n, 32)
        assert len(rows) == 8
        texts = [m.decode(row).lower() for row in rows]
        print(n, mode, texts, flush=True)
        outputs.append(texts)
        if n is None:
            assert all(
                ("你好" if i % 2 == 0 else "speech") in s for i, s in enumerate(texts)
            )
    print(
        "exact_text_agreement",
        n,
        sum(a == b for a, b in zip(outputs[0], outputs[-1])),
        flush=True,
    )
