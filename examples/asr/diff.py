import soundfile as sf
import torch
from qenc import QEncoder

with torch.inference_mode():
    m = QEncoder()
    for b in [1, 8]:
        a, s = sf.read("FireRedASR2S-main/assets/hello_zh.wav", dtype="float32")
        batch = [a * (1 - i / 1000) for i in range(b)]
        m.reference = True
        y = m(batch)
        m.reference = False
        z = m(batch)
        print(
            b,
            y.shape,
            torch.nn.functional.cosine_similarity(
                y.float().flatten(), z.float().flatten(), dim=0
            ),
            (y - z).abs().max(),
        )
