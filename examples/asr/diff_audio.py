import soundfile as sf
import torch
from fenc import FEncoder
from qenc import QEncoder

with torch.inference_mode():
    for m in (FEncoder(), QEncoder()):
        for path in ["FireRedASR2S-main/assets/hello_zh.wav", "meeting.wav"]:
            a, s = sf.read(path, dtype="float32")
            for b in [1, 4]:
                batch = [a * (1 - i / 1000) for i in range(b)]
                m.reference = True
                y = m(batch)
                m.reference = False
                z = m(batch)
                print(
                    type(m).__name__,
                    path,
                    b,
                    y.shape,
                    torch.nn.functional.cosine_similarity(
                        y.float().flatten(), z.float().flatten(), dim=0
                    ).item(),
                    (y - z).abs().max().item(),
                )
