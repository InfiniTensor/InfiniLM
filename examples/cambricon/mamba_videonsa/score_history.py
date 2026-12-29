"""Check next-token agreement at matched prefixes. Never use this for timing."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.image:
        from cambricon.videonsa import VideoGraph
        from PIL import Image

        model = VideoGraph(args.model, prompt_lookup=False)
        image = Image.open(args.image).convert("RGB")
        digest = hashlib.sha256(args.image.read_bytes()).hexdigest()
    else:
        from cambricon.mamba import MambaGraph

        model = MambaGraph(args.model)
    args.out.mkdir(exist_ok=True, parents=True)
    for path in args.runs:
        run = json.loads(path.read_text())
        x, y = run["inputs"], run["outputs"]
        if args.image:
            if digest != run["image_sha256"]:
                raise ValueError("Image checksum mismatch")
            z = model.score_history(x, [image] * len(x), y)
        else:
            z = model.score_history(x, y)
        correct = [
            sum(a == b for a, b in zip(left, right, strict=True))
            for left, right in zip(y, z, strict=True)
        ]
        total = sum(map(len, y))
        print(path.name, sum(correct), total, sum(correct) / total, flush=True)
        with (args.out / path.name).open("x") as f:
            json.dump(dict(outputs=z, correct=correct, total=total), f)


if __name__ == "__main__":
    main()
