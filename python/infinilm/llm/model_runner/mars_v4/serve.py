"""Compatibility entry point. All requests use the standard InfiniLM server."""

import argparse
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--port", default="18223")
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--mtp", type=int, choices=range(5), default=0)
    args = parser.parse_args()
    os.environ["V4_MTP"] = str(args.mtp)
    entry = Path(__file__).resolve().parents[3] / "server/inference_server.py"
    os.execv(
        sys.executable,
        [
            sys.executable,
            str(entry),
            "--model",
            args.model,
            "--tp",
            "8",
            "--device",
            "mars",
            "--host",
            "127.0.0.1",
            "--port",
            args.port,
            "--temperature",
            "0",
            "--enable-paged-attn",
            "--disable-prefix-caching",
            "--max-batch-size",
            "16",
            "--block-size",
            "256",
            "--num-blocks",
            "512",
            "--max-cache-len",
            "8192",
            *([] if args.eager else ["--enable-graph"]),
        ],
    )
