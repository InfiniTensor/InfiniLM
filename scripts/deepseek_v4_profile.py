"""Inspect a checkpoint without loading the native runtime."""

import argparse
import os
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from infinilm._checkpoint import detect as detect
from infinilm._checkpoint import identify

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--run", nargs=argparse.REMAINDER, metavar="COMMAND")
    args = parser.parse_args()
    try:
        profile = identify(args.checkpoint)
    except (OSError, KeyError, ValueError, struct.error) as error:
        parser.error(f"Cannot identify checkpoint {args.checkpoint}: {error}")
    if args.run is None:
        print(profile)
    elif not args.run:
        parser.error("--run requires a command")
    else:
        env = dict(os.environ, INFINILM_CHECKPOINT_PATH=str(args.checkpoint.resolve()))
        os.execvpe(args.run[0], args.run, env)
