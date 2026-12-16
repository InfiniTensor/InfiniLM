"""The same workload for offline vLLM and InfiniLM runs."""

import os


def grid():
    full = os.getenv("ASR_FULL_GRID") == "1"
    batches = [1, 2, 4, 8, 16, 32, 64] if full else [1, 8, 32, 64]
    lengths = [256, 512, 1024, 2048, 4096] if full else [256, 1024, 4096]
    return batches, lengths


def trials():
    repeats = int(os.getenv("ASR_REPEATS", "2"))
    if repeats < 2:
        raise ValueError("ASR_REPEATS must be >= 2")
    return range(1 + repeats)
