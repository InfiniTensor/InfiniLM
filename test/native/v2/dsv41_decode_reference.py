"""TP4 differential: five-token prefill, eight single-token teacher-forced steps.

Use the same trusted sources as dsv41_decoder_reference.py. Run emit under
torchrun --standalone --nproc-per-node=4, then check on a single GPU. Each
eager/graph run also forks at lengths 5 and 8 and reuses the original slot.
The reference recomputes all causal prefixes without reading the native cache.
"""

import os

import dsv41_decoder_reference as decoder
import torch
import torch.distributed as dist
from dsv41_engram_reference import EngramProbe

if __name__ == "__main__":
    emitting = decoder.ref.args.action == "emit"
    if emitting:
        import decoder_test

        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        dist.init_process_group("gloo")
        if dist.get_world_size() != 4:
            raise ValueError("Expected TP4")
        runner = decoder_test.Rank(rank)
    for layers, engram in [(range(5), 1), (range(14, 16), 14), (range(20, 22), None)]:
        name = f"decode-{layers.start}"
        probe = EngramProbe(engram) if engram is not None else None
        if emitting:
            decoder.native(layers, name, probe, runner, connected=True)
        else:
            decoder.check(layers, name, probe, tp=4, prefill=5)
        torch.cuda.empty_cache()
    if emitting:
        dist.destroy_process_group()
