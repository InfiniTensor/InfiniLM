"""Offline checkpoint preparation and scheduling for the C++ InferEngine."""
import json
from concurrent.futures import ThreadPoolExecutor

import torch
from infinilm._core.tensor import from_torch
from _infinilm import InferEngine, DistConfig, _core
from . import weights


class NativeRunner:
    def __init__(self, root, mtp):
        import hcoplib._C
        import hcoplib._moe_C
        import hcoplib.op
        from hctlassEx.hctlassExIn import hctlassExInternalHandleWrapper
        from _infiniops_dspark import Registration

        config = weights.validate(root)
        if mtp and (
            config.get("dspark_target_layer_ids") != [40, 41, 42]
            or config.get("dspark_markov_rank") != 256
            or not 0 < mtp < config.get("dspark_block_size", 0)
        ):
            raise ValueError("Incompatible DSpark draft configuration")
        config["dspark_steps"] = self.mtp = mtp
        packed = config["expert_dtype"] == "int4"
        self.registrations = []
        for rank in range(8):
            with torch.cuda.device(rank):
                self.registrations.append(Registration(hctlassExInternalHandleWrapper()))
        self.engine = InferEngine(json.dumps(config), DistConfig(8), _core.Device.Type.MARS)

        @torch.inference_mode()
        def load(rank):
            torch.cuda.set_device(rank)
            result = {}

            def add(prefix, group):
                for key, value in group.items():
                    parts = enumerate(value) if isinstance(value, tuple) else [("", value)]
                    for j, tensor in parts:
                        result[f"{prefix}{key}{j}"] = from_torch(
                            tensor.contiguous(), device="mars"
                        )._underlying

            add("", weights.globals_for_model(root, rank))
            for draft, count in ((False, 43), (True, 3 if mtp else 0)):
                for i in range(count):
                    add(f"{'d' if draft else 'l'}{i}/", weights.layer(
                        root, i, rank, draft=draft, packed=packed
                    ))
                    if rank == 0 and i % 10 == 0:
                        print(f"Loaded layer {i} draft={draft}", flush=True)
            torch.cuda.empty_cache()
            return result

        with ThreadPoolExecutor(8) as pool:
            self.shards = list(pool.map(load, range(8)))

    def steps(self, ids, limit, graph):
        while True:
            request = InferEngine.Input()
            request.set_dspark(ids, limit, graph, self.shards)
            result = self.engine.forward(request)
            self.shards = []
            ids = []
            yield result.dspark_rows
