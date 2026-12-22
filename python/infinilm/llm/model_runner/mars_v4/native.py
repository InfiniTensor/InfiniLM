"""Offline checkpoint preparation and scheduling for the C++ InferEngine."""

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from _infinilm import DistConfig, InferEngine, _core

from infinilm._core.tensor import from_torch

from . import weights

logger = logging.getLogger(__name__)


class NativeRunner:
    def __init__(self, root, mtp):
        config = weights.validate(root)
        if mtp and (
            config.get("dspark_target_layer_ids") != [40, 41, 42]
            or config.get("dspark_markov_rank") != 256
            or not 0 < mtp < config.get("dspark_block_size", 0)
        ):
            raise ValueError("Incompatible DSpark draft configuration")
        config["dspark_steps"] = self.mtp = mtp
        self.graph_shapes = set()
        self.hf_config = config
        self.model_type = config["model_type"]
        self.eos_token_id = config.get("eos_token_id", 1)
        packed = config["expert_dtype"] == "int4"

        self.engine = InferEngine(
            json.dumps(config), DistConfig(8), _core.Device.Type.MARS
        )

        @torch.inference_mode()
        def load(rank):
            torch.cuda.set_device(rank)
            result = {}

            def add(prefix, group):
                for key, value in group.items():
                    parts = (
                        enumerate(value) if isinstance(value, tuple) else [("", value)]
                    )
                    for j, tensor in parts:
                        result[f"{prefix}{key}{j}"] = from_torch(
                            tensor.contiguous(), device="mars"
                        )._underlying

            add("", weights.globals_for_model(root, rank))
            for draft, count in ((False, 43), (True, 3 if mtp else 0)):
                for i in range(count):
                    add(
                        f"{'d' if draft else 'l'}{i}/",
                        weights.layer(root, i, rank, draft=draft, packed=packed),
                    )
                    if rank == 0 and i % 10 == 0:
                        print(f"Loaded layer {i} draft={draft}", flush=True)
            torch.cuda.empty_cache()
            return result

        with ThreadPoolExecutor(8) as pool:
            self.shards = list(pool.map(load, range(8)))

    def forward(self, scheduled, graph):
        requests = scheduled.scheduled_requests
        prompts, keep = [], []
        if scheduled.is_prefill:
            prompts = [r.prompt_token_ids for r in requests]
            self.slots = [id(r) for r in requests]
            self.limit = max(r.get_max_tokens() for r in requests)
            self.compact = len(prompts[0]) + self.limit <= 2048
            self.streaming = any((r.request_data or {}).get("stream") for r in requests)
            self.previous, self.stable = [], 0
            self.proposed = self.accepted = 0
            logger.debug(
                "DSpark prefill batch=%d length=%d graph=%s mtp=%d",
                len(prompts),
                len(prompts[0]),
                graph,
                self.mtp,
            )
        elif self.mtp:
            active = {id(r) for r in requests}
            live = [i for i, key in enumerate(self.slots) if key in active]
            self.stable = self.stable + 1 if live == self.previous else 1
            self.previous = live
            left = max(
                r.get_max_tokens() - r.get_num_generated_tokens() for r in requests
            )
            reuse = (len(live), self.compact) in self.graph_shapes
            if (
                len(live) < len(self.slots)
                and (
                    len(live) == 1
                    or (
                        len(live) <= len(self.slots) // 4
                        and self.stable >= (3 if reuse else 8)
                    )
                )
                and left > (24 if reuse else 256)
            ):
                keep = live
                self.slots = [self.slots[i] for i in keep]

        request = InferEngine.Input()
        request.set_dspark(
            prompts, self.limit, graph, self.shards, keep, self.streaming
        )
        if scheduled.is_prefill:
            self.wall = time.perf_counter()
            self.device_wait = 0.0
        begin = time.perf_counter()
        result = self.engine.forward(request)
        self.device_wait += time.perf_counter() - begin
        self.shards = []
        if graph and not scheduled.is_prefill:
            self.graph_shapes.add((len(self.slots), self.compact))
        rows = dict(zip(self.slots, result.dspark_rows, strict=True))
        outputs = []
        for r in requests:
            row = rows[id(r)]
            left = r.get_max_tokens() - r.get_num_generated_tokens()
            if self.mtp:
                count = row[0]
                if not 1 <= count <= min(self.mtp + 1, len(row) - 1):
                    raise RuntimeError("invalid DSpark verification result")
                if not scheduled.is_prefill:
                    self.proposed += self.mtp
                    self.accepted += count - 1
                row = row[1 : count + 1]
            outputs.append(row[:left])
        if all(
            r.get_num_generated_tokens() + len(out) == r.get_max_tokens()
            for r, out in zip(requests, outputs)
        ):
            logger.debug(
                "DSpark wall=%f forward=%f",
                time.perf_counter() - self.wall,
                self.device_wait,
            )
            if self.mtp:
                logger.debug(
                    "DSpark verified draft matches=%d proposed=%d",
                    self.accepted,
                    self.proposed,
                )
        return outputs
