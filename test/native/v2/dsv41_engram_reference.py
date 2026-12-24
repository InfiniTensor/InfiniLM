"""TP2 checkpoint Engram tests. Use the decoder test commands, substituting
this script for dsv41_decoder_reference.py. Run layers 0-4 and 14 separately:
~47 GiB/rank/table plus weight and decoder workspace. Trusted inputs only.
"""

import os

import dsv41_decoder_reference as decoder
import numpy as np
import torch
import torch.distributed as dist
from dsv41_decoder_reference import c, ref
from safetensors import safe_open
from tokenizers import Tokenizer


class TokenizerView:
    def __init__(self):
        self.backend_tokenizer = Tokenizer.from_file(str(ref.root / "tokenizer.json"))

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size()


class EngramProbe:
    def __init__(self, layer, tokens=None):
        self.layer = layer
        self.key = f"layers.{layer}.engram."
        self.sg = ref.read_functions(
            ref.sg / "layers/engram.py",
            [
                "build_compressed_token_map",
                "compute_hash_multipliers",
                "compute_engram_hash_ids",
                "_is_prime",
                "_find_next_prime",
                "engram_gate",
            ],
            {
                "np": np,
                "_cuda_kernels": lambda _: False,
                "_MILLER_RABIN_WITNESSES": (2, 3, 5, 7, 11, 13, 17),
            },
        )
        layers, order, heads = (
            c["engram_layer_ids"],
            c["engram_max_ngram_size"],
            c["engram_n_heads"],
        )
        vocab, size = self.sg["build_compressed_token_map"](TokenizerView())
        assert size == c["engram_compressed_vocab_size"]
        self.vocab = torch.tensor(vocab)
        mult = self.sg["compute_hash_multipliers"](layers, order, size)
        seen = set()
        primes = []
        for _ in range(len(layers) * (order - 1) * heads):
            p = self.sg["_find_next_prime"](c["engram_vocab_size"] - 1, seen)
            seen.add(p)
            primes.append(p)
        primes = torch.tensor(primes).view(len(layers), order - 1, heads)
        offsets = primes.flatten(1).cumsum(1) - primes.flatten(1)
        self.tokens = (
            tokens
            if tokens is not None
            else torch.tensor(
                [0, 5, 403, 881, 1918, 220, 18, 1309, 81, 120001, 5, 220, 10001]
            )
        )
        pos = torch.arange(self.tokens.numel())[:, None] - torch.arange(order)
        self.ids = (
            self.sg["compute_engram_hash_ids"](
                self.tokens[pos.clamp_min(0)],
                pos < 0,
                vocab[c["engram_pad_token_id"]],
                self.vocab,
                mult,
                primes,
                offsets,
            )
            .transpose(0, 1)
            .contiguous()
        )
        self.rows = self.ids[layers.index(layer)].flatten()

    def inputs(self, loader, outputs):
        state = loader.engram_state(1)
        assert torch.equal(state["vocab"].cpu().long(), self.vocab)
        outputs["hashes"] = torch.empty_like(self.ids, device="cuda")
        outputs["history"] = state["history"]
        return dict(tokens=self.tokens.cuda(), hashes=outputs["hashes"], **state)

    def fixture(self, checkpoint):
        rows = self.rows.unique()

        class SparseRead(checkpoint):
            # Allocate the real local shard but touch only reference rows. No
            # ID remapping: 64-bit addressing and TP ownership are exercised.
            def _engram_shard(self, key, first, end, shape):
                select = rows[(rows >= first) & (rows < end)]
                assert select.numel()
                dst = torch.empty(
                    (end - first, shape[1]), dtype=torch.uint8, device=self.device
                )
                with safe_open(
                    self.root / self.index[key], framework="pt", device="cpu"
                ) as f:
                    t = f.get_slice(key)
                    assert tuple(t.get_shape()) == shape
                    for i in select.tolist():
                        dst[i - first].copy_(t[i : i + 1].view(torch.uint8)[0])
                return dst

        return SparseRead

    def projection(self):
        def read(suffix):
            key = self.key + "embed." + suffix
            with safe_open(ref.root / ref.idx[key], framework="pt", device="cpu") as f:
                t = f.get_slice(key)
                return torch.cat(
                    [t[i : i + 1].view(torch.uint8) for i in self.rows.tolist()]
                )

        vals = read("weight").view(torch.float8_e4m3fn).float()
        scales = torch.exp2(read("scale").float() - 127).repeat_interleave(32, dim=1)
        features = (vals * scales).reshape(self.tokens.numel(), -1).bfloat16().cuda()
        if ref.channel:
            kv = ref.channel_linear(features, self.key + "wkv")
        else:
            kv = (ref.qdq(features) @ ref.dense(self.key + "wkv").T).bfloat16()
        q, k = [ref.cpu(self.key + kind + "_weight").cuda() for kind in ("q", "k")]
        return kv, q, k

    def verify(self, native, streams, restart, record):
        assert torch.equal(native["hashes"].cpu(), self.ids)
        history = self.vocab[self.tokens.flip(0)[: c["engram_max_ngram_size"] - 1]]
        assert torch.equal(native["history"].cpu().flatten(), history)
        kv, q, k = self.projection()
        injected = self.sg["engram_gate"](streams, kv, q, k, c["rms_norm_eps"], 1e-6)
        isolated = self.sg["engram_gate"](restart, kv, q, k, c["rms_norm_eps"], 1e-6)
        got = native[f"{self.layer}.injected"]
        record["engram"] = ref.rel(got, injected)
        record["engram_delta"] = ref.rel(
            got.float() - restart.float(), isolated.float() - restart.float()
        )
        print("hashes/history exact", self.layer, record, flush=True)
        assert record["engram_delta"] < 0.005
        return injected


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    if ref.args.action == "emit":
        import decoder_test

        dist.init_process_group("gloo")
        runner = decoder_test.Rank(dist.get_rank())
    for layer in c["engram_layer_ids"]:
        probe = EngramProbe(layer)
        if layer == 1:
            # Release the table before the compressed blocks. The two
            # passes use different RoPE tables, but the same native state.
            if ref.args.action == "emit":
                decoder.native(range(2), "prefix", probe, runner)
                torch.cuda.empty_cache()
                decoder.native(range(2, 5), "chain", runner=runner, resume="prefix")
            else:
                decoder.check(range(5), "chain", probe)
        elif ref.args.action == "emit":
            decoder.native(range(layer, layer + 1), f"engram-{layer}", probe, runner)
        else:
            decoder.check(range(layer, layer + 1), f"engram-{layer}", probe)
        torch.cuda.empty_cache()
    if ref.args.action == "emit":
        dist.destroy_process_group()
