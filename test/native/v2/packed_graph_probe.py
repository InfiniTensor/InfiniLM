"""Check packed prefill at the native replay boundary, independent of admission timing."""

import argparse
import json
from pathlib import Path

import _packed_graph_probe as probe
import numpy as np
import torch
from safetensors import safe_open


def pack(rows):
    # (logical request seed, past length, query length, physical page IDs)
    past = np.array([r[1] for r in rows], np.int32)
    q = np.array([r[2] for r in rows], np.int32)
    lengths = past + q

    def cu(x):
        return np.r_[np.int32(0), np.cumsum(x, dtype=np.int32)]

    width = max((int(n) + 255) // 256 for n in lengths)
    table = np.full((len(rows), width), -1, np.int32)
    ids, positions, slots = [], [], []
    for i, (seed, start, n, pages) in enumerate(rows):
        table[i, : len(pages)] = pages
        for p in range(start, start + n):
            ids.append(1 + (seed * 43 + p * 19) % 4000)
            positions.append(p)
            slots.append(256 * pages[p // 256] + p % 256)
    assert len(slots) == len(set(slots))
    return [
        np.array(ids, np.int64)[None],
        np.array(positions, np.int64),
        past,
        lengths,
        cu(q),
        cu(lengths),
        table,
        np.array(slots, np.int64),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    cfg = json.loads((args.model / "config.json").read_text())
    cfg.update(num_hidden_layers=2, vocab_size=4096)
    cases = [
        [(2, 0, 256, [6])],
        [(8, 0, 128, [4]), (3, 0, 128, [1])],
        [(3, 128, 17, [1]), (8, 128, 239, [4, 9])],
        [
            (8, 367, 1, [4, 9]),
            (2, 256, 1, [6, 3]),
            (3, 145, 127, [1, 8]),
            (7, 0, 127, [5]),
        ],
        [
            (7, 127, 127, [5]),
            (3, 272, 1, [1, 8]),
            (8, 368, 1, [4, 9]),
            (2, 257, 127, [6, 3]),
        ],
        [(19, 0, 239, [6]), (23, 0, 17, [1])],
    ]
    if args.full:
        cases.extend(
            [
                [(23, 17, 5, [1]), (19, 239, 1, [6])],
                [(2, 0, 1, [0]), (3, 0, 17, [2]), (4, 0, 211, [7]), (5, 0, 1, [10])],
            ]
        )
    batches = [pack(r) for r in cases]
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as f:

        def weight(name):
            if name == "lm_head.weight" and name not in f.keys():
                name = "model.embed_tokens.weight"
            t = f.get_tensor(name)
            if name in ("model.embed_tokens.weight", "lm_head.weight"):
                t = t[:4096]
            return t.contiguous().view(torch.uint16).numpy()

        def run(graph, padded_eager=False):
            return probe.run(
                json.dumps(cfg), weight, batches, graph, args.full, padded_eager
            )

        eager, graph = run(False), run(True)
        physical = run(False, True) if args.full else eager
    for i, (rows, (ref, pools, _), (got, actual, segments)) in enumerate(
        zip(cases, eager, graph)
    ):
        assert (
            segments == (1 if args.full else 3)
            and len(ref) == len(got) == len(rows) * 4096 * 2
        )
        expected_logits, expected_pools, _ = physical[i]
        assert got == expected_logits and actual == expected_pools, (
            f"padded eager mismatch in batch {i}"
        )
        max_logit_error = 0.0
        if i < 6:
            assert ref == got and pools == actual
        else:

            def logits_fp32(blob):
                return (
                    torch.from_numpy(np.frombuffer(blob, np.uint16).copy())
                    .view(torch.bfloat16)
                    .float()
                    .reshape(-1, 4096)
                )

            x, y = logits_fp32(ref), logits_fp32(got)
            max_logit_error = float((x - y).abs().max())
            torch.testing.assert_close(x, y, atol=0.125, rtol=0.01)
            assert torch.equal(x.argmax(-1), y.argmax(-1))
        assert len(pools) == len(actual) == 2
        for j, b in enumerate(actual):
            before = (
                np.frombuffer(graph[i - 1][1][j], np.uint16) if i else np.uint16(0x3C80)
            )
            changed = (
                (np.frombuffer(b, np.uint16) != before)
                .reshape(2, 12 * 256, -1)
                .any(axis=(0, 2))
            )
            np.testing.assert_array_equal(
                np.flatnonzero(changed), np.sort(batches[i][7])
            )
        print(
            f"batch {i}: q={[r[2] for r in rows]}, segments={segments}, physical_exact=True, "
            f"unpadded_exact={ref == got and pools == actual}, max_logit_error={max_logit_error:.6g}"
        )


if __name__ == "__main__":
    main()
