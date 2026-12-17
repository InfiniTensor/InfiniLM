"""Check append vs fresh prefill with real TP8 rank-zero shards on one BI-V150."""

import argparse

import torch
from iluvatar_v4 import ops
from iluvatar_v4.model import Runner


def parity(r, length, b=2):
    width = 1 + r.mtp
    for idx in (0, 2, 3):
        w, c = r.layers[idx]
        c.short = length + width <= 2048
        x = torch.randn((b, length + width, 4096), device="cuda", dtype=torch.bfloat16)
        table = r.tables[int(idx >= 2)]

        def prefill(n):
            inp = x[:, :n].reshape(-1, 4096)
            return c.forward(inp, w, table, r.positions[:n], True, 0, b, n).view(
                b, n, -1
            )

        ref = prefill(length + width)[:, -width:]
        prefill(length)
        c.deferred = not r.mtp
        c.closing = c.r > 0 and (length + width) % c.r == 0
        pos = r.positions[length : length + width]
        if r.mtp:
            pos = pos.repeat(b)
        step = c.forward(
            x[:, length:].reshape(-1, 4096), w, table, pos, False, 0, b, width
        )
        sim = torch.nn.functional.cosine_similarity(
            ref.float(), step.view_as(ref).float(), dim=-1
        )
        print(length, idx, "min attention cosine", sim.min().item())
        assert sim.min() > 0.998


def verify_route(r, b):
    w, _ = r.layers[3]
    x = torch.randn((b, 4096), device="cuda", dtype=torch.bfloat16)
    ids, p = ops.route(x, w["gate"], w["route"], None, False)
    ref = ops.experts(
        x.repeat(32, 1), ids.repeat(32, 1), p.repeat(32, 1), w["up"], w["down"]
    )[:b]
    step = ops.experts(x, ids, p, w["up"], w["down"])
    sim = torch.nn.functional.cosine_similarity(ref.float(), step.float())
    print(b, "min expert cosine", sim.min().item())
    assert sim.min() > 0.999


def verify_index_graph(r, b):
    """Compare graph replay with eager C4 attention on identical ring state."""
    w, c = r.layers[2]
    c.deferred = True
    c.short = False
    c.kv.normal_()
    c.keys.normal_()
    c.staged.normal_()
    for state in c.state.values():
        state.normal_()
    x = c.kv.new_empty((b, 4096)).normal_()
    pos = r.positions[4096:4097].clone()

    def run():
        return c.forward(x, w, r.tables[1], pos, False, 0, b, 1)

    for closing in (False, True):
        c.closing = closing
        pos.fill_(4099 if closing else 4096)
        run()
        cap = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cap, stream=torch.cuda.current_stream()):
            actual = run()
        for start in (4096, 6272, 8188):
            x.normal_()
            pos.fill_(start + (3 if closing else 0))
            expected = run()
            # Both calls write the same slot with the same input. The
            # preceding group and the rest of the window remain intact.
            cap.replay()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            print("C4 graph matches eager", b, pos.item())


def check_selection():
    # Include ties and rows with partially active groups.
    pos = torch.tensor([2047, 4095, 6750, 8191], device="cuda")
    for values in (
        torch.randn(4, 2048, device="cuda"),
        torch.randint(-4, 5, (4, 2048), device="cuda").float(),
    ):
        indices = ops.select_keys(values, pos)
        if indices is None:
            print("Native selector not loaded")
            return
        assert all(len(set(row)) == 512 for row in indices.tolist())
        valid = torch.arange(2048, device="cuda") < (pos[:, None] + 1) // 4
        expected = values.masked_fill(~valid, -torch.inf).topk(512).values
        actual = values.gather(1, indices.long()).sort(descending=True).values
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--mtp", type=int, choices=[0, 1], default=0)
    args = ap.parse_args()
    torch.manual_seed(1)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        check_selection()
        runner = Runner(args.model, 0, batch=16, layers=4, mtp=args.mtp)
        for length in (127, 128, 2047, 2095, 2096):
            parity(runner, length - args.mtp)
        for batch in (4, 16):
            verify_route(runner, batch)
            if not args.mtp:
                verify_index_graph(runner, batch)
