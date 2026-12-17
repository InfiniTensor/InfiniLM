"""Greedy decoding with per-request proposals and target verification."""

from itertools import accumulate

from infinilm import _core as core


class _History:
    """Remember one continuation per suffix of the accepted output."""

    def __init__(self):
        self.follow = {}
        self.start = 1

    def predict(self, seq):
        for i in range(self.start, len(seq)):
            for n in range(1, min(i, 5) + 1):
                self.follow[tuple(seq[i - n : i])] = seq[i]
        self.start = len(seq)
        for n in range(min(len(seq), 5), 0, -1):
            token = self.follow.get(tuple(seq[-n:]))
            if token is not None:
                return token
        return seq[-1]


class _Prompt:
    """Retrieve candidate spans with an optional repeated separator."""

    def __init__(self, prompt):
        self.prompt = prompt
        self.source = {tuple(prompt[j - 3 : j]): j for j in range(3, len(prompt))}

    def copy(self, seq, first):
        # A generated list can repeat a span with a separator between items.
        recent = seq[-7:] + [first]
        if len(recent) >= 6:
            for shift in (0, 1):
                tail = recent[: len(recent) - shift]
                if len(tail) < 6 or not tail[-1] == tail[-3] == tail[-5]:
                    continue
                j = self.source.get(tuple(tail[-6::2]))
                if j is None:
                    continue
                span = [v for t in self.prompt[j : j + 2] for v in (t, tail[-1])]
                if not shift or span[0] == first:
                    return span[shift : shift + 2]
        if len(recent) >= 3:
            j = self.source.get(tuple(recent[-3:]))
            if j is not None:
                return self.prompt[j : j + 2]
        return []


class _Continuation:
    def __init__(self):
        self.start = 1
        self.index = {}

    def extend(self, seq, first):
        # Index only accepted prefixes with two known following tokens.
        for i in range(self.start, len(seq) - 1):
            for n in range(2, min(i, 6) + 1):
                self.index[tuple(seq[i - n : i])] = i
        self.start = max(1, len(seq) - 1)
        suffix = seq[-5:] + [first]
        for n in range(len(suffix), 1, -1):
            j = self.index.get(tuple(suffix[-n:]))
            if j is not None:
                return seq[j : j + 2]
        return []


def generate(
    engine, prompts, count, page=256, capacity=544, graph_sizes=(), *, mode="mtp"
):
    """Run on a dedicated, idle paged engine with exclusive use of its cache."""
    if not prompts or count <= 0 or any(len(p) < 2 for p in prompts):
        raise ValueError(
            "Need a nonempty batch, prompts of length >=2 and a positive budget"
        )
    if mode not in ("mtp", "lookup", "target", "auto", "hybrid", "recurrent"):
        raise ValueError("Expected mtp, hybrid, recurrent, lookup, target or auto")
    # Verifying a second row costs more than a single target row. Use history
    # for long generations where repeated suffixes have time to accumulate.
    if mode == "auto":
        mode = "lookup" if count >= 2048 else "target"
    recurrent = mode == "recurrent"
    if recurrent and (len(prompts) > 16 or page < 2):
        raise ValueError(
            "Recurrent MTP needs up to 16 requests and pages of at least two tokens"
        )
    lookup = mode == "lookup"
    stride = (max(map(len, prompts)) + count + page - 1) // page
    if (stride + (2 if recurrent else 0)) * len(prompts) > capacity:
        raise ValueError("Requested batch exceeds KV capacity")

    def execute(rows):
        # Each row consists of a logical request ID, first position and input IDs.
        tokens = []
        positions = []
        tables = []
        slots = []
        past = []
        total = []
        offsets = [0]
        for i, pos, ids in rows:
            if i < len(prompts):
                base = i * stride
                end = pos + len(ids)
                table = list(
                    range(base, base + (end + page - 1 + int(recurrent)) // page)
                )
                slot = base * page + pos
            else:
                # Mixing single-token padding with long rows can change MLU
                # attention results. Share only complete, read-only pages of
                # the leading request. Each padding row writes a private page.
                anchor, past_pos, _ = rows[0]
                full = past_pos // page
                base = anchor * stride
                pos = full * page
                end = pos + 1
                private = len(prompts) * stride + i - len(prompts)
                table = list(range(base, base + full)) + [private]
                slot = private * page
            tokens.extend(ids)
            positions.extend(range(pos, end))
            slots.extend(range(slot, slot + len(ids)))
            past.append(pos)
            total.append(end)
            offsets.append(len(tokens))
            tables.append(table)
        width = max(map(len, tables))

        def tensor(values, dtype=core.int32):
            return core.from_list(values, dtype=dtype)

        result = engine.forward_raw(
            tensor([tokens], core.int64),
            position_ids=tensor(positions, core.int64),
            past_kv_lengths=tensor(past),
            total_kv_lengths=tensor(total),
            input_offsets=tensor(offsets),
            cu_seqlens=tensor([0, *accumulate(total)]),
            block_tables=tensor([t + [-1] * (width - len(t)) for t in tables]),
            slot_mapping=tensor(slots, core.int64),
            sample_all_positions=False,
            temperature=0.0,
            top_k=1,
            top_p=1.0,
        )
        target = result["output_ids"].to_numpy().reshape(-1).tolist()
        draft = (
            [None] * len(rows)
            if mode not in ("mtp", "hybrid", "recurrent")
            else result["hidden_states"].to_numpy().reshape(-1).tolist()
        )
        if recurrent:
            n = len(rows)
            if len(tokens) == n:
                if n % 3 or len(draft) != n + n // 3:
                    raise RuntimeError(
                        "Expected recurrent MTP graph with aligned triples"
                    )
                draft = [(draft[j], draft[n + j // 3]) for j in range(n)]
            else:
                draft = [(t, None) for t in draft]
        if len(target) != len(rows) or len(draft) != len(rows):
            raise RuntimeError("Invalid target/draft result shape")
        return target, draft, result["execution_report"]

    out = []
    proposals = []
    history = [_History() for _ in prompts] if lookup else None
    extended = [_Continuation() for _ in prompts] if mode == "hybrid" else None
    sources = [_Prompt(p) for p in prompts] if recurrent else None
    chunk = max(1, 8192 // max(map(len, prompts)))
    for start in range(0, len(prompts), chunk):
        ids, draft, _ = execute(
            [(i, 0, prompts[i]) for i in range(start, min(start + chunk, len(prompts)))]
        )
        out.extend([[t] for t in ids])
        proposals.extend(draft)
    accepted = attempts = steps = 0
    modes = {}
    report = None
    while True:
        rows = []
        active = []
        groups = []
        order = range(len(out))
        if extended:
            # Keep verification inside the single-row-per-core quantizer
            # and give trailing requests first choice of the extra rows.
            order = sorted(order, key=lambda i: len(out[i]))
            available = 48 - sum(min(2, count - len(seq)) for seq in out)
        for i in order:
            seq = out[i]
            remaining = count - len(seq)
            if remaining <= 0:
                continue
            pos = len(prompts[i]) + len(seq) - 1
            tokens = [seq[-1]]
            if mode != "target" and remaining > 1:
                first = history[i].predict(seq) if lookup else proposals[i]
                if recurrent:
                    first, second = first
                tokens.append(first)
                # The expanded C4 ring retains the previous group. C128
                # still needs the current group until its final row commits.
                if recurrent and remaining >= 3 and pos % 128 != 126:
                    span = sources[i].copy(seq, first)
                    if len(span) == 2:
                        tokens.append(span[0])
                    elif second is not None:
                        tokens.append(second)
                if (
                    extended
                    and available >= 2
                    and remaining >= 4
                    and pos % 128 not in (125, 126)
                ):
                    extra = extended[i].extend(seq, first)
                    available -= len(extra)
                    tokens.extend(extra)
            groups.append((i, pos, tokens))
        if extended:
            groups.sort(key=lambda group: group[0])
        # A recurrent request owns three rows, including any private padding.
        # Ordinary hybrid decode packs aligned quads, pairs and singletons.
        dummy = 0
        for i, pos, tokens in sorted(groups, key=lambda item: -len(item[2])):
            active.append((i, len(rows), len(tokens)))
            rows.extend((i, pos + k, [token]) for k, token in enumerate(tokens))
            if recurrent:
                while len(rows) % 3:
                    rows.append((len(prompts) + dummy, 0, [0]))
                    dummy += 1
        if not rows:
            break
        # Ragged tails otherwise fall back to eager execution. Give each
        # padding row an independent page outside the active cache range.
        size = min((n for n in graph_sizes if n >= len(rows)), default=len(rows))
        if recurrent and size != len(rows):
            raise ValueError("Capture each multiple of three for recurrent MTP")
        spare = len(prompts) * stride
        if spare + size - len(rows) <= capacity:
            rows.extend((len(prompts) + j, 0, [0]) for j in range(size - len(rows)))
        ids, draft, current = execute(rows)
        execution_mode = current["mode"] if current else "unknown"
        modes[execution_mode] = modes.get(execution_mode, 0) + 1
        if report is None:
            report = str(current)
        steps += 1
        for i, j, width in active:
            out[i].append(ids[j])
            for _ in range(width - 1):
                attempts += 1
                if ids[j] != rows[j + 1][2][0]:
                    break
                accepted += 1
                j += 1
                out[i].append(ids[j])
            proposals[i] = draft[j]
    return out, dict(
        accepted=accepted,
        attempts=attempts,
        steps=steps,
        report=report,
        modes=modes,
        proposal=mode,
    )
