"""Greedy, one-draft-token V4 MTP transaction logic for InfiniLM adapters.

The actual target/draft adapters must execute the original V4 weights and own
all cache snapshots. This module supplies host control logic only; it never
substitutes Eagle, generates synthetic logits, or advertises a model backend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, Sequence

# A position counter alone cannot roll back V4: the 128-entry sliding ring and
# compressor carry state have already been overwritten by speculative tokens.
REQUIRED_SNAPSHOT_COMPONENTS = frozenset(
    {
        "sliding_kv_ring",
        "compressed_kv",
        "compressor_kv_state",
        "compressor_score_state",
        "indexer_kv",
        "indexer_compressor_kv_state",
        "indexer_compressor_score_state",
        "valid_lengths",
    }
)


@dataclass(frozen=True)
class CacheSnapshot:
    position: int
    components: frozenset[str]
    owned_state: Any

    def validate(self, position: int) -> None:
        if self.position != position:
            raise ValueError(
                "cache snapshot position does not match the committed prefix"
            )
        missing = REQUIRED_SNAPSHOT_COMPONENTS - self.components
        if missing:
            raise ValueError(
                f"V4 rollback requires actual snapshots of {sorted(missing)}"
            )


@dataclass(frozen=True)
class TargetBlock:
    # Entry j is the target greedy prediction after consuming input token j.
    greedy_next_token_ids: tuple[int, ...]
    # Full four-stream [hc_mult, hidden_size] hidden state at each input token.
    hidden_states: tuple[Any, ...]

    def validate(self, consumed: int, vocab_size: int) -> None:
        if (
            len(self.greedy_next_token_ids) != consumed
            or len(self.hidden_states) != consumed
        ):
            raise ValueError(
                "target verification must preserve every token position and four-stream hidden state"
            )
        if any(
            type(token) is not int or not 0 <= token < vocab_size
            for token in self.greedy_next_token_ids
        ):
            raise ValueError("invalid target greedy token IDs")


class TargetAdapter(Protocol):
    def snapshot(self) -> CacheSnapshot:
        ...

    def restore(self, snapshot: CacheSnapshot) -> None:
        ...

    def forward_tokens(self, tokens: Sequence[int], start_position: int) -> TargetBlock:
        ...


class MTPAdapter(Protocol):
    def snapshot(self) -> CacheSnapshot:
        ...

    def restore(self, snapshot: CacheSnapshot) -> None:
        ...

    def advance(
        self, token: int, target_previous_hidden: Any, start_position: int
    ) -> int:
        """Run original MTP layer 43 using token embedding + preceding target HC state.

        This advances exactly one MTP cache position and returns a greedy draft
        ID through the original shared head. No Eagle hidden-state conversion.
        """
        ...


@dataclass(frozen=True)
class StepResult:
    emitted_token_ids: tuple[int, ...]
    # A target-generated next token, sampled but not consumed by either cache.
    pending_target_token: int
    target_previous_hidden: Any
    next_position: int
    draft_token: int | None
    draft_accepted: bool | None
    target_forward_token_counts: tuple[int, ...]
    mtp_advance_count: int
    rejection_replay_performed: bool


def greedy_mtp_step(
    target: TargetAdapter,
    mtp: MTPAdapter,
    *,
    position: int,
    pending_target_token: int,
    target_previous_hidden: Any,
    remaining_tokens: int,
    vocab_size: int = 129280,
) -> StepResult:
    """Commit one or two exact-greedy target tokens, with complete rollback.

    Entry invariant: target and MTP caches cover the same committed prefix of
    length ``position``. The pending token was sampled from the target's last
    logits and has not been put into either cache. Output preserves this same
    invariant. A two-position target call is a requirement on the real adapter,
    not an assumption that current InfiniLM V4 attention already supports it.

    This first correctness path replays one target token on rejection and
    catches the MTP cache up on acceptance. It makes no speedup claim; later
    batching/pipelining may optimize these operations without changing tokens.
    """
    if type(position) is not int or position < 0:
        raise ValueError("position must be a nonnegative integer")
    if type(remaining_tokens) is not int or remaining_tokens < 1:
        raise ValueError("at least one output token must remain")
    if (
        type(pending_target_token) is not int
        or not 0 <= pending_target_token < vocab_size
    ):
        raise ValueError("invalid target pending token")
    ts, ds = target.snapshot(), mtp.snapshot()
    ts.validate(position)
    ds.validate(position)
    try:
        proposed = mtp.advance(pending_target_token, target_previous_hidden, position)
        if type(proposed) is not int or not 0 <= proposed < vocab_size:
            raise ValueError("MTP returned an invalid token")
        if remaining_tokens == 1:
            verified = target.forward_tokens((pending_target_token,), position)
            verified.validate(1, vocab_size)
            return StepResult(
                (pending_target_token,),
                verified.greedy_next_token_ids[0],
                verified.hidden_states[0],
                position + 1,
                None,
                None,
                (1,),
                1,
                False,
            )
        verified = target.forward_tokens((pending_target_token, proposed), position)
        verified.validate(2, vocab_size)
        if verified.greedy_next_token_ids[0] == proposed:
            # Target has consumed two tokens, while MTP has consumed only the
            # seed. Catch up the real draft ring/state before the next iteration.
            mtp.advance(proposed, verified.hidden_states[0], position + 1)
            return StepResult(
                (pending_target_token, proposed),
                verified.greedy_next_token_ids[1],
                verified.hidden_states[1],
                position + 2,
                proposed,
                True,
                (2,),
                2,
                False,
            )
        # Restoring only total_kv_lengths would leave poisoned ring/compressor
        # state at ratio4/128 boundaries. Restore bytes then replay the seed.
        target.restore(ts)
        replay = target.forward_tokens((pending_target_token,), position)
        replay.validate(1, vocab_size)
        if replay.greedy_next_token_ids[0] != verified.greedy_next_token_ids[0]:
            raise RuntimeError(
                "target replay disagrees with verification; cache restoration is not exact"
            )
        return StepResult(
            (pending_target_token,),
            replay.greedy_next_token_ids[0],
            replay.hidden_states[0],
            position + 1,
            proposed,
            False,
            (2, 1),
            1,
            True,
        )
    except BaseException:
        # Attempt both restorations even when one fails. Preserve the initiating
        # exception and attach rollback errors; never silently commit half-state.
        failures = []
        for name, engine, snapshot in (("target", target, ts), ("mtp", mtp, ds)):
            try:
                engine.restore(snapshot)
            except BaseException as error:
                failures.append(f"{name}: {type(error).__name__}: {error}")
        if failures:
            import sys

            original = sys.exc_info()[1]
            if original is not None and hasattr(original, "add_note"):
                original.add_note("V4 rollback also failed: " + "; ".join(failures))
        raise
